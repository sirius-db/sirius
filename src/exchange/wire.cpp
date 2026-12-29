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

#include "exchange/wire.hpp"

#include "sirius/exception.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>

namespace sirius::exchange {
namespace {

static_assert(std::endian::native == std::endian::little, "the batch header is little-endian");

using cucascade::memory::column_metadata;

// "SXE1" | u64 rows | u64 stream bytes | u32 n | n x column, as native integers.
// column: i32 type | i32 rows | i32 nulls | i32 scale | u8 has mask | u64 mask offset |
//         u64 mask size | u8 has data | u64 data offset | u64 data size | u32 n | n x column
constexpr std::array<char, 4> magic{'S', 'X', 'E', '1'};
constexpr std::size_t min_column_bytes = 4 * sizeof(std::int32_t) + 2 * sizeof(std::uint8_t) +
                                         4 * sizeof(std::uint64_t) + sizeof(std::uint32_t);
// STRING is the deepest column sent: one level of children.
constexpr int max_depth = 1;

void require(bool ok, std::string_view what)
{
  if (!ok) { throw sirius::invalid_input_exception("exchange header: {}", what); }
}

template <typename T>
void put(std::vector<std::uint8_t>& out, T value)
{
  auto const* bytes = reinterpret_cast<std::uint8_t const*>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
T take(std::span<std::uint8_t const>& in)
{
  require(in.size() >= sizeof(T), "truncated");
  T value;
  std::memcpy(&value, in.data(), sizeof(T));
  in = in.subspan(sizeof(T));
  return value;
}

void put_column(std::vector<std::uint8_t>& out, column_metadata const& c)
{
  put(out, c.type_id);
  put(out, c.num_rows);
  put(out, c.null_count);
  put(out, c.scale);
  put(out, static_cast<std::uint8_t>(c.has_null_mask));
  put(out, static_cast<std::uint64_t>(c.null_mask_offset));
  put(out, static_cast<std::uint64_t>(c.null_mask_size));
  put(out, static_cast<std::uint8_t>(c.has_data));
  put(out, static_cast<std::uint64_t>(c.data_offset));
  put(out, static_cast<std::uint64_t>(c.data_size));
  put(out, static_cast<std::uint32_t>(c.children.size()));
  for (auto const& child : c.children) {
    put_column(out, child);
  }
}

bool take_flag(std::span<std::uint8_t const>& in)
{
  auto const flag = take<std::uint8_t>(in);
  require(flag <= 1, "flag is not 0 or 1");
  return flag == 1;
}

column_metadata take_column(std::span<std::uint8_t const>& in, int depth)
{
  column_metadata c{};
  c.type_id          = take<std::int32_t>(in);
  c.num_rows         = take<std::int32_t>(in);
  c.null_count       = take<std::int32_t>(in);
  c.scale            = take<std::int32_t>(in);
  c.has_null_mask    = take_flag(in);
  c.null_mask_offset = take<std::uint64_t>(in);
  c.null_mask_size   = take<std::uint64_t>(in);
  c.has_data         = take_flag(in);
  c.data_offset      = take<std::uint64_t>(in);
  c.data_size        = take<std::uint64_t>(in);
  auto const n       = take<std::uint32_t>(in);
  require(n == 0 || depth < max_depth, "columns nest too deep");
  // Bounded by the bytes left before reserving, so a forged count cannot force a huge allocation.
  require(n <= in.size() / min_column_bytes, "child count out of range");
  c.children.reserve(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    c.children.push_back(take_column(in, depth + 1));
  }
  return c;
}

bool is_string(cudf::type_id id) { return id == cudf::type_id::STRING; }

bool is_fixed_width(cudf::type_id id)
{
  // EMPTY is checked first: is_fixed_width throws on it, since the type dispatcher omits it.
  return id != cudf::type_id::EMPTY && cudf::is_fixed_width(cudf::data_type{id});
}

/// A buffer of @p size at @p offset that fits in a stream of @p stream bytes.
void require_inside(std::size_t offset, std::size_t size, std::uint64_t stream_bytes)
{
  require(offset <= stream_bytes && size <= stream_bytes - offset, "buffer outside the stream");
}

/// Checks one flat buffer (a mask or data); @p need is the bytes its type requires, @p what the
/// error.
void check_buffer(bool has,
                  std::size_t offset,
                  std::size_t size,
                  std::size_t need,
                  std::uint64_t stream_bytes,
                  std::string_view what)
{
  if (!has) {
    require(need == 0, what);
    return;
  }
  require(size >= need, what);
  require_inside(offset, size, stream_bytes);
}

void check_column(column_metadata const& c, std::uint64_t rows, std::uint64_t stream_bytes)
{
  require(c.type_id >= 0 && c.type_id < static_cast<std::int32_t>(cudf::type_id::NUM_TYPE_IDS),
          "type id out of range");
  auto const id = static_cast<cudf::type_id>(c.type_id);
  require(is_string(id) || is_fixed_width(id), "type is neither fixed-width nor STRING");
  require(c.num_rows >= 0 && static_cast<std::uint64_t>(c.num_rows) == rows,
          "column rows differ from the batch's");
  require(c.null_count >= 0 && c.null_count <= c.num_rows, "null count out of range");
  require(c.null_count == 0 || c.has_null_mask, "nulls without a mask");
  require(cudf::is_fixed_point(cudf::data_type{id}) || c.scale == 0,
          "scale on a type that is not fixed-point");
  auto const n = static_cast<cudf::size_type>(c.num_rows);
  check_buffer(c.has_null_mask,
               c.null_mask_offset,
               c.null_mask_size,
               c.has_null_mask ? cudf::num_bitmask_words(n) * sizeof(cudf::bitmask_type) : 0,
               stream_bytes,
               "null mask too small");
  if (is_string(id)) {
    require(c.children.size() == 1, "a STRING column has one offsets child");
    auto const& offsets = c.children.front();
    require(offsets.type_id == static_cast<std::int32_t>(cudf::type_id::INT32) ||
              offsets.type_id == static_cast<std::int32_t>(cudf::type_id::INT64),
            "string offsets are not INT32 or INT64");
    require(static_cast<std::uint64_t>(offsets.num_rows) == rows + 1,
            "string offsets are not rows + 1");
    require(!offsets.has_null_mask && offsets.null_count == 0 && offsets.children.empty(),
            "string offsets have a mask or children");
    auto const width = cudf::size_of(cudf::data_type{static_cast<cudf::type_id>(offsets.type_id)});
    check_buffer(offsets.has_data,
                 offsets.data_offset,
                 offsets.data_size,
                 (rows + 1) * width,
                 stream_bytes,
                 "string offsets too small");
    // The offsets' values are on the device: the last one is not checked against the chars size.
    if (c.has_data) { require_inside(c.data_offset, c.data_size, stream_bytes); }
    require(offsets.type_id == static_cast<std::int32_t>(cudf::type_id::INT64) ||
              c.data_size <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "chars overflow INT32 offsets");
  } else {
    require(c.children.empty(), "a fixed-width column has children");
    check_buffer(c.has_data,
                 c.data_offset,
                 c.data_size,
                 rows * cudf::size_of(cudf::data_type{id}),
                 stream_bytes,
                 "data too small");
  }
}

std::size_t align(std::size_t offset) { return rmm::align_up(offset, stream_alignment); }

void walk(column_metadata const& c, std::vector<stream_buffer>& out)
{
  if (c.has_null_mask && c.null_mask_size > 0) {
    out.push_back({c.null_mask_offset, c.null_mask_size});
  }
  if (c.has_data && c.data_size > 0) { out.push_back({c.data_offset, c.data_size}); }
  for (auto const& child : c.children) {
    walk(child, out);
  }
}

}  // namespace

bool sendable(cudf::data_type type) { return is_string(type.id()) || is_fixed_width(type.id()); }

std::vector<std::uint8_t> encode_header(batch_header const& header)
{
  std::vector<std::uint8_t> out(magic.begin(), magic.end());
  put(out, header.rows);
  put(out, header.stream_bytes);
  put(out, static_cast<std::uint32_t>(header.columns.size()));
  for (auto const& c : header.columns) {
    put_column(out, c);
  }
  return out;
}

batch_header decode_header(std::span<std::uint8_t const> in)
{
  require(take<std::remove_const_t<decltype(magic)>>(in) == magic, "bad magic");
  batch_header header;
  header.rows         = take<std::uint64_t>(in);
  header.stream_bytes = take<std::uint64_t>(in);
  // rows + 1 string offsets must fit in a cudf::size_type.
  require(header.rows >= 1 &&
            header.rows < static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max()),
          "row count out of range");
  auto const n = take<std::uint32_t>(in);
  require(n >= 1 && n <= in.size() / min_column_bytes, "column count out of range");
  header.columns.reserve(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    header.columns.push_back(take_column(in, 0));
    check_column(header.columns.back(), header.rows, header.stream_bytes);
  }
  require(in.empty(), "trailing bytes");
  return header;
}

namespace {

// Stable scalar tags. The table index is part of the wire format. A cuDF enum
// renumbering must never change a tag or silently make another type sendable.
using id = cudf::type_id;
constexpr std::array scalar_types{id::EMPTY,
                                  id::INT8,
                                  id::INT16,
                                  id::INT32,
                                  id::INT64,
                                  id::UINT8,
                                  id::UINT16,
                                  id::UINT32,
                                  id::UINT64,
                                  id::FLOAT32,
                                  id::FLOAT64,
                                  id::BOOL8,
                                  id::TIMESTAMP_DAYS,
                                  id::TIMESTAMP_SECONDS,
                                  id::TIMESTAMP_MILLISECONDS,
                                  id::TIMESTAMP_MICROSECONDS,
                                  id::TIMESTAMP_NANOSECONDS,
                                  id::DURATION_DAYS,
                                  id::DURATION_SECONDS,
                                  id::DURATION_MILLISECONDS,
                                  id::DURATION_MICROSECONDS,
                                  id::DURATION_NANOSECONDS,
                                  id::EMPTY,
                                  id::STRING,
                                  id::EMPTY,
                                  id::DECIMAL32,
                                  id::DECIMAL64,
                                  id::DECIMAL128};
constexpr auto tags = [] {
  std::array<std::uint16_t, static_cast<std::size_t>(id::NUM_TYPE_IDS)> table{};
  for (std::size_t i = 0; i < scalar_types.size(); ++i) {
    if (scalar_types[i] != id::EMPTY) {
      table[static_cast<std::size_t>(scalar_types[i])] = 0x100 + i;
    }
  }
  return table;
}();
constexpr std::array<char, 4> compact_magic{'S', 'X', 'C', '2'};
constexpr std::size_t prefix_bytes         = 24;
constexpr std::size_t scalar_bytes         = 8;
constexpr std::uint8_t unknown_nullability = 2;
constexpr std::uint8_t mask_flag           = 1;
constexpr std::uint8_t offsets64_flag      = 2;

bool decimal(id type)
{
  return type == id::DECIMAL32 || type == id::DECIMAL64 || type == id::DECIMAL128;
}

std::uint16_t scalar_tag(column_metadata const& c)
{
  return wire_type_tag(static_cast<cudf::type_id>(c.type_id));
}

// Reconstruct exactly the layout produced by plan_stream. No offsets are
// accepted from the peer. Check both padding and size before advancing.
struct layout {
  std::uint64_t bytes;
  std::size_t cursor{};

  std::size_t place(std::size_t size)
  {
    if (!size) { return 0; }
    require(cursor <= std::numeric_limits<std::size_t>::max() - (stream_alignment - 1),
            "alignment overflow");
    auto const at = align(cursor);
    require_inside(at, size, bytes);
    cursor = at + size;
    return at;
  }
};

void check_dimensions(std::uint64_t rows, std::uint64_t bytes, std::size_t count)
{
  require(rows && rows < std::numeric_limits<cudf::size_type>::max(), "row count out of range");
  require(count && count <= std::numeric_limits<cudf::size_type>::max() && bytes &&
            count - 1 <= (bytes - 1) / stream_alignment,
          "column count out of range");
}

void check_compact_column(column_metadata const& c, std::uint64_t rows, layout& out)
{
  auto const type = static_cast<id>(c.type_id);
  require(c.num_rows == static_cast<cudf::size_type>(rows), "column rows differ");
  require(c.null_count >= 0 && c.null_count <= c.num_rows && (!c.null_count || c.has_null_mask),
          "invalid null count");
  require(!c.scale || decimal(type), "unexpected scale");
  auto const mask = c.has_null_mask ? cudf::bitmask_allocation_size_bytes(c.num_rows) : 0;
  require(c.null_mask_size == mask && c.null_mask_offset == out.place(mask), "invalid null mask");
  auto const size = type == id::STRING ? c.data_size : rows * cudf::size_of(cudf::data_type{type});
  require(c.has_data == (size != 0) && c.data_size == size && c.data_offset == out.place(size),
          "invalid data layout");
  if (type != id::STRING) {
    require(c.children.empty(), "unexpected child");
    return;
  }
  require(c.children.size() == 1, "missing STRING offsets");
  auto const& child  = c.children.front();
  auto const wide    = child.type_id == static_cast<std::int32_t>(id::INT64);
  auto const offsets = (rows + 1) * (wide ? 8 : 4);
  require((wide || child.type_id == static_cast<std::int32_t>(id::INT32)) &&
            size <= (wide ? INT64_MAX : INT32_MAX) && child.num_rows == c.num_rows + 1 &&
            !child.null_count && !child.has_null_mask && !child.null_mask_offset &&
            !child.null_mask_size && !child.scale && child.children.empty() && child.has_data &&
            child.data_size == offsets && child.data_offset == out.place(offsets),
          "invalid STRING offsets");
}

}  // namespace

std::uint16_t wire_type_tag(cudf::type_id type)
{
  auto const index = static_cast<std::size_t>(type);
  require(index < tags.size() && tags[index], "unsupported scalar type");
  return tags[index];
}

std::vector<std::uint8_t> encode_compact_header(batch_header const& header, std::size_t budget)
{
  check_dimensions(header.rows, header.stream_bytes, header.columns.size());
  auto const limit = std::min<std::size_t>(budget, UINT32_MAX);
  require(limit >= prefix_bytes && header.columns.size() <= (limit - prefix_bytes) / scalar_bytes,
          "notification budget exceeded");
  auto length = prefix_bytes + scalar_bytes * header.columns.size();
  layout out{header.stream_bytes};
  for (auto const& c : header.columns) {
    auto const type = scalar_types[scalar_tag(c) - 0x100];
    check_compact_column(c, header.rows, out);
    if (type == id::STRING) {
      length += c.children.front().type_id == static_cast<std::int32_t>(id::INT64) ? 8 : 4;
    } else if (decimal(type)) {
      length += 6;
    }
  }
  require(out.cursor == header.stream_bytes, "wrong stream length");
  require(length <= limit, "notification budget exceeded");

  std::vector<std::uint8_t> bytes;
  bytes.reserve(length);
  put(bytes, compact_magic);
  put(bytes, header.rows);
  put(bytes, header.stream_bytes);
  put(bytes, static_cast<std::uint32_t>(header.columns.size()));
  for (auto const& c : header.columns) {
    auto const type = static_cast<id>(c.type_id);
    bool const wide =
      type == id::STRING && c.children.front().type_id == static_cast<std::int32_t>(id::INT64);
    put(bytes, tags[c.type_id]);
    put(bytes, unknown_nullability);
    put(bytes,
        static_cast<std::uint8_t>((c.has_null_mask ? mask_flag : 0) | (wide ? offsets64_flag : 0)));
    put(bytes, c.null_count);
    if (type == id::STRING) {
      if (wide) {
        put(bytes, static_cast<std::uint64_t>(c.data_size));
      } else {
        put(bytes, static_cast<std::uint32_t>(c.data_size));
      }
    } else if (decimal(type)) {
      // Physical tables do not carry SQL precision or logical scale. Reserve both.
      put(bytes, std::uint16_t{0});
      put(bytes, c.scale);
    }
  }
  return bytes;
}

batch_header decode_compact_header(std::span<std::uint8_t const> in, std::size_t budget)
{
  require(in.size() <= budget && in.size() <= UINT32_MAX, "notification budget exceeded");
  require(take<std::array<char, 4>>(in) == compact_magic, "bad compact magic");
  batch_header header;
  header.rows         = take<std::uint64_t>(in);
  header.stream_bytes = take<std::uint64_t>(in);
  auto const count    = take<std::uint32_t>(in);
  check_dimensions(header.rows, header.stream_bytes, count);
  require(count <= in.size() / scalar_bytes, "column count out of range");
  header.columns.reserve(count);
  layout out{header.stream_bytes};
  for (std::uint32_t i = 0; i < count; ++i) {
    auto const tag = take<std::uint16_t>(in);
    require(
      tag >= 0x100 && tag < 0x100 + scalar_types.size() && scalar_types[tag - 0x100] != id::EMPTY,
      "unknown scalar tag");
    auto const type = scalar_types[tag - 0x100];
    require(take<std::uint8_t>(in) == unknown_nullability, "invalid nullability");
    auto const flags = take<std::uint8_t>(in);
    bool const wide  = flags & offsets64_flag;
    require(flags <= (mask_flag | offsets64_flag) && (!wide || type == id::STRING),
            "invalid column flags");
    auto& c         = header.columns.emplace_back();
    c.type_id       = static_cast<std::int32_t>(type);
    c.num_rows      = static_cast<cudf::size_type>(header.rows);
    c.null_count    = take<std::int32_t>(in);
    c.has_null_mask = flags & mask_flag;
    require(c.null_count >= 0 && c.null_count <= c.num_rows && (!c.null_count || c.has_null_mask),
            "invalid null count");
    if (c.has_null_mask) {
      c.null_mask_size   = cudf::bitmask_allocation_size_bytes(c.num_rows);
      c.null_mask_offset = out.place(c.null_mask_size);
    }
    if (type == id::STRING) {
      c.data_size = wide ? take<std::uint64_t>(in) : take<std::uint32_t>(in);
      require(c.data_size <= (wide ? INT64_MAX : INT32_MAX), "chars overflow offsets");
      c.has_data    = c.data_size != 0;
      c.data_offset = out.place(c.data_size);
      auto& o       = c.children.emplace_back();
      o.type_id     = static_cast<std::int32_t>(wide ? id::INT64 : id::INT32);
      o.num_rows    = c.num_rows + 1;
      o.has_data    = true;
      o.data_size   = (header.rows + 1) * (wide ? 8 : 4);
      o.data_offset = out.place(o.data_size);
    } else {
      if (decimal(type)) {
        require(!take<std::uint16_t>(in), "unsupported logical decimal attributes");
        c.scale = take<std::int32_t>(in);
      }
      c.has_data    = true;
      c.data_size   = header.rows * cudf::size_of(cudf::data_type{type});
      c.data_offset = out.place(c.data_size);
    }
  }
  require(in.empty(), "trailing bytes");
  require(out.cursor == header.stream_bytes, "wrong stream length");
  return header;
}

std::vector<stream_buffer> stream_map(std::vector<column_metadata> const& columns)
{
  std::vector<stream_buffer> out;
  for (auto const& c : columns) {
    walk(c, out);
  }
  return out;
}

std::vector<stream_piece> pieces_in(std::span<stream_buffer const> buffers,
                                    std::size_t begin,
                                    std::size_t end)
{
  std::vector<stream_piece> out;
  if (begin >= end) { return out; }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    auto const& b   = buffers[i];
    auto const from = std::max(begin, b.offset);
    auto const to   = std::min(end, b.offset + b.size);
    if (from >= to) { continue; }
    out.push_back({i, from - b.offset, from - begin, to - from});
  }
  std::sort(out.begin(), out.end(), [](stream_piece const& a, stream_piece const& b) {
    return a.range_offset < b.range_offset;
  });
  return out;
}

bool is_sliced(cudf::table_view const& table)
{
  return std::any_of(table.begin(), table.end(), [](cudf::column_view const& c) {
    return c.offset() != 0 ||
           std::any_of(c.child_begin(), c.child_end(), [](cudf::column_view const& child) {
             return child.offset() != 0;
           });
  });
}

std::vector<column_metadata> plan_stream(cudf::table_view const& table,
                                         ::cuda::stream_ref stream,
                                         std::size_t& stream_bytes)
{
  if (is_sliced(table)) {
    throw sirius::invalid_input_exception("exchange cannot lay out a sliced table");
  }
  std::size_t cursor = 0;
  auto place         = [&](std::size_t size) {
    cursor           = align(cursor);
    auto const where = cursor;
    cursor += size;
    return where;
  };
  std::vector<column_metadata> columns;
  columns.reserve(table.num_columns());
  for (auto const& col : table) {
    auto const id = col.type().id();
    if (!sendable(col.type())) {
      throw sirius::invalid_input_exception("exchange cannot send type id {}",
                                            static_cast<std::int32_t>(id));
    }
    column_metadata c{};
    c.type_id    = static_cast<std::int32_t>(id);
    c.num_rows   = col.size();
    c.null_count = col.null_count();
    c.scale      = cudf::is_fixed_point(col.type()) ? col.type().scale() : 0;
    if (col.nullable()) {
      c.has_null_mask    = true;
      c.null_mask_size   = cudf::bitmask_allocation_size_bytes(col.size());
      c.null_mask_offset = place(c.null_mask_size);
    }
    if (is_string(id)) {
      cudf::strings_column_view const strings{col};
      auto const chars = col.size() > 0 ? static_cast<std::size_t>(strings.chars_size(stream)) : 0;
      if (chars > 0) {
        c.has_data    = true;
        c.data_size   = chars;
        c.data_offset = place(chars);
      }
      auto const offsets = strings.offsets();
      column_metadata o{};
      o.type_id     = static_cast<std::int32_t>(offsets.type().id());
      o.num_rows    = col.size() + 1;
      o.has_data    = true;
      o.data_size   = static_cast<std::size_t>(col.size() + 1) * cudf::size_of(offsets.type());
      o.data_offset = place(o.data_size);
      c.children.push_back(o);
    } else if (col.size() > 0) {
      c.has_data    = true;
      c.data_size   = static_cast<std::size_t>(col.size()) * cudf::size_of(col.type());
      c.data_offset = place(c.data_size);
    }
    columns.push_back(std::move(c));
  }
  stream_bytes = cursor;
  return columns;
}

std::vector<void const*> stream_sources(cudf::table_view const& table,
                                        std::vector<column_metadata> const& columns)
{
  std::vector<void const*> out;
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    auto const& col = table.column(i);
    auto const& c   = columns.at(static_cast<std::size_t>(i));
    if (c.has_null_mask && c.null_mask_size > 0) { out.push_back(col.null_mask()); }
    if (c.has_data && c.data_size > 0) { out.push_back(col.head()); }
    if (!c.children.empty()) {
      auto const& o = c.children.front();
      if (o.has_data && o.data_size > 0) {
        out.push_back(cudf::strings_column_view{col}.offsets().head());
      }
    }
  }
  return out;
}

}  // namespace sirius::exchange
