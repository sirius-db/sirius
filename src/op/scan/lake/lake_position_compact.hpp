/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "op/scan/lake/lake_position_reader.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace sirius::op::scan::lake::position_reader {

[[noreturn]] inline void corrupt()
{
  throw lake_scan_error(
    reason::lake_position_file_corrupt, phase::preparation, "invalid Parquet position delete file");
}

[[noreturn]] inline void unsupported_encoding()
{
  throw lake_scan_error(
    reason::lake_physical_encoding, phase::preparation, "unsupported position delete encoding");
}

// Compact Protocol, as in the physical profile probe. A field is a view into the
// input, not a decoded Thrift object. In particular, skipping statistics, key/value
// metadata and unselected columns must not allocate from their lengths or counts.
namespace compact {

enum type : std::uint8_t {
  stop,
  yes,
  no,
  byte,
  i16,
  i32,
  i64,
  real,
  binary,
  list,
  set,
  map,
  structure
};

struct cursor {
  bytes input;

  bytes take(std::uint64_t n)
  {
    if (n > input.size()) corrupt();
    auto result = input.first(n);
    input       = input.subspan(n);
    return result;
  }
  std::uint8_t octet() { return take(1)[0]; }
  std::uint64_t varint()
  {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      auto const b = octet();
      if (shift == 63 && (b & 0xfe)) corrupt();
      value |= static_cast<std::uint64_t>(b & 127) << shift;
      if (!(b & 128)) return value;
    }
    corrupt();
  }
  std::int64_t integer()
  {
    auto const z = varint();
    return static_cast<std::int64_t>(z >> 1) ^ -static_cast<std::int64_t>(z & 1);
  }
  std::uint32_t length()
  {
    auto const n = varint();
    if (n > std::numeric_limits<std::int32_t>::max()) corrupt();
    return static_cast<std::uint32_t>(n);
  }
  std::uint32_t count(int expected)
  {
    auto const header = octet();
    auto const n      = header >> 4 == 15 ? length() : static_cast<std::uint32_t>(header >> 4);
    if ((header & 15) != expected || n > input.size()) corrupt();
    return n;
  }
  std::string_view text()
  {
    auto const data = take(length());
    return {reinterpret_cast<char const*>(data.data()), data.size()};
  }
  int next(int& id)
  {
    auto const header = octet();
    if (!header) return stop;
    auto const number = header >> 4 ? id + (header >> 4) : integer();
    if (number < 1 || number > std::numeric_limits<std::int16_t>::max() || !(header & 15))
      corrupt();
    id = static_cast<int>(number);
    return header & 15;
  }
  void skip(int wire, unsigned depth = 0, bool field = true)
  {
    if (depth > 64) corrupt();
    switch (wire) {
      case yes:
      case no:
        if (!field) {
          auto const b = octet();
          if (b != yes && b != no) corrupt();
        }
        return;
      case byte: take(1); return;
      case i16:
      case i32:
      case i64: varint(); return;
      case real: take(8); return;
      case binary: take(length()); return;
      case list:
      case set: {
        auto const item = input.empty() ? stop : input[0] & 15;
        for (auto n = count(item); n; --n)
          skip(item, depth + 1, false);
        return;
      }
      case map: {
        auto n = length();
        if (!n) return;
        auto const pair = octet();
        if (n > input.size() / 2) corrupt();
        for (; n; --n) {
          skip(pair >> 4, depth + 1, false);
          skip(pair & 15, depth + 1, false);
        }
        return;
      }
      case structure: {
        int id = 0;
        while (auto const kind = next(id))
          skip(kind, depth + 1);
        return;
      }
      default: corrupt();
    }
  }
};

class record {
 public:
  explicit record(cursor& source)
  {
    int id = 0;
    while (auto const kind = source.next(id)) {
      auto const start = source.input;
      source.skip(kind);
      ++_count;
      if (static_cast<std::size_t>(id) >= _fields.size()) continue;
      if (has(id)) corrupt();
      _fields[id] = {kind, start.first(start.size() - source.input.size())};
    }
  }
  bool has(unsigned id) const { return _fields.at(id).kind != stop; }
  std::size_t size() const { return _count; }
  cursor get(unsigned id, type expected) const
  {
    auto const& item = _fields.at(id);
    if (item.kind != expected) corrupt();
    return {item.data};
  }
  record child(unsigned id) const
  {
    auto body = get(id, structure);
    return record(body);
  }
  std::int32_t number(unsigned id) const
  {
    auto const n = get(id, i32).integer();
    if (n < std::numeric_limits<std::int32_t>::min() ||
        n > std::numeric_limits<std::int32_t>::max())
      corrupt();
    return static_cast<std::int32_t>(n);
  }
  std::uint32_t natural(unsigned id) const
  {
    auto const n = number(id);
    if (n < 0) corrupt();
    return static_cast<std::uint32_t>(n);
  }
  std::uint64_t extent(unsigned id) const
  {
    auto const n = get(id, i64).integer();
    if (n < 0) corrupt();
    return static_cast<std::uint64_t>(n);
  }
  bool boolean(unsigned id) const
  {
    auto const kind = _fields.at(id).kind;
    if (kind != yes && kind != no) corrupt();
    return kind == yes;
  }

 private:
  struct value {
    int kind;
    bytes data;
  };
  std::array<value, 12> _fields{};
  std::size_t _count = 0;
};

}  // namespace compact

}  // namespace sirius::op::scan::lake::position_reader
