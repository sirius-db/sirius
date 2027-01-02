// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <paimon/table/source/split_read_descriptor.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sirius::op::scan::paimon_parquet::dv {
inline void visit_positions(auto const& bitmap, int64_t rows, auto check_stop, auto visit)
{
  int64_t visited = 0, previous = -1;
  for (auto it = bitmap.Begin(), end = bitmap.End(); it != end; ++it) {
    if ((visited++ & 4095) == 0) check_stop();
    int64_t pos = *it;
    if (pos <= previous || pos >= rows)
      throw std::invalid_argument("Invalid Paimon original file position");
    previous = pos;
    visit(pos);
  }
  if (visited != bitmap.Cardinality())
    throw std::invalid_argument("Paimon row cardinality mismatch");
}

inline void validate_selection(auto const& selection)
{
  using type = paimon::RowSelection::Type;
  switch (selection.type) {
    case type::ALL:
    case type::NONE:
      if (selection.bitmap) throw std::invalid_argument("Unexpected Paimon row bitmap");
      break;
    case type::INCLUDE:
    case type::EXCLUDE:
      if (!selection.bitmap) throw std::invalid_argument("Missing Paimon row bitmap");
      break;
    default: throw std::invalid_argument("Unknown Paimon row selection");
  }
}

// One bit means invisible. Always index by original int64 file positions,
// including gaps between decoded row groups. ALL needs no dense allocation.
inline std::optional<std::vector<uint8_t>> pack_selection(auto const& selection,
                                                          int64_t rows,
                                                          size_t budget,
                                                          auto check_stop)
{
  check_stop();
  if (rows <= 0) throw std::invalid_argument("Invalid Paimon row domain");
  using type = paimon::RowSelection::Type;
  validate_selection(selection);
  if (selection.type == type::ALL) return std::nullopt;
  if (selection.bitmap) {
    auto count = selection.bitmap->Cardinality();
    if (count < 0 || count > rows) throw std::invalid_argument("Invalid Paimon bitmap size");
    if ((selection.type == type::EXCLUDE && !count) ||
        (selection.type == type::INCLUDE && count == rows)) {
      // Cardinality alone cannot prove that the entire domain is visible.
      visit_positions(*selection.bitmap, rows, check_stop, [](int64_t) {});
      check_stop();
      return std::nullopt;
    }
  }
  auto bytes = uint64_t(rows / 8) + (rows % 8 != 0);
  if (bytes > budget) throw std::length_error("Paimon row bitmap budget exceeded");
  bool invert = selection.type == type::NONE || selection.type == type::INCLUDE;
  std::vector<uint8_t> bits(bytes, invert ? 0xff : 0);
  if (rows % 8) bits.back() &= uint8_t((1u << (rows % 8)) - 1);
  if (selection.bitmap)
    visit_positions(*selection.bitmap, rows, check_stop, [&](int64_t pos) {
      bits[pos / 8] ^= uint8_t(1u << (pos % 8));
    });
  check_stop();
  return bits;
}
}  // namespace sirius::op::scan::paimon_parquet::dv
