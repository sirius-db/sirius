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

#include "sirius/exception.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sirius::op {

//! An offset in [0, 1) from a batch id, the same each time that batch is cut. Added before a cut
//! inside equal keys is rounded down, so that many small batches do not all round the same way.
inline double batch_cut_offset(std::uint64_t id)
{
  // SplitMix64 maps batch IDs to a reproducible offset with 53 bits of precision.
  id += 0x9e3779b97f4a7c15ULL;
  id = (id ^ (id >> 30)) * 0xbf58476d1ce4e5b9ULL;
  id = (id ^ (id >> 27)) * 0x94d049bb133111ebULL;
  id ^= id >> 31;
  return static_cast<double>(id >> 11) * 0x1.0p-53;
}

//! Whether any boundary cuts inside the rows equal to it.
inline bool splits_equal_keys(std::vector<double> const& fractions)
{
  return std::any_of(
    fractions.begin(), fractions.end(), [](double fraction) { return fraction > 0; });
}

/**
 * @brief Moves each boundary's cut of a sorted batch into the batch's rows equal to that boundary.
 *
 * @param cuts In: the first row not below each boundary. Out: the row each boundary cuts at.
 * @param past The first row above each boundary.
 * @param fractions For each boundary, the fraction of the rows equal to it that go below the cut.
 * @param offset Added before rounding down: see batch_cut_offset().
 * @throws internal_exception if the counts differ or the cuts would not be in order.
 */
inline void cut_within_equal_keys(std::vector<std::int32_t>& cuts,
                                  std::vector<std::int32_t> const& past,
                                  std::vector<double> const& fractions,
                                  double offset)
{
  if (past.size() != cuts.size() || fractions.size() != cuts.size()) {
    throw internal_exception("Equal-key fraction count does not match the boundaries");
  }
  std::int32_t previous = 0;
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    auto const lo  = cuts[i];
    auto const hi  = past[i];
    auto const cut = lo + static_cast<std::int32_t>(
                            std::floor(fractions[i] * static_cast<double>(hi - lo) + offset));
    if (lo < 0 || hi < lo || cut < previous || cut > hi) {
      throw internal_exception("Equal-key cuts of a sorted batch are out of order");
    }
    cuts[i]  = cut;
    previous = cut;
  }
}

}  // namespace sirius::op
