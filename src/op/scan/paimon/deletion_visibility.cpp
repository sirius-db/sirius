/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "op/scan/paimon/deletion_visibility.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
deletion_mask_bytes measure_deletion_masks(row_lineage const& positions,
                                           cudf::size_type rows,
                                           std::span<file_deletions const> files,
                                           std::stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (positions.state() != row_position_state::identity || !positions.domain())
    throw std::invalid_argument("Paimon deletion vectors require original file positions");
  auto const& domain = *positions.domain();
  if (files.empty() || files.size() != domain.files.size())
    throw std::invalid_argument("Incomplete Paimon deletion vector coverage");
  positions.validate(rows);

  // Lineage permits repeated source rows in general. A physical scan must not
  // apply a deletion twice. Gaps from pruned row groups are valid.
  std::vector<int64_t> next(files.size());
  for (auto const& run : domain.file_runs) {
    if (run.first < next[run.file] || run.count == 0)
      throw std::invalid_argument("Invalid Paimon deletion vector range");
    next[run.file] = run.first + run.count;
  }

  std::size_t bytes = 0;
  bool any_deleted  = false;
  for (std::size_t i = 0; i < files.size(); ++i) {
    auto const& [source, mask] = files[i];
    if (source != domain.files[i] || source.rows <= 0)
      throw std::invalid_argument("Paimon deletion vector file mismatch");
    if (std::holds_alternative<no_deletions>(mask)) continue;
    auto const& bits = std::get<std::vector<uint8_t>>(mask);
    auto tail        = source.rows % 8;
    if (bits.size() != static_cast<std::size_t>(source.rows / 8 + (tail != 0)) ||
        (tail && (bits.back() >> tail)))
      throw std::invalid_argument("Malformed Paimon deletion vector");
    if (bits.size() > std::numeric_limits<std::size_t>::max() - bytes)
      throw std::length_error("Paimon deletion vector size overflow");
    bytes += bits.size();
    any_deleted =
      any_deleted || std::any_of(bits.begin(), bits.end(), [](auto b) { return b != 0; });
  }
  if (!any_deleted || !rows) return {bytes, 0};
  if (bytes > std::numeric_limits<std::size_t>::max() - rows)
    throw std::length_error("Paimon deletion mask size overflow");
  return {bytes, bytes + rows};
}
}  // namespace sirius::op::scan::paimon_parquet
