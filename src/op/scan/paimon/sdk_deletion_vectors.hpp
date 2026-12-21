// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/deletion_visibility.hpp"
#include "op/scan/paimon/paimon_pool_exhausted.hpp"
#include "sirius/exception.hpp"

#include <paimon/table/source/split_read_descriptor.h>

#include <mutex>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::paimon_parquet {

// CPU preparation only. Borrow the descriptor from the trusted, complete DV
// snapshot that supplied this group. RAW alone cannot establish index completeness.
// The caller budgets SDK decoding separately and keeps the plan alive for this call.
// Pass the plan owner's mutex for all descriptors sharing its pool and filesystem.
// Native DV decodes every row group in physical order. Pruning would require
// preserving original file offsets in the lineage, never renumbering survivors.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  auto& dv_mutex,
  paimon::SplitReadDescriptor const* descriptor,
  std::size_t first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop = {})
{
  auto check_stop = [&] {
    if (stop.stop_requested()) throw query_interrupted{};
  };
  check_stop();
  if (!descriptor || descriptor->GetRoute() != paimon::SplitReadDescriptor::Route::RAW ||
      positions.state() != row_position_state::identity || !positions.domain())
    throw std::invalid_argument("Paimon DV requires a RAW descriptor and original positions");

  auto packed_size = [](int64_t rows) {
    return static_cast<std::size_t>(rows / 8 + (rows % 8 != 0));
  };
  auto const& files = descriptor->Files();
  auto const& group = positions.domain()->files;
  if (group.empty() || first_file >= files.size() || group.size() > files.size() - first_file)
    throw std::invalid_argument("Missing Paimon DV file decisions");

  // Preflight the whole group before opening an index. Row-group pruning changes
  // the decoded row count but never the file coordinate system or bitmap size.
  for (std::size_t i = 0; i < group.size(); ++i) {
    check_stop();
    auto const& file = files[first_file + i];
    if (file.path != group[i].identity || file.row_count != group[i].rows || file.row_count <= 0 ||
        file.offset != 0 || file.length != file.file_size || file.file_size <= 0 ||
        file.format != "parquet")
      throw std::invalid_argument("Paimon DV file association mismatch");
    if (!file.deletion) continue;
    auto const bytes = packed_size(file.row_count);
    if (bytes > max_bitmap_bytes) throw std::length_error("Paimon DV bitmap budget exceeded");
    max_bitmap_bytes -= bytes;
  }

  std::vector<file_deletions> result;
  result.reserve(group.size());
  for (std::size_t i = 0; i < group.size(); ++i) {
    check_stop();
    auto const& file = files[first_file + i];
    if (!file.deletion) {
      result.push_back({group[i], no_deletions{}});
      continue;
    }
    std::vector<uint8_t> bits(packed_size(file.row_count));
    // Files() is immutable. Serialize only the SDK operation on shared state,
    // including iterator and result destruction on cancellation or error.
    try {
      std::lock_guard lock(dv_mutex);
      check_stop();
      // Read even a declared zero cardinality to validate the index and CRC.
      auto mask = descriptor->ReadDeletionVector(first_file + i);
      if (!mask.ok()) {
        if (mask.status().IsCancelled()) check_stop();
        throw std::runtime_error("Paimon DV read failed: " + mask.status().CodeAsString());
      }
      check_stop();
      auto const& deleted = mask.value();
      std::size_t visited = 0;
      for (auto it = deleted.Begin(), end = deleted.End(); it != end; ++it) {
        if ((visited++ & 4095) == 0) check_stop();
        auto pos = *it;
        if (pos < 0 || pos >= file.row_count)
          throw std::invalid_argument("Paimon DV position outside original file");
        bits[pos / 8] |= uint8_t(1u << (pos % 8));
      }
      if (file.deletion->cardinality && !std::cmp_equal(visited, *file.deletion->cardinality))
        throw std::invalid_argument("Paimon DV cardinality mismatch");
    } catch (paimon_pool_exhausted const&) {
      // Only translate the bounded planning pool refusal, not bad_alloc.
      throw std::length_error("Paimon DV read exceeded the planning pool budget");
    }
    result.push_back({group[i], std::move(bits)});
  }
  check_stop();
  return result;
}
}  // namespace sirius::op::scan::paimon_parquet
