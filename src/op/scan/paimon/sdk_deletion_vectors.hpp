// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/deletion_visibility.hpp"
#include "op/scan/paimon/paimon_pool_exhausted.hpp"
#include "sirius/exception.hpp"

#include <paimon/table/source/split_read_descriptor.h>

#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::paimon_parquet {

namespace dv {
// A single split may supply only a file slice. Packed inputs instead consume
// every file of every descriptor, restarting SDK file ordinals at each split.
[[nodiscard]] inline std::vector<file_deletions> read_masks(
  auto& dv_mutex,
  std::span<paimon::SplitReadDescriptor const* const> descriptors,
  std::optional<std::size_t> first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop)
{
  auto check_stop = [&] {
    if (stop.stop_requested()) throw query_interrupted{};
  };
  check_stop();
  if (descriptors.empty() || positions.state() != row_position_state::identity ||
      !positions.domain() || positions.domain()->files.empty())
    throw std::invalid_argument("Paimon DV requires descriptors and original positions");

  auto packed_size = [](int64_t rows) {
    return static_cast<std::size_t>(rows / 8 + (rows % 8 != 0));
  };
  auto const& group = positions.domain()->files;
  auto const& runs  = positions.domain()->file_runs;
  if (!first_file) {
    if (runs.size() != group.size())
      throw std::invalid_argument("Packed Paimon DV requires complete files");
    positions.validate(positions.input_domain_length());
  }

  // Check the last binding and the aggregate budget before opening any index.
  auto const first   = first_file.value_or(0);
  std::size_t offset = 0;
  for (auto descriptor : descriptors) {
    check_stop();
    if (!descriptor || descriptor->GetRoute() != paimon::SplitReadDescriptor::Route::RAW)
      throw std::invalid_argument("Paimon DV requires a RAW descriptor");
    auto const& files = descriptor->Files();
    auto const count  = first_file ? group.size() : files.size();
    if (!count || first >= files.size() || count > files.size() - first ||
        count > group.size() - offset)
      throw std::invalid_argument("Missing Paimon DV file decisions");
    for (std::size_t i = 0; i < count; ++i, ++offset) {
      check_stop();
      auto const& file = files[first + i];
      if (file.path != group[offset].identity || file.row_count != group[offset].rows ||
          file.row_count <= 0 || file.offset != 0 || file.length != file.file_size ||
          file.file_size <= 0 || file.format != "parquet")
        throw std::invalid_argument("Paimon DV file association mismatch");
      if (!first_file && runs[offset] != lineage_domain::file_run{offset, 0, file.row_count})
        throw std::invalid_argument("Packed Paimon DV requires original file order and offsets");
      if (!file.deletion) continue;
      auto const bytes = packed_size(file.row_count);
      if (bytes > max_bitmap_bytes) throw std::length_error("Paimon DV bitmap budget exceeded");
      max_bitmap_bytes -= bytes;
    }
  }
  if (offset != group.size()) throw std::invalid_argument("Missing Paimon DV descriptor");

  std::vector<file_deletions> result;
  result.reserve(group.size());
  for (auto descriptor : descriptors) {
    auto const& files = descriptor->Files();
    auto const count  = first_file ? group.size() : files.size();
    for (std::size_t i = first; i < first + count; ++i) {
      check_stop();
      auto const& file   = files[i];
      auto const& source = group[result.size()];
      if (!file.deletion) {
        result.push_back({source, no_deletions{}});
        continue;
      }
      std::vector<uint8_t> bits(packed_size(file.row_count));
      // Files() is immutable. Serialize only the SDK operation on shared state,
      // including iterator and result destruction on cancellation or error.
      try {
        std::lock_guard lock(dv_mutex);
        check_stop();
        // Read even a declared zero cardinality to validate the index and CRC.
        auto mask = descriptor->ReadDeletionVector(i);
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
      result.push_back({source, std::move(bits)});
    }
  }
  check_stop();
  return result;
}
}  // namespace dv

// Borrow the descriptors from one trusted, complete DV snapshot in decoder order.
// The caller retains the plan and budgets SDK decoding separately. Its mutex
// protects the pool and filesystem shared by all descriptors.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  auto& dv_mutex,
  std::span<paimon::SplitReadDescriptor const* const> descriptors,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop = {})
{
  return dv::read_masks(dv_mutex, descriptors, std::nullopt, positions, max_bitmap_bytes, stop);
}

// A single split can also be resumed at a file boundary. Pruned runs retain
// original file offsets and still require the entire file bitmap.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  auto& dv_mutex,
  paimon::SplitReadDescriptor const* descriptor,
  std::size_t first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop = {})
{
  return dv::read_masks(dv_mutex, {&descriptor, 1}, first_file, positions, max_bitmap_bytes, stop);
}
}  // namespace sirius::op::scan::paimon_parquet
