// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/deletion_visibility.hpp"
#include "op/scan/paimon/paimon_pool_exhausted.hpp"
#include "sirius/exception.hpp"

#include <paimon/table/source/split_read_descriptor.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::paimon_parquet {

namespace dv {
// SDK08 ReadMask holds Bytes (24 bytes), its payload and a decoder together.
// On Linux x64 DV32 adds 16 bytes, DV64 adds 32 but its reference includes
// 8 framing bytes outside the payload. Dense masks and CRoaring use other heaps.
[[nodiscard]] inline uint64_t read_pool_bytes(paimon::SplitReadDescriptor::File const& file)
{
  if (!file.deletion) return 0;
  if (file.deletion->length < 12) throw std::invalid_argument("Invalid Paimon DV length");
  return static_cast<uint64_t>(file.deletion->length) + 48;
}

// Optional per-file steady-clock timestamps. Only completed reads have an
// end timestamp. Unmasked files leave all fields zero.
struct read_timing {
  int64_t begin_ns{}, read_ns{}, bitmap_ns{}, release_ns{}, end_ns{};
};

// A single split may supply only a file slice. Packed inputs instead consume
// every file of every descriptor, restarting SDK file ordinals at each split.
[[nodiscard]] inline std::vector<file_deletions> read_masks(
  std::span<paimon::SplitReadDescriptor const* const> descriptors,
  std::optional<std::size_t> first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop,
  std::span<read_timing> timings)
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
  if (!timings.empty() && timings.size() != group.size())
    throw std::invalid_argument("Paimon DV timing count mismatch");
  for (auto& timing : timings)
    timing = {};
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
      auto* timing = timings.empty() ? nullptr : &timings[result.size()];
      auto now     = [] {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
      };
      if (timing) timing->begin_ns = now();
      std::vector<uint8_t> bits(packed_size(file.row_count));
      // SDK08 opens an independent local stream per call. The result and
      // iterators stay local and die before the next file uses the reservation.
      try {
        check_stop();
        // Read even a declared zero cardinality to validate the index and CRC.
        if (timing) timing->read_ns = now();
        auto mask = descriptor->ReadDeletionVector(i);
        if (timing) timing->bitmap_ns = now();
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
        if (timing) timing->release_ns = now();
      } catch (paimon_pool_exhausted const&) {
        // Only translate the bounded planning pool refusal, not bad_alloc.
        throw std::length_error("Paimon DV read exceeded the planning pool budget");
      }
      if (timing) timing->end_ns = now();
      result.push_back({source, std::move(bits)});
    }
  }
  check_stop();
  return result;
}
}  // namespace dv

// Borrow the descriptors from one trusted, complete DV snapshot in decoder order.
// The caller pins the plan, provides a thread-safe pool and local filesystem,
// and reserves the maximum read_pool_bytes across these sequential reads per
// concurrent call. Timing storage, if supplied, belongs to this call alone.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  std::span<paimon::SplitReadDescriptor const* const> descriptors,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop               = {},
  std::span<dv::read_timing> timings = {})
{
  return dv::read_masks(descriptors, std::nullopt, positions, max_bitmap_bytes, stop, timings);
}

// A single split can also be resumed at a file boundary. Pruned runs retain
// original file offsets and still require the entire file bitmap.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  paimon::SplitReadDescriptor const* descriptor,
  std::size_t first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop               = {},
  std::span<dv::read_timing> timings = {})
{
  return dv::read_masks({&descriptor, 1}, first_file, positions, max_bitmap_bytes, stop, timings);
}
}  // namespace sirius::op::scan::paimon_parquet
