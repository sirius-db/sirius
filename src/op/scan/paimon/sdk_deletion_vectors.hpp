// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/deletion_mask_plan.hpp"
#include "op/scan/paimon/paimon_pool_exhausted.hpp"
#include "op/scan/paimon/sdk_row_selection.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace sirius::op::scan::paimon_parquet {

namespace dv {
// The public descriptor hides index length. Reserve a share per concurrent
// job in the existing window. The query pool enforces the actual byte limit.
// A zero-capacity indexed scan must fail admission, not wait indefinitely.
inline uint64_t selection_share(uint64_t capacity, size_t window)
{
  return std::max<uint64_t>(1, capacity / std::max<size_t>(1, window));
}

// Synchronous SDK index reads and lock waits are non-preemptible; check_stop
// bounds entry, exclusive retry and completion. CRoaring bitmap storage uses
// its own C heap outside the SDK MemoryPool.
inline auto read_selection(auto const& file, std::shared_mutex* gate, auto check_stop)
{
  if (!gate) return file.ReadRowSelection();
  try {
    std::shared_lock lock(*gate);
    check_stop();
    return file.ReadRowSelection();
  } catch (paimon_pool_exhausted const&) {
    // A large index may fit alone. Drop all partial SDK allocations and
    // the shared lock before a single exclusive attempt on this plan.
    check_stop();
    std::unique_lock lock(*gate);
    check_stop();
    return file.ReadRowSelection();
  }
}

// Classify known corruption diagnostics into static labels without echoing paths.
// Match anchored message prefixes and status categories so table paths containing
// substrings such as "crc" cannot trigger false classifications. Lowercase
// cardinality/position prefixes cover append_file_compaction_planner.cpp.
inline char const* failure_detail(paimon::Status const& status)
{
  auto const text = status.message();
  if (status.IsInvalid()) {
    if (text.starts_with("Deletion vector CRC32 mismatch") ||
        text.starts_with("Deletion vector CRC mismatch"))
      return " (CRC mismatch)";
    if (text.starts_with("Invalid bitmap length:") ||
        text.starts_with("Size not match, actual size:"))
      return " (invalid bitmap)";
    if (text.starts_with("Deletion vector cardinality mismatch") ||
        text.starts_with("deletion vector cardinality") ||
        text.starts_with("invalid deletion vector cardinality"))
      return " (cardinality mismatch)";
    if (text.starts_with("Invalid deletion vector positions") ||
        text.starts_with("invalid deletion vector positions"))
      return " (invalid positions)";
  }
  if (status.IsInvalid() || status.IsIOError()) {
    if (text.starts_with("Truncated deletion") || text.starts_with("Incomplete deletion vector"))
      return " (truncated index)";
  }
  return "";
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
  std::span<read_timing> timings,
  std::shared_mutex* gate)
{
  auto check_stop = [&] {
    if (stop.stop_requested()) throw query_interrupted{};
  };
  check_stop();
  if (descriptors.empty() || positions.state() != row_position_state::identity ||
      !positions.domain() || positions.domain()->files.empty())
    throw std::invalid_argument("Paimon DV requires descriptors and original positions");

  auto const& group = positions.domain()->files;
  auto const& runs  = positions.domain()->file_runs;
  if (!timings.empty() && timings.size() != group.size())
    throw std::invalid_argument("Paimon DV timing count mismatch");
  for (auto& timing : timings)
    timing = {};
  positions.validate(positions.input_domain_length());
  if (first_file) {
    validate_disjoint_runs(*positions.domain());
  } else {
    if (runs.size() != group.size())
      throw std::invalid_argument("Packed Paimon DV requires complete files");
  }

  // Validate every binding before opening any index. Dense masks are charged
  // against the remaining group budget before allocation. ALL needs no bytes.
  auto const first   = first_file.value_or(0);
  std::size_t offset = 0;
  for (auto descriptor : descriptors) {
    check_stop();
    if (!descriptor || descriptor->GetReadType() != paimon::SplitReadDescriptor::ReadType::RAW_FILE)
      throw std::invalid_argument("Paimon DV requires a RAW descriptor");
    auto const& files = descriptor->Files();
    auto const count  = first_file ? group.size() : files.size();
    if (!count || first >= files.size() || count > files.size() - first ||
        count > group.size() - offset)
      throw std::invalid_argument("Missing Paimon DV file decisions");
    for (std::size_t i = 0; i < count; ++i, ++offset) {
      check_stop();
      auto const& plan = files[first + i];
      auto const& file = plan.FileMeta();
      if (file.file_path != group[offset].identity || file.row_count != group[offset].rows ||
          file.row_count <= 0 || file.file_size <= 0 || plan.FileFormat() != "parquet")
        throw std::invalid_argument("Paimon DV file association mismatch");
      if (!first_file && runs[offset] != lineage_domain::file_run{offset, 0, file.row_count})
        throw std::invalid_argument("Packed Paimon DV requires original file order and offsets");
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
      auto* timing       = timings.empty() ? nullptr : &timings[result.size()];
      auto now           = [] {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
      };
      if (timing) timing->begin_ns = now();
      try {
        check_stop();
        // Read even a declared zero cardinality to validate the index and CRC.
        if (timing) timing->read_ns = now();
        auto mask = read_selection(file, gate, check_stop);
        if (timing) timing->bitmap_ns = now();
        if (!mask.ok()) {
          if (mask.status().IsCancelled()) check_stop();
          throw std::runtime_error("Paimon DV read failed: " + mask.status().CodeAsString() +
                                   failure_detail(mask.status()));
        }
        check_stop();
        auto bits = pack_selection(mask.value(), source.rows, max_bitmap_bytes, check_stop);
        if (!bits) {
          result.push_back({source, no_deletions{}});
          if (timing) *timing = {};
          continue;
        }
        max_bitmap_bytes -= bits->size();
        result.push_back({source, std::move(*bits)});
        if (timing) timing->release_ns = now();
      } catch (paimon_pool_exhausted const&) {
        // Only translate the bounded planning pool refusal, not bad_alloc.
        throw std::length_error("Paimon DV read exceeded the planning pool budget");
      }
      if (timing) timing->end_ns = now();
    }
  }
  check_stop();
  return result;
}
}  // namespace dv

// Borrow the descriptors from one trusted, complete DV snapshot in decoder order.
// The caller pins the plan, provides a thread-safe pool and local filesystem,
// and reserves one preparation share for these sequential reads. Timing storage, if supplied,
// belongs to this call alone.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  std::span<paimon::SplitReadDescriptor const* const> descriptors,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop               = {},
  std::span<dv::read_timing> timings = {},
  std::shared_mutex* gate            = nullptr)
{
  return dv::read_masks(
    descriptors, std::nullopt, positions, max_bitmap_bytes, stop, timings, gate);
}

// A single split can also be resumed at a file boundary. Pruned runs retain
// original file offsets and still require the entire file bitmap.
[[nodiscard]] inline std::vector<file_deletions> read_sdk_deletions(
  paimon::SplitReadDescriptor const* descriptor,
  std::size_t first_file,
  row_lineage const& positions,
  std::size_t max_bitmap_bytes,
  std::stop_token stop               = {},
  std::span<dv::read_timing> timings = {},
  std::shared_mutex* gate            = nullptr)
{
  return dv::read_masks(
    {&descriptor, 1}, first_file, positions, max_bitmap_bytes, stop, timings, gate);
}
}  // namespace sirius::op::scan::paimon_parquet
