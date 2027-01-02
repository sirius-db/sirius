/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "op/scan/paimon/deletion_mask_plan.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sirius::op::scan::paimon_parquet {
namespace {
// Ignore pruned positions even when they share a byte with the decoded range.
bool has_deletion(std::span<uint8_t const> bytes, int64_t first, int64_t end)
{
  auto const left  = 0xffu << (first % 8);
  auto const right = 0xffu >> (7 - (end - 1) % 8);
  if (bytes.size() == 1) return bytes.front() & left & right;
  return (bytes.front() & left) || (bytes.back() & right) ||
         std::any_of(bytes.begin() + 1, bytes.end() - 1, [](auto b) { return b != 0; });
}

// The caller has validated file bounds, so first + count cannot overflow.
auto ordered_runs(lineage_domain const& domain)
{
  // Sort only the lookup order. Output offsets must still follow the decoder.
  struct selection {
    lineage_domain::file_run const* run;
    std::size_t index;
  };
  std::vector<selection> order;
  for (auto const& run : domain.file_runs) {
    if (!run.count) continue;
    order.push_back({&run, order.size()});
  }
  std::sort(order.begin(), order.end(), [](auto a, auto b) {
    return std::tie(a.run->file, a.run->first) < std::tie(b.run->file, b.run->first);
  });
  for (std::size_t i = 1; i < order.size(); ++i) {
    auto const& prev = *order[i - 1].run;
    auto const& curr = *order[i].run;
    if (curr.file == prev.file && curr.first < prev.first + prev.count)
      throw std::invalid_argument("Overlapping Paimon deletion vector ranges");
  }
  return order;
}
}  // namespace

void dv::validate_disjoint_runs(lineage_domain const& domain)
{
  if (domain.file_runs.size() > 1) (void)ordered_runs(domain);
}

dv::mask_plan dv::plan_masks(row_lineage const& positions,
                             cudf::size_type rows,
                             std::span<file_deletions const> files,
                             std::stop_token stop)
{
  if (stop.stop_requested()) throw query_interrupted{};
  if (positions.state() != row_position_state::identity || !positions.domain())
    throw std::invalid_argument("Paimon deletion vectors require original file positions");
  auto const& domain = *positions.domain();
  if (files.empty() || files.size() != domain.files.size())
    throw std::invalid_argument("Incomplete Paimon deletion vector coverage");
  positions.validate(rows);

  mask_plan plan;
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
    if (bits.size() > std::numeric_limits<std::size_t>::max() - plan.charge.host)
      throw std::length_error("Paimon deletion vector size overflow");
    plan.charge.host += bits.size();
  }

  auto order    = ordered_runs(domain);
  int64_t begin = 0;
  for (auto const& run : domain.file_runs) {
    if (!run.count) continue;
    plan.runs.push_back({-1, begin});
    begin += run.count;
  }
  std::size_t file = files.size(), uploaded = 0, window_end = 0;
  for (auto [run, index] : order) {
    if (stop.stop_requested()) throw query_interrupted{};
    if (file != run->file) {
      file       = run->file;
      window_end = 0;
    }
    auto const next = run->first + run->count;
    auto bits       = std::get_if<std::vector<uint8_t>>(&files[file].mask);
    if (!bits) continue;

    auto const start = static_cast<std::size_t>(run->first / 8);
    auto const end   = static_cast<std::size_t>((next - 1) / 8 + 1);
    auto bytes       = std::span<uint8_t const>(*bits).subspan(start, end - start);
    if (!has_deletion(bytes, run->first, next)) continue;
    // Disjoint rows can share a boundary byte. Merge it without bridging a gap.
    if (window_end && start <= window_end) {
      auto& last = plan.windows.back();
      last       = {last.data(), last.size() + end - window_end};
      uploaded += end - window_end;
    } else {
      plan.windows.push_back(bytes);
      uploaded += bytes.size();
    }
    window_end           = end;
    plan.runs[index].bit = static_cast<int64_t>(uploaded - bytes.size()) * 8 + run->first % 8;
  }

  // Both the window bytes and the run count are bounded by the validated INT32 row count.
  if (uploaded) plan.charge.device = uploaded + plan.runs.size() * sizeof(mask_run) + rows;
  return plan;
}

deletion_mask_bytes measure_deletion_masks(row_lineage const& positions,
                                           cudf::size_type rows,
                                           std::span<file_deletions const> files,
                                           std::stop_token stop)
{
  return dv::plan_masks(positions, rows, files, stop).charge;
}
}  // namespace sirius::op::scan::paimon_parquet
