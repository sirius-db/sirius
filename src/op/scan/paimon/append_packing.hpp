// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_group.hpp"

#include <atomic>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
using physical_inputs = std::vector<std::shared_ptr<append_split const>>;

// A single metadata job may shorten its read at a footer boundary.
// Publish the actual width together with the existing coalescer handoff.
struct append_progress {
  std::atomic_bool busy{false};
  size_t completed{};

  void publish(size_t files) noexcept
  {
    completed = files;
    busy.store(false);
  }

  // Only the claim owner calls this after observing !busy. Retrying a
  // denied reservation at the same cursor cannot consume the width twice.
  void advance(physical_inputs const& reads, size_t& index, size_t& first)
  {
    if (completed > reads[index]->files.size() - first)
      throw std::logic_error("Invalid Paimon read progress");
    first += std::exchange(completed, 0);
    if (first == reads[index]->files.size()) {
      ++index;
      first = 0;
    }
  }
};

// Return false only at a legal boundary between independent files.
// A single oversized file must still fail on its own.
inline bool admit_chunk(uint64_t bytes, uint64_t& remaining, bool can_split)
{
  if (bytes > remaining) {
    if (can_split) return false;
    throw std::length_error("Paimon projected chunks exceed decode workspace");
  }
  remaining -= bytes;
  return true;
}

// Called after validation of the bound plan. Only adjacent singletons of this
// scan can share a read. Keep the SDK split array and descriptor indices intact.
inline physical_inputs pack_append_reads(physical_inputs const& inputs, group_limits limits)
{
  if (inputs.size() < 2 || limits.files < 2) return {};
  auto const& first = inputs.front();
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const& s = inputs[i];
    if (s->admission != append_split::eligibility::independent_append || s->split_index != i ||
        s->files.size() != 1 || s.owner_before(first) || first.owner_before(s))
      return {};
  }
  // The first alias retains the common owner even during delayed retirement.
  struct read_group : append_split {
    std::shared_ptr<append_split const> anchor;
  };
  physical_inputs reads;
  for (size_t i = 0; i < inputs.size();) {
    auto group  = std::make_shared<read_group>(read_group{*inputs[i], inputs[i]});
    auto& files = group->files;
    for (size_t j = 1; j < 4 && j < inputs.size() - i; ++j)
      files.push_back(inputs[i + j]->files.front());
    auto width = next_group(files, group->projection().size(), limits).files;
    files.resize(width);
    if (width == 1)
      reads.push_back(inputs[i]);
    else
      reads.push_back(std::move(group));
    i += width;
  }
  if (reads.size() == inputs.size()) return {};
  return reads;
}
}  // namespace sirius::op::scan::paimon_parquet
