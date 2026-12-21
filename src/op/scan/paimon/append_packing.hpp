// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_group.hpp"

#include <deque>
#include <mutex>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
using physical_inputs = std::vector<std::shared_ptr<append_split const>>;

// Only a shortened pack depends on its previous footer. The coordinator
// owns the next fresh index and retains a denied cursor. The coalescer
// publishes a continuation only after accepting the prepared prefix.
class append_progress {
 public:
  struct cursor {
    size_t index, first;
  };

  std::optional<cursor> next(size_t count)
  {
    std::lock_guard lock(mutex_);
    if (!tails_.empty()) return tails_.front();
    if (next_ == count) return {};
    return cursor{next_, 0};
  }

  // A tail may arrive during reservation. Commit only the original
  // selection, and only after both the lease and the job exist.
  void claimed(cursor selected)
  {
    std::lock_guard lock(mutex_);
    if (!selected.first) {
      if (selected.index != next_) throw std::logic_error("Stale Paimon pack");
      ++next_;
      return;
    }
    if (tails_.empty() || tails_.front().index != selected.index ||
        tails_.front().first != selected.first)
      throw std::logic_error("Stale Paimon pack suffix");
    tails_.pop_front();
  }

  void publish(cursor from, size_t accepted, size_t total)
  {
    if (!accepted || from.first >= total || accepted > total - from.first)
      throw std::logic_error("Invalid Paimon pack progress");
    std::lock_guard lock(mutex_);
    from.first += accepted;
    if (from.first < total)
      tails_.push_back(from);
    else
      ++finished_;
  }

  bool finished(size_t count)
  {
    std::lock_guard lock(mutex_);
    return finished_ == count;
  }

 private:
  std::mutex mutex_;
  std::deque<cursor> tails_;
  size_t next_{}, finished_{};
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
