// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_group.hpp"

#ifdef SIRIUS_PAIMON_DV
#include "op/scan/paimon/paimon_append_plan.hpp"

#include <functional>
#endif

#include <atomic>
#include <cerrno>
#include <deque>
#include <map>
#include <mutex>
#include <system_error>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
using physical_inputs = std::vector<std::shared_ptr<append_split const>>;

#ifdef SIRIUS_PAIMON_DV
inline void bind_dv_files(append_split const& split,
                          std::function<uint64_t(size_t, size_t)> const& scratch,
                          uint64_t capacity,
                          std::vector<std::string>& paths)
{
  // Original descriptor coordinates, before packing or starting a worker.
  // SDK reads within a job are sequential. Live contention belongs to reserve_group.
  for (size_t file = 0; file < split.files.size(); ++file) {
    auto bytes = scratch(split.split_index, file);
    if (bytes > capacity)
      throw paimon_planning_error(
        paimon_refusal::limit,
        "Paimon DV split " + std::to_string(split.split_index) + " file " + std::to_string(file) +
          " needs " + std::to_string(bytes) + " bytes, available " + std::to_string(capacity));
    paths.push_back(split.files[file].path);
  }
}
#endif

// Flatten only the physical read order. The plan still owns all original
// descriptors. Offsets recover their exact coordinates, including on retry.
struct read_layout {
  std::vector<size_t> ends;
  // Exclusive file offsets at changes in the ordered typed partition tuple.
  std::vector<size_t> partition_breaks{};
  size_t partition_prefix(size_t first, size_t width) const
  {
    auto it = std::upper_bound(partition_breaks.begin(), partition_breaks.end(), first);
    return it == partition_breaks.end() ? width : std::min(width, *it - first);
  }
  size_t segment(size_t file) const
  {
    auto it = std::upper_bound(ends.begin(), ends.end(), file);
    if (it == ends.end()) throw std::out_of_range("Unknown Paimon file");
    return it - ends.begin();
  }
  size_t start(size_t i) const { return i ? ends.at(i - 1) : 0; }

  bool accepts(size_t first, size_t width, append_split::eligibility route) const
  {
    // Joining ready jobs can cross a boundary even when each claim was legal.
    return partition_prefix(first, width) == width &&
           (route != append_split::eligibility::raw_dv || prefix(first, width) == width);
  }

  bool can_cut(size_t first, size_t position) const
  {
    return position <= ends[segment(first)] ||
           std::binary_search(ends.begin(), ends.end(), position);
  }

  // An isolated descriptor may use its existing partial-file-range reader.
  // Never attach another descriptor to a fragment.
  size_t prefix(size_t first, size_t width) const
  {
    const auto i   = segment(first);
    const auto end = first + width;
    if (first != start(i) || end <= ends[i]) return std::min(end, ends[i]) - first;
    return *std::prev(std::upper_bound(ends.begin(), ends.end(), end)) - first;
  }
};

inline physical_inputs pack_append_reads(physical_inputs const& inputs, read_layout& layout)
{
  if (inputs.empty()) return {};
  auto const& first = inputs.front();
  if (first->admission == append_split::eligibility::merge) return {};
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const& s = inputs[i];
    if (s->admission != first->admission || s->split_index != i || s.owner_before(first) ||
        first.owner_before(s))
      return {};
  }
  // Alias the plan owner for the lifetime of the last outstanding read.
  struct read_group : append_split {
    std::shared_ptr<append_split const> anchor;
  };
  if (inputs.size() == 1) {
    layout.ends.push_back(first->files.size());
    return inputs;
  }
  auto group = std::make_shared<read_group>(read_group{*first, first});
  layout.ends.push_back(group->files.size());
  for (size_t i = 1; i < inputs.size(); ++i) {
    if (inputs[i]->partition != inputs[i - 1]->partition)
      layout.partition_breaks.push_back(group->files.size());
    auto const& files = inputs[i]->files;
    group->files.insert(group->files.end(), files.begin(), files.end());
    layout.ends.push_back(group->files.size());
  }
  return {std::move(group)};
}

struct workload {
  uint64_t bytes{}, rows{}, bitmap{};
  size_t files{};
  void add(file const& f, bool dv)
  {
    if (uint64_t(f.file_size) > UINT64_MAX - bytes || uint64_t(f.row_count) > UINT64_MAX - rows)
      throw std::overflow_error("Paimon work overflow");
    if (dv) bitmap += (uint64_t(f.row_count) + 7) / 8;
    bytes += f.file_size;
    rows += f.row_count;
    ++files;
  }

  static workload of(group_size const& g)
  {
    return {g.compressed_bytes, g.rows, g.bitmap_bytes, g.files};
  }

  void subtract(workload w)
  {
    if (bytes < w.bytes || rows < w.rows || bitmap < w.bitmap || files < w.files)
      throw std::logic_error("Invalid remaining Paimon work");
    bytes -= w.bytes;
    rows -= w.rows;
    bitmap -= w.bitmap;
    files -= w.files;
  }
};

// The coordinator alone claims fresh intervals. Only coalesced prefixes may
// return shortened suffixes. A later job can finish before the first job.
class append_progress {
 public:
  explicit append_progress(workload total) : remaining_(total) {}

  workload remaining()
  {
    std::lock_guard lock(mutex_);
    return remaining_;
  }

  struct cursor {
    size_t index, first, end;
  };
  std::optional<cursor> next(physical_inputs const& inputs)
  {
    std::lock_guard lock(mutex_);
    if (!tails_.empty()) return tails_.front();
    if (next_ == inputs.size()) return {};
    return cursor{next_, first_, inputs[next_]->files.size()};
  }

  void claimed(cursor selected, workload grant)
  {
    auto count = grant.files;
    std::lock_guard lock(mutex_);
    if (!count || selected.first >= selected.end || count > selected.end - selected.first)
      throw std::logic_error("Invalid Paimon claim");
    auto end = selected.first + count;
    if (selected.index == next_ && selected.first == first_) {
      first_ = end;
      if (end == selected.end) {
        ++next_;
        first_ = 0;
      }
    } else {
      if (tails_.empty() || tails_.front().index != selected.index ||
          tails_.front().first != selected.first || tails_.front().end != selected.end)
        throw std::logic_error("Stale Paimon pack suffix");
      tails_.front().first = end;
      if (end == selected.end) tails_.pop_front();
    }
    remaining_.subtract(grant);
    ++pending_;
  }

  void publish(cursor from, workload tail, uint64_t chunks, uint64_t row_groups)
  {
    auto accepted = from.end - from.first - tail.files;
    std::lock_guard lock(mutex_);
    if (!pending_ || !accepted || from.first >= from.end || accepted > from.end - from.first)
      throw std::logic_error("Invalid Paimon pack progress");
    from.first += accepted;
    if (tail.files) {
      tails_.push_back(from);
      remaining_.bytes += tail.bytes;
      remaining_.rows += tail.rows;
      remaining_.bitmap += tail.bitmap;
      remaining_.files += tail.files;
    }
    --pending_;
    // Observed projected bytes and row-group fanout only affect future choices.
    chunks_     = std::max<uint64_t>(1, chunks / accepted + (chunks % accepted != 0));
    row_groups_ = std::max<uint64_t>(1, row_groups / accepted + (row_groups % accepted != 0));
    shortened_  = from.first < from.end ? accepted : SIZE_MAX;
  }

  bool finished(size_t count)
  {
    std::lock_guard lock(mutex_);
    return next_ == count && !pending_ && tails_.empty();
  }

  size_t forecast(uint64_t workspace, size_t files, uint64_t projected)
  {
    std::lock_guard lock(mutex_);
    // Let the first claim probe the encoding. Until it publishes, avoid
    // reserving many speculative raw prefixes at one byte per file.
    auto chunks = chunks_ ? chunks_ : (pending_ ? projected : 1);
    return std::max<uint64_t>(
      1, std::min({workspace / chunks, files / row_groups_, uint64_t(shortened_)}));
  }

 private:
  std::mutex mutex_;
  workload remaining_;
  std::deque<cursor> tails_;
  size_t next_{}, first_{}, pending_{};
  size_t shortened_{SIZE_MAX};
  uint64_t chunks_{}, row_groups_{1};
};

// Equal shares of projected fixed-width rows (including the DV pass),
// compressed input and file opens. Do not borrow estimated savings against
// either account. One valid file always reaches the atomic reservation.
inline group_size choose_group(append_split const& split,
                               std::span<file const> files,
                               size_t first,
                               group_limits limits,
                               group_capacity capacity,
                               read_layout const& layout,
                               append_progress& progress)
{
  bool dv      = split.admission == append_split::eligibility::raw_dv;
  auto columns = split.projection().size();
  auto minimum = next_group(files.first(1), columns, limits, dv);
  if (!capacity.positions || !capacity.window || capacity.host_bytes < minimum.host_bytes ||
      capacity.device_bytes < minimum.device_bytes)
    return minimum;
  // A transient free position is not the execution parallelism. Guide
  // successive claims by remaining work per executor. Near the tail,
  // amortize the fixed workspace over up to half an initial share. This
  // is a sizing hint only: physical boundaries and hard grants win.
  // A raw claim can feed an executor directly. Balance it once across
  // the wider stage, without subdividing every executor's share again.
  auto total    = progress.remaining();
  auto lanes    = std::min<uint64_t>(limits.preparation_depth, capacity.window);
  auto slots    = dv ? limits.execution_slots : std::max(limits.execution_slots, lanes);
  auto variable = minimum.device_bytes - limits.workspace_bytes;
  auto floor    = std::max<uint64_t>(
    1, std::min<uint64_t>(split.files.size() / slots / 2, limits.workspace_bytes / variable));
  auto shares = std::min<uint64_t>(slots, 1 + (total.files - 1) / floor);
  auto share  = [shares](uint64_t n) { return n / shares + (n % shares != 0); };
  auto count  = std::min(
    files.size(),
    progress.forecast(limits.workspace_bytes, share(total.files), dv ? 1 : minimum.delivery_bytes));
  count              = layout.partition_prefix(first, count);
  limits.host_bytes  = std::min(limits.host_bytes, capacity.host_bytes);
  limits.grant_limit = limits.grant_limit ? std::min(limits.grant_limit, capacity.device_bytes)
                                          : capacity.device_bytes;
  limits.compressed_bytes =
    std::min(limits.compressed_bytes, std::max(minimum.compressed_bytes, share(total.bytes)));
  auto group   = next_group(files.first(count), columns, limits, dv);
  auto rows    = share(total.rows);
  auto masks   = share(total.bitmap);
  size_t width = 0;
  for (auto const& f : files.first(group.files)) {
    auto mask = (uint64_t(f.row_count) + 7) / 8;
    if (uint64_t(f.row_count) > rows || (dv && mask > masks)) break;
    if (dv) masks -= mask;
    rows -= f.row_count;
    ++width;
  }
  width = std::max<size_t>(1, width);
  if (dv) width = layout.prefix(first, width);
  return width == group.files ? group : next_group(files.first(width), columns, limits, dv);
}

// A failed reservation registers a waiter, but competing claims and
// retirement may already have changed the balance. Try one strictly
// narrower multi-file prefix, then atomically claim the progress unit.
// In particular a running join can be waiting for this very input.
template <class Reserve, class Recheck>
auto reserve_prefix(group_size& charge, size_t& attempts, Reserve const& reserve, Recheck recheck)
{
  attempts   = 1;
  auto lease = reserve(charge);
  if (lease || charge.files == 1) return lease;
  if (charge.files > 2) {
    auto smaller = recheck(charge.files - 1);
    if (smaller.files > 1) {
      charge = smaller;
      ++attempts;
      lease = reserve(charge);
      if (lease) return lease;
    }
  }
  charge = recheck(1);
  ++attempts;
  return reserve(charge);
}

// The DV projection is exactly two BIGINTs. Estimate the workspace for
// an indivisible first file from the decoded values and both validity
// masks. This isn't an encoding bound: still check every physical chunk
// against this grant. Never change the hard device or serialized footer cap.
inline group_limits independent_limits(group_limits limits, file const& f, bool dv)
{
  if (dv && limits.workspace_bytes && f.row_count > 0 && f.row_count <= INT32_MAX) {
    auto rows      = uint64_t(f.row_count);
    auto projected = 2 * (rows * sizeof(int64_t) + (rows + 7) / 8);
    if (projected > limits.workspace_bytes) {
      // Compressed/dictionary-encoded chunks may fit under the estimate.
      // Keep every otherwise legal singleton eligible for footer validation.
      auto minimum = next_group({&f, 1}, 2, limits, true);
      auto cap     = limits.grant_limit ? std::min(limits.grant_limit, limits.device_bytes)
                                        : limits.device_bytes;
      limits.workspace_bytes +=
        std::min(projected - limits.workspace_bytes, cap - minimum.device_bytes);
    }
  }
  return limits;
}

// DV mask reads are serial within a claim. Split each execution share
// across preparation lanes so a slow descriptor need not stall the rest.
inline size_t dv_preparation_width(size_t remaining, group_limits limits, group_capacity free)
{
  auto lanes = std::min<uint64_t>(limits.preparation_depth, std::max<size_t>(1, free.window));
  auto share = 1 + (remaining - 1) / limits.execution_slots;
  return 1 + (share - 1) / lanes;
}

// A single execution may have a lower ceiling than the sum of live
// grants. Every snapshot and successful claim is bounded by that sealed
// ceiling. Taking their maximum can underfill, never overdraw, a batch.
struct batch_limit {
  uint64_t host{}, device{};
  void include(group_capacity snapshot, uint64_t h, uint64_t g)
  {
    host   = std::max({host, snapshot.host_bytes, h});
    device = std::max({device, snapshot.device_bytes, g});
  }
  bool fits(group_size const& size) const
  {
    return size.host_bytes <= host && size.device_bytes <= device;
  }
};

// The coordinator already queues completion tickets and gates output. Index
// their payloads only until the first eligible ticket drains them. Never wait
// for a missing neighbour. A ticket absorbed by another returns no batch.
template <class T>
class ready_window {
 public:
  explicit ready_window(size_t depth) : depth_(depth) {}

  template <class Stamp>
  void publish(size_t key, std::unique_ptr<T> value, std::atomic_flag const& accounted, Stamp stamp)
  {
    std::lock_guard lock(mutex_);
    if (ready_.size() >= depth_ || ready_.contains(key))
      throw std::logic_error("Invalid Paimon ready window");
    stamp(*value, ready_.size() + 1);
    ready_.try_emplace(key, std::move(value), accounted);
  }

  void discard(size_t key) noexcept
  {
    typename decltype(ready_)::node_type retired;
    std::lock_guard lock(mutex_);
    retired = ready_.extract(key);
  }

  template <class Fits>
  std::vector<std::unique_ptr<T>> drain(size_t first, Fits fits)
  {
    std::vector<std::unique_ptr<T>> batch;
    std::lock_guard lock(mutex_);
    auto it = ready_.find(first);
    while (
      it != ready_.end() && it->first == first &&
      (batch.empty() || (it->second.accounted.test() && fits(*batch.front(), *it->second.value)))) {
      first += it->second.value->charge.files;
      batch.push_back(std::move(it->second.value));
      it = ready_.erase(it);
    }
    return batch;
  }

 private:
  size_t depth_;
  std::mutex mutex_;
  struct entry {
    std::unique_ptr<T> value;
    // The ticket discards its entry under this same mutex before its
    // flag dies. No reference escapes drain, including on cancellation.
    std::atomic_flag const& accounted;
    entry(std::unique_ptr<T> v, std::atomic_flag const& flag) : value(std::move(v)), accounted(flag)
    {
    }
  };
  std::map<size_t, entry> ready_;
};

struct open_pressure {
  int error{};
  unsigned retries{};
};

// cuCascade reports a failed buffered open as generic_category(errno).
// Never infer exhaustion from an empty return, stale errno or message text.
template <class Open>
bool open_with_pressure(Open open, bool can_cut, open_pressure& pressure)
{
  for (;;) {
    try {
      open();
      return true;
    } catch (std::system_error const& e) {
      if (e.code() != std::make_error_code(std::errc::too_many_files_open) &&
          e.code() != std::make_error_code(std::errc::too_many_files_open_in_system))
        throw;
      if (pressure.error != EMFILE) pressure.error = e.code().value();
      if (can_cut) return false;
      if (pressure.retries) throw;
      ++pressure.retries;
    }
  }
}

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

}  // namespace sirius::op::scan::paimon_parquet
