// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_group.hpp"

#ifdef SIRIUS_PAIMON_DV
#include <functional>
#endif

#include <cerrno>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
using physical_inputs = std::vector<std::shared_ptr<append_split const>>;

#ifdef SIRIUS_PAIMON_DV
inline group_limits independent_limits(group_limits limits, file const& f, bool dv);

inline void bind_dv_files(append_split const& split,
                          std::function<uint64_t(size_t, size_t)> const& scratch,
                          uint64_t capacity,
                          std::vector<std::string>& paths,
                          std::optional<group_limits> limits = std::nullopt)
{
  // Original descriptor coordinates, before packing or starting a worker.
  // SDK reads within a job are sequential. Live contention belongs to reserve_group.
  for (size_t file = 0; file < split.files.size(); ++file) {
    // Only a returned size above the fixed pool is a capacity refusal.
    // Errors from the descriptor callback retain their original type.
    auto bytes = scratch(split.split_index, file);
    if (bytes > capacity)
      throw decode_capacity_error(
        "Paimon DV split " + std::to_string(split.split_index) + " file " + std::to_string(file) +
        " needs " + std::to_string(bytes) + " bytes, available " + std::to_string(capacity));
    auto const& f = split.files[file];
    if (limits && limits->workspace_bytes && limits->footer_bytes_per_file && f.row_count > 0 &&
        f.row_count <= INT32_MAX && f.file_size > 12) {
      auto const eff      = independent_limits(*limits, f, true);
      auto const headroom = uint64_t(f.file_size) > UINT64_MAX - eff.workspace_bytes
                              ? UINT64_MAX
                              : eff.workspace_bytes + uint64_t(f.file_size);
      auto const needed   = dv_compaction_scratch_bytes(uint64_t(f.row_count));
      if (headroom < needed)
        throw decode_capacity_error(
          "Paimon DV split " + std::to_string(split.split_index) + " file " + std::to_string(file) +
          " needs " + std::to_string(needed) + " compaction scratch bytes, available " +
          std::to_string(headroom));
    }
    paths.push_back(f.path);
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

// Destruction releases the copied files before either grant or original plan.
struct read_group {
  std::shared_ptr<void const> backing;
  std::shared_ptr<append_split const> anchor;
  append_split split;
};

inline physical_inputs pack_append_reads(physical_inputs const& inputs,
                                         read_layout& layout,
                                         std::shared_ptr<void const> backing = {})
{
  if (inputs.empty()) return {};
  auto const& first = inputs.front();
  if (first->admission == append_split::eligibility::merge) return {};
  size_t count = 0, breaks = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const& s = inputs[i];
    if (s->admission != first->admission || s->split_index != i || s.owner_before(first) ||
        first.owner_before(s))
      return {};
    if (s->files.size() > SIZE_MAX - count) throw std::length_error("Paimon file count overflow");
    count += s->files.size();
    if (i && s->partition != inputs[i - 1]->partition) ++breaks;
  }
  layout.ends.reserve(inputs.size());
  if (inputs.size() == 1) {
    layout.ends.push_back(first->files.size());
    return inputs;
  }
  layout.partition_breaks.reserve(breaks);
  auto group     = std::make_shared<read_group>();
  group->backing = std::move(backing);
  group->anchor  = first;
  auto& packed   = group->split;
  packed         = {first->snapshot_id,
                    first->schema_id,
                    first->split_index,
                    first->fields,
                    {},
                    first->admission,
                    first->binding,
                    first->projection_count,
                    first->partition};
  packed.files.reserve(count);
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i && inputs[i]->partition != inputs[i - 1]->partition)
      layout.partition_breaks.push_back(packed.files.size());
    auto const& files = inputs[i]->files;
    packed.files.insert(packed.files.end(), files.begin(), files.end());
    layout.ends.push_back(packed.files.size());
  }
  return {std::shared_ptr<append_split const>(std::move(group), &packed)};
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
    size_t retry_limit{SIZE_MAX};
    size_t width() const { return std::min(end - first, retry_limit); }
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
      tails_.front().first       = end;
      tails_.front().retry_limit = SIZE_MAX;
      if (end == selected.end) tails_.pop_front();
    }
    remaining_.subtract(grant);
    ++pending_;
  }

  void publish(cursor from, workload tail, uint64_t chunks, bool schema_cut = false)
  {
    auto accepted = from.end - from.first - tail.files;
    std::lock_guard lock(mutex_);
    if (!pending_ || !accepted || from.first >= from.end || accepted > from.end - from.first)
      throw std::logic_error("Invalid Paimon pack progress");
    from.first += accepted;
    if (tail.files) {
      // Only the next claim on this suffix should back off. Other jobs may
      // publish in between, and a schema boundary says nothing about capacity.
      if (!schema_cut) from.retry_limit = accepted;
      tails_.push_back(from);
      remaining_.bytes += tail.bytes;
      remaining_.rows += tail.rows;
      remaining_.bitmap += tail.bitmap;
      remaining_.files += tail.files;
    }
    --pending_;
    // Projected bytes already sum all row groups. Budget files against bytes per file.
    // A fully pruned group provides no sample of the cost of reading a file.
    if (chunks) chunks_ = chunks / accepted + (chunks % accepted != 0);
  }

  bool finished(size_t count)
  {
    std::lock_guard lock(mutex_);
    return next_ == count && !pending_ && tails_.empty();
  }

  size_t forecast(uint64_t workspace, size_t files)
  {
    std::lock_guard lock(mutex_);
    return std::max<uint64_t>(1, std::min(workspace / chunks_, uint64_t(files)));
  }

 private:
  std::mutex mutex_;
  workload remaining_;
  std::deque<cursor> tails_;
  size_t next_{}, first_{}, pending_{};
  uint64_t chunks_{1};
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
  auto total    = progress.remaining();
  auto slots    = limits.execution_slots;
  auto variable = minimum.device_bytes - limits.workspace_bytes;
  auto floor    = std::max<uint64_t>(
    1, std::min<uint64_t>(split.files.size() / slots / 2, limits.workspace_bytes / variable));
  auto shares = std::min<uint64_t>(slots, 1 + (total.files - 1) / floor);
  auto share  = [shares](uint64_t n) { return n / shares + (n % shares != 0); };
  auto count =
    std::min(files.size(), progress.forecast(limits.workspace_bytes, share(total.files)));
  count              = layout.partition_prefix(first, count);
  limits.host_bytes  = std::min(limits.host_bytes, capacity.host_bytes);
  limits.grant_limit = limits.grant_limit ? std::min(limits.grant_limit, capacity.device_bytes)
                                          : capacity.device_bytes;
  limits.compressed_bytes =
    std::min(limits.compressed_bytes, std::max(minimum.compressed_bytes, share(total.bytes)));
  auto group            = next_group(files.first(count), columns, limits, dv);
  auto rows             = share(total.rows);
  auto masks            = share(total.bitmap);
  uint64_t packed_rows  = 0;
  uint64_t packed_bytes = 0;
  size_t width          = 0;
  for (auto const& f : files.first(group.files)) {
    auto mask = (uint64_t(f.row_count) + 7) / 8;
    if (uint64_t(f.row_count) > rows || (dv && mask > masks)) break;
    if (dv && width &&
        dv_compaction_scratch_bytes(packed_rows + uint64_t(f.row_count)) >
          limits.workspace_bytes + packed_bytes + uint64_t(f.file_size)) {
      break;
    }
    if (dv) masks -= mask;
    rows -= f.row_count;
    packed_rows += uint64_t(f.row_count);
    packed_bytes += uint64_t(f.file_size);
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
      // When a prefix is already open (`can_cut`), shorten immediately so execution
      // can drain and close those descriptors instead of holding them while waiting.
      if (can_cut) return false;
      if (pressure.retries) throw;
      ++pressure.retries;
      // On the first indivisible file, yield once to catch an in-flight close()
      // without sleeping on a preparation worker or holding partial descriptors.
      std::this_thread::yield();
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
