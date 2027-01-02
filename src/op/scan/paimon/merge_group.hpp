// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
// One snapshot-bound split in descriptor file order. The caller must establish
// the schema, version rule and completeness of the file inventory with the SDK.
// A run lists file ordinals in key order, never in version precedence order.
struct merge_file {
  std::string path;
  int64_t row_count;
  std::optional<int64_t> min_key, max_key;
  int64_t file_size{};  // Required by the native decoder for physical identity.
};
struct merge_group {
  std::vector<std::vector<std::size_t>> runs;
};
// Physical payload types in projection order. Decimal scale is the cuDF
// exponent (e.g. -2 for cents). Every payload column may contain nulls.
// The standalone reducer and workspace model accept multiple fixed-width
// payload columns for component tests and future wide-table milestones; M2
// physical scan admission currently binds a single BIGINT payload column.
struct merge_field {
  enum kind : uint8_t { bigint, decimal64, date } type;
  int32_t scale{};
};
struct merge_layout {
  std::vector<merge_file> files;
  std::vector<merge_group> groups;
  std::vector<merge_field> payload{{merge_field::bigint}};
  std::array<std::string, 2> names{};  // Owned SDK key and value names, in writer order.
  bool decoded_bounds{};               // Physical read plans supply runs, never file key bounds.
};

namespace merge_detail {
// The caller already validated ordinal coverage and strictly increasing keys
// inside each batch. Endpoints arrive in section/run/file/batch order.
inline std::optional<int64_t> validate_endpoints(merge_layout const& plan,
                                                 std::optional<int64_t> previous_section,
                                                 merge_group const& group,
                                                 std::span<int64_t const> endpoints,
                                                 auto batch_count)
{
  auto require = [](bool ok, char const* message) {
    if (!ok) throw std::runtime_error(message);
  };
  auto next = endpoints.begin();
  std::optional<int64_t> section_end;
  for (auto const& run : group.runs) {
    auto previous = previous_section;
    for (auto index : run) {
      auto const& input = plan.files[index];
      auto const count  = batch_count(index);
      if (!count || count > size_t(endpoints.end() - next) / 2)
        throw std::runtime_error("Missing Paimon MERGE endpoints");
      if (!plan.decoded_bounds) require(*next == *input.min_key, "Paimon MERGE key bounds");
      if (previous) require(*previous < *next, "Paimon MERGE unordered run or section");
      for (std::size_t i = 1; i < count; ++i) {
        next += 2;
        require(next[-1] < *next, "Paimon MERGE unordered run");
      }
      if (!plan.decoded_bounds) require(next[1] == *input.max_key, "Paimon MERGE key bounds");
      previous = next[1];
      if (!section_end || *previous > *section_end) section_end = previous;
      next += 2;
    }
  }
  if (next != endpoints.end()) throw std::runtime_error("Extra Paimon MERGE endpoints");
  return section_end;
}

inline uint64_t add_bytes(uint64_t bytes, uint64_t count, uint64_t width = 1)
{
  if (width && count > (UINT64_MAX - bytes) / width)
    throw std::length_error("Paimon MERGE size overflow");
  return bytes + count * width;
}

struct layout_size {
  uint64_t bytes = sizeof(merge_layout);
  void add(uint64_t count, uint64_t width) { bytes = add_bytes(bytes, count, width); }
  void text(uint64_t capacity)
  {
    add(capacity, 1);
    add(1, 1);  // Null terminator, also charged for inline strings.
  }
};
}  // namespace merge_detail

// Called before the first layout allocation, on the planner-validated
// physical split. The caller accounts for its outer storage and backing.
// The physical plan and converter reserve empty vectors at their final size. On
// the supported libstdc++ ABI, copied strings have capacity max(size, SSO).
// Count at least sizeof(string) even for a short name and check the actual
// capacities against this bound before publishing the scan.
template <typename Split>
inline uint64_t merge_layout_host_bound(Split const& split)
{
  auto const fields = split.projection();
  if (fields.size() != 4 || split.files.empty())
    throw std::invalid_argument("Incomplete Paimon MERGE split");
  merge_detail::layout_size size;
  auto const n = split.files.size();
  size.add(n, sizeof(merge_file));
  size.add(n, sizeof(merge_group));
  size.add(1, sizeof(merge_field));
  // Each file occurs once, and no run is empty.
  size.add(n, sizeof(std::vector<std::size_t>) + sizeof(std::size_t));
  for (auto const& f : split.files)
    size.text(std::max(f.path.size(), sizeof(std::string)));
  // Include temporary storage for the two projected names.
  size.add(2, sizeof(std::string));
  size.text(std::max(fields[0].name.size(), sizeof(std::string)));
  size.text(std::max(fields[3].name.size(), sizeof(std::string)));
  // Validation uses two fixed-size scratch vectors, never a hash table.
  size.add(n, sizeof(std::string_view) + sizeof(uint8_t));
  return size.bytes;
}

inline uint64_t merge_layout_host_bytes(merge_layout const& layout)
{
  merge_detail::layout_size size;
  size.add(layout.files.capacity(), sizeof(merge_file));
  size.add(layout.groups.capacity(), sizeof(merge_group));
  size.add(layout.payload.capacity(), sizeof(merge_field));
  for (auto const& name : layout.names)
    size.text(name.capacity());
  for (auto const& f : layout.files)
    size.text(f.path.capacity());
  for (auto const& group : layout.groups) {
    size.add(group.runs.capacity(), sizeof(std::vector<std::size_t>));
    for (auto const& run : group.runs)
      size.add(run.capacity(), sizeof(std::size_t));
  }
  return size.bytes;
}

// Only a fully validated plan may decline for a known execution limit.
// Arithmetic and descriptor failures must never authorize CPU fallback.
struct merge_capacity_error final : public std::length_error {
  using std::length_error::length_error;
};

// Validate the partition independently of which eligible version wins.
inline void validate_merge_groups(merge_layout const& plan, std::size_t max_runs)
{
  auto const& files = plan.files;
  if (plan.groups.empty() || plan.groups.size() > files.size())
    throw std::invalid_argument("Missing Paimon merge group");

  int64_t total_rows = 0;
  size_t widest      = 0;
  std::vector<std::string_view> paths;
  paths.reserve(files.size());
  for (auto const& f : files) {
    paths.push_back(f.path);
    if (f.path.empty() || f.row_count <= 0 ||
        (plan.decoded_bounds ? (f.min_key || f.max_key)
                             : (!f.min_key || !f.max_key || *f.min_key > *f.max_key)))
      throw std::invalid_argument("Invalid Paimon merge file");
    if (f.row_count > std::numeric_limits<int64_t>::max() - total_rows)
      throw std::overflow_error("Paimon merge row count overflow");
    total_rows += f.row_count;
    if (plan.decoded_bounds) continue;
    // Strict keys must fit the inclusive interval, including at signed extrema.
    auto span = uint64_t(*f.max_key) - uint64_t(*f.min_key);
    if ((f.row_count == 1 && span != 0) || span < uint64_t(f.row_count - 1))
      throw std::invalid_argument("Impossible Paimon key bounds");
  }

  std::sort(paths.begin(), paths.end());
  if (std::adjacent_find(paths.begin(), paths.end()) != paths.end())
    throw std::invalid_argument("Invalid Paimon merge file");
  std::vector<uint8_t> seen(files.size());
  std::optional<int64_t> previous_group_end;
  for (auto const& group : plan.groups) {
    if (group.runs.empty()) throw std::invalid_argument("Empty Paimon merge group");
    widest  = std::max(widest, group.runs.size());
    auto lo = std::numeric_limits<int64_t>::max();
    auto hi = std::numeric_limits<int64_t>::min();
    for (auto const& run : group.runs) {
      if (run.empty()) throw std::invalid_argument("Empty Paimon run");
      std::optional<int64_t> previous;
      for (auto i : run) {
        if (i >= files.size()) throw std::invalid_argument("Invalid Paimon file ordinal");
        if (seen[i]) throw std::invalid_argument("Repeated Paimon merge input");
        seen[i] = true;
        if (plan.decoded_bounds) continue;
        auto const& f = files[i];
        if (previous && *f.min_key <= *previous)
          throw std::invalid_argument("Unordered Paimon files");
        previous = f.max_key;
        lo       = std::min(lo, *f.min_key);
        hi       = std::max(hi, *f.max_key);
      }
    }
    if (plan.decoded_bounds) continue;
    // Outputs are concatenated in descriptor order. Sorting the bounds here
    // would conceal a reversed group and produce an unordered result.
    if (previous_group_end && lo <= *previous_group_end)
      throw std::invalid_argument("Overlapping or reversed Paimon groups");
    previous_group_end = hi;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::invalid_argument("Missing Paimon merge input");

  if (plan.payload.empty() || plan.payload.size() > std::numeric_limits<int32_t>::max() - 3)
    throw std::invalid_argument("Invalid Paimon payload width");
  for (auto field : plan.payload) {
    if (field.type == merge_field::decimal64 && field.scale >= -18 && field.scale <= 0) continue;
    if ((field.type == merge_field::bigint || field.type == merge_field::date) && !field.scale)
      continue;
    throw std::invalid_argument("Invalid Paimon payload type");
  }
  if (total_rows > std::numeric_limits<int32_t>::max())
    throw merge_capacity_error("Paimon merge row limit");
  if (widest > max_runs) throw merge_capacity_error("Paimon merge run limit");
}

// File ordinals imply adjacent storage only for a single physical decoder
// table. Independent batches can fragment even a single file.
enum class merge_storage { decoded_table, independent_batches };

namespace merge_detail {
// A positive fractional count would truncate before deciding whether to pack a run.
template <typename T>
concept batch_count_value =
  std::integral<std::remove_cvref_t<T>> && !std::same_as<std::remove_cvref_t<T>, bool> &&
  sizeof(T) <= sizeof(uint64_t);

template <typename F>
concept batch_counter = requires(F& count, std::size_t i) {
  { count(i) } -> batch_count_value;
};

template <batch_counter BatchCount>
inline uint64_t validated_workspace_bytes(merge_layout const& plan,
                                          bool independent,
                                          BatchCount&& batch_count)
{
  uint64_t const dates = std::count_if(plan.payload.begin(), plan.payload.end(), [](auto field) {
    return field.type == merge_field::date;
  });
  uint64_t const wide_fields = 1 + plan.payload.size() - dates;  // Include the key.
  // validate_merge_groups bounds the sum of positive row counts by INT32_MAX.
  // Even 8 * n and the additional alignment padding therefore fit uint64_t.
  auto round  = [](uint64_t n) { return (n + 255) / 256 * 256; };
  auto output = [&](uint64_t rows) {
    auto mask = round((rows + 7) / 8);
    return add_bytes(
      add_bytes(0, wide_fields, round(8 * rows) + mask), dates, round(4 * rows) + mask);
  };
  auto table = [&](uint64_t rows) {
    return add_bytes(output(rows), round(8 * rows) + round(rows) + 2 * round((rows + 7) / 8));
  };
  // One allocation unit per fixed-width input view covers its device
  // descriptor and offsets. Use actual batch counts when known; otherwise row
  // count bounds nonempty batch fragmentation.
  auto concat = [&](uint64_t pieces, uint64_t columns) {
    return add_bytes(0, pieces, columns * 256);
  };
  uint64_t peak = 0, retained = 0, total_rows = 0;
  for (auto const& group : plan.groups) {
    uint64_t n = 0, packed = 0, pieces = 0;
    for (auto const& run : group.runs) {
      auto next       = run.front();
      bool contiguous = true;
      uint64_t rows = 0, batches = 0;
      for (auto i : run) {
        if (i != next++) contiguous = false;
        rows += plan.files[i].row_count;
        auto const count = batch_count(i);
        if constexpr (std::is_signed_v<decltype(count)>) {
          if (count <= 0) throw std::invalid_argument("Missing Paimon MERGE batch count");
        } else if (count == 0) {
          throw std::invalid_argument("Missing Paimon MERGE batch count");
        }
        batches = add_bytes(batches, static_cast<uint64_t>(count));
      }
      n += rows;
      if (!contiguous || (independent && batches > 1)) {
        packed += rows;
        pieces = add_bytes(pieces, batches);
      }
    }
    total_rows += n;
    auto full    = table(n);
    auto winners = full - round(8 * n) - round((n + 7) / 8);
    auto columns = wide_fields + dates + 2;
    auto runs    = group.runs.size();
    // At most floor(runs/2) disjoint intermediate tables feed a pairwise
    // merge. Their rows fit in one full table, but each additional table
    // rounds its own data and mask buffers independently.
    auto scratch = 2 * round(8 * n);
    if (runs > 2) {
      scratch = add_bytes(scratch, table(packed));
      scratch = add_bytes(scratch, runs / 2 - 1, columns * 2 * 256);
    }
    // A single borrowed run skips both packing and merge. Drop one full
    // table, retaining the allowance for predicates, compaction and output.
    auto const full_tables = runs == 1 && packed == 0 ? 1 : 2;
    auto reduction         = add_bytes(std::max(winners, scratch), full_tables, full);
    if (pieces) reduction = std::max(reduction, add_bytes(table(packed), concat(pieces, columns)));
    // Previous sections retain only key and payload. The three kind
    // scalars and one reduction scalar each own data and validity.
    peak     = std::max(peak, add_bytes(retained, add_bytes(reduction, 8 * 256)));
    retained = add_bytes(retained, output(n));
  }
  if (plan.groups.size() > 1 && plan.decoded_bounds && !independent) {
    auto joined = add_bytes(retained, output(total_rows));
    peak = std::max(peak, add_bytes(joined, concat(plan.groups.size(), wide_fields + dates)));
  }
  return peak;
}

template <batch_counter BatchCount>
inline uint64_t workspace_bytes(merge_layout const& plan,
                                std::size_t max_runs,
                                bool independent,
                                BatchCount&& batch_count)
{
  validate_merge_groups(plan, max_runs);
  return validated_workspace_bytes(plan, independent, std::forward<BatchCount>(batch_count));
}
}  // namespace merge_detail

// The reduction grant includes the retained winners. The decoder and the
// final delivery copy have separate grants. Library scratch routed through
// the supplied resource must fit the same cap as the explicit allocations.
template <merge_detail::batch_counter BatchCount>
inline uint64_t deduplicate_workspace(merge_layout const& plan,
                                      std::size_t max_runs,
                                      BatchCount&& batch_count)
{
  return merge_detail::workspace_bytes(plan, max_runs, true, std::forward<BatchCount>(batch_count));
}

inline uint64_t deduplicate_workspace(merge_layout const& plan,
                                      std::size_t max_runs,
                                      merge_storage storage = merge_storage::decoded_table)
{
  if (storage == merge_storage::independent_batches)
    return merge_detail::workspace_bytes(
      plan, max_runs, true, [&](std::size_t i) { return uint64_t(plan.files[i].row_count); });
  return merge_detail::workspace_bytes(plan, max_runs, false, [](std::size_t) { return 1ULL; });
}
}  // namespace sirius::op::scan::paimon_parquet
