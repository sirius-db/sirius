// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/paimon_split.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
// Only deterministic admission failures on valid inputs are replayable before execution.
struct decode_capacity_error final : public std::length_error {
  using std::length_error::length_error;
};

struct group_limits {
  // Run limit for MOR only. Independent reads use resource limits.
  std::size_t files;
  uint64_t compressed_bytes, host_bytes, device_bytes;
  // Reserved separately from compressed inputs and output buffers.
  uint64_t footer_bytes_per_file, workspace_bytes;
  // Separate from the legacy Append decoder cap. Zero adds no further limit.
  uint64_t grant_limit{};
  uint64_t execution_slots{1}, preparation_depth{1}, handle_share{};
  // Only requested partition constants, computed from the bound projection.
  size_t partition_columns{};
};

struct group_capacity {
  uint64_t host_bytes, device_bytes;
  size_t window;
  size_t positions{SIZE_MAX};  // Free execution + waiting positions, including this claim.
  uint64_t dv_bytes{};
};

struct group_size {
  std::size_t files{};
  uint64_t rows{}, compressed_bytes{}, host_bytes{}, device_bytes{}, bitmap_bytes{},
    delivery_bytes{}, reduction_bytes{}, partition_bytes{}, dv_bytes{};

  // device_bytes is the full grant. Neither the reduction nor the final
  // pipeline copy may lend space to the decoder.
  uint64_t decode_bytes() const
  {
    if (delivery_bytes >= device_bytes || reduction_bytes >= device_bytes - delivery_bytes ||
        partition_bytes >= device_bytes - delivery_bytes - reduction_bytes)
      throw std::length_error("Invalid Paimon group grant");
    return device_bytes - delivery_bytes - reduction_bytes - partition_bytes;
  }
};

// Validate the whole hint before statistics can discard rows. A SQL residual
// cannot recover a match lost by pruning with a malformed branch of an OR.
inline bool valid_filter(filter_node const& node, std::span<field const> fields, size_t depth = 0)
{
  if (depth > filter_node::max_depth) return false;
  using op   = filter_node::op;
  using kind = filter_literal::kind;
  // Only known operations can safely apply the all-NULL row group shortcut.
  if (node.operation > op::is_not_null) return false;
  if (node.operation == op::and_op || node.operation == op::or_op) {
    return node.literals.empty() && !node.children.empty() &&
           std::ranges::all_of(node.children, [&](auto const& child) {
             return valid_filter(child, fields, depth + 1);
           });
  }
  auto const col = std::ranges::find(fields, node.field_id, &field::id);
  if (col == fields.end() || !node.children.empty()) return false;
  if (node.operation == op::is_null || node.operation == op::is_not_null)
    return node.literals.empty();
  bool const list = node.operation == op::in_list || node.operation == op::not_in_list;
  if (node.literals.empty() || (!list && node.literals.size() != 1)) return false;
  return std::ranges::all_of(node.literals, [&](auto const& lit) {
    if (lit.type == kind::bigint) return !col->precision && !col->signed_byte;
    return col->scale == 2 && ((lit.type == kind::decimal12 && col->precision == 12) ||
                               (lit.type == kind::decimal15 && col->precision == 15));
  });
}

// Only a validated hint reaches the reader. Bound the left-folded cuDF AST
// and its device scalars to one full SQL IN list. Larger hints still get
// footer pruning and the SQL residual. Zero means no safe reader predicate.
inline constexpr size_t max_reader_literals = 64;
inline size_t reader_literals(filter_node const& node, auto const& columns)
{
  using op = filter_node::op;
  if (node.children.empty()) return columns.contains(node.field_id) ? node.literals.size() : 0;
  size_t count = 0;
  for (auto const& child : node.children) {
    auto const n = reader_literals(child, columns);
    if (!n && node.operation == op::or_op) return 0;
    if (n > max_reader_literals - count) return max_reader_literals + 1;
    count += n;
  }
  return count;
}

inline void validate(append_split const& split,
                     std::unordered_set<std::string_view>& paths,
                     std::span<size_t const> partition_breaks = {})
{
  bool const dv    = split.admission == append_split::eligibility::raw_dv;
  bool const merge = split.admission == append_split::eligibility::merge;
  auto projection  = split.projection();
  if (split.partition.size() > split.fields.size())
    throw std::invalid_argument("Invalid Paimon partition width");
  auto data_fields = split.fields.size() - split.partition.size();
  for (size_t i = 0; i < split.partition.size(); ++i) {
    auto const& key = split.partition[i];
    auto column     = split.mapped_append()
                        ? std::find_if(split.fields.begin(),
                                   split.fields.end(),
                                   [&](auto const& f) { return f.id == key.field_id; })
                        : split.fields.begin() + data_fields + i;
    if (column == split.fields.end() || key.field_id != column->id || column->precision ||
        column->signed_byte || (!key.value && !column->nullable))
      throw std::invalid_argument("Invalid BIGINT Paimon partition");
  }
  if (dv || merge) {
    if (data_fields != 5) throw std::invalid_argument("Incomplete keyed schema");
    auto const& key      = split.fields[0];
    auto const& value    = split.fields[merge ? 3 : 1];
    auto const& sequence = split.fields[merge ? 1 : 2];
    auto const& kind     = split.fields[merge ? 2 : 3];
    if (split.schema_id != 0 || split.binding != append_split::mapping::field_ids ||
        split.projection().size() != (merge ? 4u : 2u) || key != field{0, key.name, 0, 0, false} ||
        value != field{1, value.name, 0, 0, true} ||
        sequence != field{2147483646, "_SEQUENCE_NUMBER", 0, 0, false} ||
        kind != field{2147483645, "_VALUE_KIND", 0, 0, false, true} ||
        split.fields[4] != field{1073741823, "_KEY_" + key.name, 0, 0, false})
      throw std::invalid_argument("Invalid Paimon keyed physical schema");
  }
  if ((!dv && !merge && split.admission != append_split::eligibility::independent_append) ||
      split.snapshot_id <= 0 || split.schema_id < 0 || split.files.empty() ||
      (split.binding != append_split::mapping::field_ids &&
       split.binding != append_split::mapping::same_schema_names))
    throw std::invalid_argument("Incomplete Paimon append split");
  std::unordered_set<int32_t> ids;
  std::unordered_set<std::string_view> names;
  for (auto const& f : split.fields) {
    if ((!dv && !merge && f.signed_byte) || f.id < 0 || !ids.insert(f.id).second ||
        f.name.empty() || f.name.find('.') != std::string::npos || !names.insert(f.name).second ||
        (f.precision != 0 && (f.precision < 10 || f.precision > 18)) || f.scale < 0 ||
        f.scale > f.precision)
      throw std::invalid_argument("Unsupported Paimon field mapping");
  }
  // The original splits are checked before packing. The flattened copy only
  // retains the first tuple, so later runs use their own first file as witness.
  size_t run = 0;
  for (size_t file_index = 0; file_index < split.files.size(); ++file_index) {
    if (!partition_breaks.empty() && file_index == partition_breaks.front()) {
      run              = file_index;
      partition_breaks = partition_breaks.subspan(1);
    }
    auto const& f = split.files[file_index];
    if (f.pushdown_filter && !valid_filter(*f.pushdown_filter, split.fields))
      throw std::invalid_argument("Invalid Paimon pushdown filter");
    if (f.mapping.empty() != split.files.front().mapping.empty() ||
        (!f.mapping.empty() && f.mapping.size() != projection.size()))
      throw std::invalid_argument("Inconsistent Paimon mapped projection");
    for (size_t i = 0; i < f.mapping.size(); ++i) {
      auto const& m      = f.mapping[i];
      auto const& target = projection[i];
      auto writer        = std::get_if<field>(&m.from);
      auto part          = std::get_if<partition_value>(&m.from);
      auto key = std::find_if(split.partition.begin(), split.partition.end(), [&](auto const& p) {
        return p.field_id == target.id;
      });
      if (m.target != target || (key != split.partition.end()) != bool(part) ||
          (part && (part->field_id != target.id || (!part->value && !target.nullable) ||
                    (run == 0 ? *part != *key : m.from != split.files[run].mapping[i].from))) ||
          (std::holds_alternative<null_value>(m.from) &&
           (!target.nullable || f.schema_id == split.schema_id)) ||
          (writer &&
           (writer->id != target.id ||
            (f.schema_id == split.schema_id && writer->name != target.name) ||
            writer->precision != target.precision || writer->scale != target.scale ||
            writer->nullable != target.nullable || writer->signed_byte != target.signed_byte ||
            writer->name.empty() || writer->name.find('.') != writer->name.npos)))
        throw std::invalid_argument("Inconsistent Paimon mapped field");
    }
    if (f.schema_id < 0 || f.schema_id > split.schema_id ||
        (f.schema_id != split.schema_id && !split.mapped_append()) || f.row_count <= 0 ||
        f.file_size <= 12 || !f.path.starts_with('/') || f.path.find('\0') != std::string::npos ||
        !paths.insert(f.path).second)
      throw std::invalid_argument("Unsupported Paimon append file");
  }
}

inline void validate(append_split const& split, std::span<size_t const> partition_breaks = {})
{
  std::unordered_set<std::string_view> paths;
  validate(split, paths, partition_breaks);
}

// One input has one snapshot and one projection. Each physical file is
// decoded whole, so it cannot also belong to a second split of this input.
inline void validate_input(std::span<std::shared_ptr<append_split const> const> splits)
{
  if (splits.empty() || !splits.front()) throw std::invalid_argument("Missing Paimon input");
  auto const& first = *splits.front();
  std::unordered_set<size_t> indices;
  std::unordered_set<std::string_view> paths;
  for (auto const& split : splits) {
    if (!split || !indices.insert(split->split_index).second ||
        split->snapshot_id != first.snapshot_id || split->schema_id != first.schema_id ||
        split->admission != first.admission || split->binding != first.binding ||
        split->mapped_append() != first.mapped_append() || split->fields != first.fields ||
        split->partition.size() != first.partition.size() ||
        split->projection().size() != first.projection().size())
      throw std::invalid_argument("Inconsistent Paimon append input");
    validate(*split, paths);
  }
}

// Rows are bounded by the int32 decoder limit before either calculation.
inline uint64_t rounded_device_bytes(uint64_t n) { return ((n + 255) / 256) * 256; }
// DV upload windows share one allocation with the 16-byte run descriptors.
// The BOOL8 column is allocated separately. Runs are bounded by input rows.
inline uint64_t dv_mask_bound(uint64_t bitmap, uint64_t runs, uint64_t rows)
{
  return rounded_device_bytes(bitmap + 16 * runs) + rounded_device_bytes(rows);
}

inline uint64_t decoded_column_bytes(uint64_t rows, uint64_t width = 8)
{
  return rounded_device_bytes(rows * width) + rounded_device_bytes((rows + 7) / 8);
}

inline uint64_t partition_column_bytes(uint64_t rows)
{
  return 2 * decoded_column_bytes(rows) + 2 * rounded_device_bytes(1);
}

// Reuse retired Parquet workspace and compressed bytes. cuDF 26.12 copy_if
// holds an INT32 index per row alongside Thrust selection. For small batches
// the padded CUB scan state (32 padding entries plus up to 32 tiles at 8 B)
// takes two 256 B units. Three nested alias alignments and the selected count
// take four more. Keep the larger per-row allowance as tile storage grows.
// Recheck the temporary MR peak when changing cuDF, CCCL or the DV schema.
inline uint64_t dv_compaction_scratch_bytes(uint64_t rows)
{
  if (!rows) return 0;
  if (rows > (UINT64_MAX - 255) / 16) throw std::overflow_error("Paimon DV scratch overflow");
  constexpr uint64_t selection = 6 * 256;
  return std::max(rounded_device_bytes(16 * rows),
                  rounded_device_bytes(sizeof(int32_t) * rows) + selection);
}

// The trailer excludes both magic words and the four-byte length. Keep the
// existing per-object parser guard until cuDF exposes bounded host parsing.
// This charge covers serialized bytes, not a bound on shared metadata RSS.
// Adding it to the full compressed input can nearly double the host claim
// for small files. Keep that upper bound through retirement, even on a cut.
inline uint64_t footer_allowance(file const& f, group_limits limits)
{
  if (f.file_size <= 12) throw std::invalid_argument("Invalid Parquet envelope");
  // Serialized metadata excludes the leading magic and the eight-byte trailer.
  return std::min<uint64_t>(f.file_size - 12, limits.footer_bytes_per_file);
}

// Pick a prefix of the remaining files from this split only. The full file is
// an upper bound on the selected compressed ranges. Round data and masks per
// column for device allocation. These are reservations, not peak measurements.
inline group_size next_group(std::span<file const> files,
                             std::size_t columns,
                             group_limits limits,
                             bool dv    = false,
                             bool merge = false)
{
  if ((merge && (dv || columns != 4)) || !columns || !limits.workspace_bytes ||
      !limits.footer_bytes_per_file)
    throw std::invalid_argument("Missing Paimon decode limits");
  if (columns > INT32_MAX || limits.partition_columns > INT32_MAX)
    throw std::length_error("Invalid Paimon projection width");
  group_size g{};
  uint64_t metadata = 0;
  auto scalars =
    files.empty()
      ? 0
      : std::count_if(
          files.front().mapping.begin(), files.front().mapping.end(), [](auto const& m) {
            return std::holds_alternative<partition_value>(m.from);
          });
  for (auto const& f : files) {
    if (f.row_count <= 0 || f.file_size <= 12)
      throw std::invalid_argument("Invalid file dimensions");
    // Never apply the first file's projection or typed constants to a
    // different layout. A shortened MERGE is rejected by whole_merge_group.
    // The same projected fields can hide a different unprojected schema.
    if (f.schema_id != files.front().schema_id || f.mapping != files.front().mapping ||
        (!merge && f.pushdown_filter != files.front().pushdown_filter))
      break;
    if (!g.files && uint64_t(f.file_size) > UINT64_MAX - limits.workspace_bytes)
      throw std::overflow_error("Paimon workspace grant overflow");
    if ((merge && g.files >= limits.files) ||
        (!merge && limits.handle_share && g.files >= limits.handle_share / 2) ||
        uint64_t(f.row_count) > std::numeric_limits<int32_t>::max() - g.rows ||
        uint64_t(f.file_size) > limits.compressed_bytes - g.compressed_bytes)
      break;
    auto rows       = g.rows + f.row_count;
    auto bytes      = g.compressed_bytes + f.file_size;
    auto per_column = decoded_column_bytes(rows);
    // MERGE has three INT64 columns plus one signed INT8 row kind.
    auto narrow = merge ? decoded_column_bytes(rows, 1) : 0;
    // File bitmaps are packed separately. Reserve even when the descriptor
    // later supplies a no-deletions decision for this file.
    auto bitmap = g.bitmap_bytes + (dv ? (uint64_t(f.row_count) + 7) / 8 : 0);
    auto footer = footer_allowance(f, limits);
    if (bytes > limits.host_bytes || bitmap > limits.host_bytes - bytes ||
        metadata > limits.host_bytes - bytes - bitmap ||
        footer > limits.host_bytes - bytes - bitmap - metadata || bytes > limits.device_bytes ||
        limits.workspace_bytes > limits.device_bytes - bytes ||
        narrow > limits.device_bytes - bytes - limits.workspace_bytes ||
        columns - size_t(merge) >
          (limits.device_bytes - bytes - limits.workspace_bytes - narrow) / per_column)
      break;
    auto decode_bytes =
      bytes + limits.workspace_bytes + narrow + (columns - size_t(merge)) * per_column;
    // Mapped RAW broadcasts partition values before visibility. Output and
    // masks are included above. Account for each scalar's value and validity.
    auto scalar_bytes = 2 * rounded_device_bytes(1);
    if (uint64_t(scalars) > (limits.device_bytes - decode_bytes) / scalar_bytes) break;
    decode_bytes += scalars * scalar_bytes;
    // The final release() copies the visible view into the pipeline allocator
    // while the decoded and filtered tables are both live. Leave room for both
    // the filtered output and that copy, even if every row survives.
    auto delivery      = merge ? 0 : columns * per_column;
    auto remaining     = limits.device_bytes - decode_bytes;
    uint64_t reduction = 0;
    if (dv) {
      // Unknown hits at admission. W is bounded by the full packed bitmap.
      // One 16-byte run per full file shares the upload. BOOL8 is separate.
      // apply_deletion_vectors charges only selected windows, zero on no hits.
      // `reduction` bounds explicit `mr` buffers; cuDF's transient O(rows)
      // stream-compaction scratch (`dv_compaction_scratch_bytes(rows)`) uses
      // the default stream resource, reusing `limits.workspace_bytes` +
      // retired `compressed_bytes` inside the task's stream reservation.
      auto masks = dv_mask_bound(bitmap, g.files + 1, rows);
      if (masks > remaining || delivery > (remaining - masks) / 2) break;
      reduction = masks + delivery;
    }
    if (delivery > UINT64_MAX - decode_bytes - reduction)
      throw std::overflow_error("Paimon delivery grant overflow");
    // One scalar (value + validity), its broadcast column and the pipeline
    // copy. Keep this separate from both the decoder and DV/MOR workspace.
    auto base          = decode_bytes + reduction + delivery;
    auto per_partition = partition_column_bytes(rows);
    if (limits.partition_columns &&
        (base > limits.device_bytes ||
         limits.partition_columns > (limits.device_bytes - base) / per_partition))
      break;
    auto partition   = limits.partition_columns * per_partition;
    auto const total = base + partition;
    if (limits.grant_limit && total > limits.grant_limit) {
      if (g.files) break;
      throw decode_capacity_error("Paimon group needs " + std::to_string(total) +
                                  " device bytes, available " + std::to_string(limits.grant_limit));
    }
    metadata += footer;
    g = {g.files + 1,
         rows,
         bytes,
         bytes + bitmap + metadata,
         total,
         bitmap,
         delivery,
         reduction,
         partition};
  }
  if (!g.files && !files.empty()) {
    if (!merge) {
      auto const& f = files.front();
      auto bytes    = uint64_t(f.file_size) + footer_allowance(f, limits);
      auto mask     = dv ? (uint64_t(f.row_count) + 7) / 8 : 0;
      if (mask > UINT64_MAX - bytes) throw std::overflow_error("Paimon host grant overflow");
      if (bytes + mask > limits.host_bytes)
        throw decode_capacity_error("Paimon file needs " + std::to_string(bytes + mask) +
                                    " host bytes, available " + std::to_string(limits.host_bytes));
    }
    throw decode_capacity_error("Paimon file exceeds decode budget");
  }
  return g;
}

// Reject deterministic file-size and row-count failures before admitting
// any work. This does not reserve capacity or advance the live cursor.
inline std::vector<group_size> validate_input(
  std::span<std::shared_ptr<append_split const> const> splits, group_limits limits)
{
  validate_input(splits);
  std::vector<group_size> groups;
  for (auto const& split : splits) {
    if (split->admission == append_split::eligibility::merge)
      throw std::invalid_argument("MERGE requires a complete layout");
    auto remaining = std::span<file const>{split->files};
    while (!remaining.empty()) {
      auto const group = next_group(remaining,
                                    split->projection().size(),
                                    limits,
                                    split->admission == append_split::eligibility::raw_dv);
      groups.push_back(group);
      remaining = remaining.subspan(group.files);
    }
  }
  return groups;
}
}  // namespace sirius::op::scan::paimon_parquet
