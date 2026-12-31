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
        (f.schema_id != split.schema_id &&
         (!split.mapped_append() || split.binding != append_split::mapping::field_ids)) ||
        f.row_count <= 0 || f.file_size <= 12 || !f.path.starts_with('/') ||
        f.path.find('\0') != std::string::npos || !paths.insert(f.path).second)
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
    if (uint64_t(f.row_count) > std::numeric_limits<int32_t>::max() - g.rows) break;
    auto rows       = g.rows + f.row_count;
    auto bytes      = __uint128_t{g.compressed_bytes} + f.file_size;
    auto per_column = decoded_column_bytes(rows);
    // MERGE has three INT64 columns plus one signed INT8 row kind.
    auto narrow = merge ? decoded_column_bytes(rows, 1) : 0;
    // File bitmaps are packed separately. Reserve even when the descriptor
    // later supplies a no-deletions decision for this file.
    auto bitmap = g.bitmap_bytes + (dv ? (uint64_t(f.row_count) + 7) / 8 : 0);
    auto footer = footer_allowance(f, limits);
    // Calculate the full charge before comparing it with a configured limit.
    // An unrepresentable grant is an arithmetic error, not a capacity refusal.
    // With INT32 rows and widths even all column products fit in 128 bits.
    auto const host         = bytes + bitmap + metadata + footer;
    auto const scalar_bytes = 2 * rounded_device_bytes(1);
    auto const decode       = bytes + limits.workspace_bytes + narrow +
                        __uint128_t{per_column} * (columns - size_t(merge)) +
                        __uint128_t{scalar_bytes} * scalars;
    // release() copies into the pipeline while the filtered table is still live.
    // MERGE adds its own two-column delivery and reducer in whole_merge_group.
    auto const copy = merge ? 0 : __uint128_t{per_column} * columns;
    // DV reserves separate upload and BOOL8 allocations plus the filtered copy.
    // Stream-compaction scratch uses workspace and retired compressed bytes.
    auto const reduce   = dv ? dv_mask_bound(bitmap, g.files + 1, rows) + copy : 0;
    auto const parts    = __uint128_t{partition_column_bytes(rows)} * limits.partition_columns;
    auto const required = decode + reduce + copy + parts;
    if (host > UINT64_MAX || required > UINT64_MAX) {
      // Independent reads may still split at the previous file.
      if (!merge && g.files) break;
      throw std::overflow_error("Paimon group grant overflow");
    }
    // The legacy RAW cap covers decode alone. grant_limit covers all live buffers.
    if ((merge && g.files >= limits.files) ||
        (!merge && limits.handle_share && g.files >= limits.handle_share / 2) ||
        bytes > limits.compressed_bytes || host > limits.host_bytes ||
        decode > limits.device_bytes ||
        ((dv || limits.partition_columns) && required > limits.device_bytes))
      break;
    auto const total = static_cast<uint64_t>(required);
    if (limits.grant_limit && total > limits.grant_limit) {
      if (g.files) break;
      throw decode_capacity_error("Paimon group needs " + std::to_string(total) +
                                  " device bytes, available " + std::to_string(limits.grant_limit));
    }
    metadata += footer;
    g = {g.files + 1,
         rows,
         static_cast<uint64_t>(bytes),
         static_cast<uint64_t>(host),
         total,
         bitmap,
         static_cast<uint64_t>(copy),
         static_cast<uint64_t>(reduce),
         static_cast<uint64_t>(parts)};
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
