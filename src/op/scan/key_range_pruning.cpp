/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "op/scan/key_range_pruning.hpp"

#include "cudf/cudf_utils.hpp"
#include "io/parquet_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>

namespace sirius::op::scan {

namespace {

namespace pq = cudf::io::parquet;

// Footer statistics hold PLAIN-encoded values, which are little-endian.
static_assert(std::endian::native == std::endian::little);

/// The file's top-level fields, in file order; none when the schema is malformed. cuDF's reader
/// rewrites the schema it parsed (it can append nodes and re-link children), so the walk is the
/// shared one that follows those links, not a walk of the element array.
std::vector<std::size_t> top_level_fields(pq::FileMetaData const& metadata)
{
  try {
    return sirius::io::parquet_helpers::top_level_schema_indices(metadata);
  } catch (std::exception const&) {
    return {};
  }
}

/// The top-level field that column @p batch_index of a read comes from, or null when the footer
/// does not single one out. See `row_groups_within_key_ranges` for the two ways a read binds.
pq::SchemaElement const* field_read_as(pq::FileMetaData const& metadata,
                                       std::span<std::size_t const> top_level,
                                       std::size_t batch_index,
                                       std::optional<std::vector<std::string>> const& read_names)
{
  auto const named = [&](std::string const& name) {
    return std::ranges::count_if(
      top_level, [&](std::size_t index) { return metadata.schema[index].name == name; });
  };
  pq::SchemaElement const* field = nullptr;
  if (!read_names.has_value()) {
    if (batch_index < top_level.size()) { field = &metadata.schema[top_level[batch_index]]; }
  } else if (batch_index < read_names->size()) {
    auto const found = std::ranges::find_if(top_level, [&](std::size_t index) {
      return metadata.schema[index].name == (*read_names)[batch_index];
    });
    if (found != top_level.end()) { field = &metadata.schema[*found]; }
  }
  // A row group's chunks are told apart by name, so a name two fields share proves nothing.
  return field != nullptr && named(field->name) == 1 ? field : nullptr;
}

/// The cuDF type the reader decodes @p element to, for the leaves whose footer bounds are plain
/// signed integers: INT32 and INT64 holding signed integers or a DATE. Unsigned integers order
/// their bounds differently, and decimals, times and timestamps carry a scale or unit the key
/// range does not, so those answer nullopt.
std::optional<cudf::type_id> signed_integer_leaf_type(pq::SchemaElement const& element)
{
  if (element.num_children != 0 || element.repetition_type == pq::FieldRepetitionType::REPEATED ||
      element.arrow_type.has_value()) {
    return std::nullopt;
  }
  bool const narrow = element.type == pq::Type::INT32;
  if (!narrow && element.type != pq::Type::INT64) { return std::nullopt; }

  // The logical type takes precedence over the deprecated converted type, as it does for the
  // reader.
  if (element.logical_type.has_value() &&
      element.logical_type->type != pq::LogicalType::UNDEFINED) {
    auto const& logical = *element.logical_type;
    if (logical.type == pq::LogicalType::DATE) {
      return narrow ? std::optional{cudf::type_id::TIMESTAMP_DAYS} : std::nullopt;
    }
    if (logical.type != pq::LogicalType::INTEGER || !logical.int_type.has_value() ||
        !logical.int_type->isSigned) {
      return std::nullopt;
    }
    switch (logical.int_type->bitWidth) {
      case 8: return narrow ? std::optional{cudf::type_id::INT8} : std::nullopt;
      case 16: return narrow ? std::optional{cudf::type_id::INT16} : std::nullopt;
      case 32: return narrow ? std::optional{cudf::type_id::INT32} : std::nullopt;
      case 64: return narrow ? std::nullopt : std::optional{cudf::type_id::INT64};
      default: return std::nullopt;
    }
  }
  if (element.converted_type.has_value()) {
    switch (*element.converted_type) {
      case pq::ConvertedType::DATE:
        return narrow ? std::optional{cudf::type_id::TIMESTAMP_DAYS} : std::nullopt;
      case pq::ConvertedType::INT_8:
        return narrow ? std::optional{cudf::type_id::INT8} : std::nullopt;
      case pq::ConvertedType::INT_16:
        return narrow ? std::optional{cudf::type_id::INT16} : std::nullopt;
      case pq::ConvertedType::INT_32:
        return narrow ? std::optional{cudf::type_id::INT32} : std::nullopt;
      case pq::ConvertedType::INT_64:
        return narrow ? std::nullopt : std::optional{cudf::type_id::INT64};
      default: return std::nullopt;
    }
  }
  return narrow ? cudf::type_id::INT32 : cudf::type_id::INT64;
}

/// Whether a column the scan reads as @p type holds the values @p family counts.
bool family_reads(sirius::op::membership_key_family family, cudf::type_id type) noexcept
{
  switch (family) {
    case sirius::op::membership_key_family::signed_int:
      return type == cudf::type_id::INT8 || type == cudf::type_id::INT16 ||
             type == cudf::type_id::INT32 || type == cudf::type_id::INT64;
    case sirius::op::membership_key_family::date_days: return type == cudf::type_id::TIMESTAMP_DAYS;
    default: return false;
  }
}

/// One PLAIN-encoded footer bound of an INT32 or INT64 chunk as an integer.
std::optional<std::int64_t> plain_integer(std::optional<std::vector<std::uint8_t>> const& bytes,
                                          pq::Type physical)
{
  if (!bytes.has_value()) { return std::nullopt; }
  if (physical == pq::Type::INT32 && bytes->size() == sizeof(std::int32_t)) {
    std::int32_t value = 0;
    std::memcpy(&value, bytes->data(), sizeof(value));
    return value;
  }
  if (physical == pq::Type::INT64 && bytes->size() == sizeof(std::int64_t)) {
    std::int64_t value = 0;
    std::memcpy(&value, bytes->data(), sizeof(value));
    return value;
  }
  return std::nullopt;
}

/// The smallest and largest value a footer records for a chunk.
struct footer_bounds {
  std::int64_t low  = 0;
  std::int64_t high = 0;
};

/// The bounds of a signed INT32 or INT64 chunk, or nullopt when the footer has no pair to trust.
///
/// `min_value`/`max_value` are in the order the footer names for the column and mean nothing
/// without one, so they count only under @p type_ordered. The deprecated `min`/`max` were always
/// compared as signed values, which is the order of these types, so they serve otherwise.
std::optional<footer_bounds> bounds_of(pq::Statistics const& statistics,
                                       pq::Type physical,
                                       bool type_ordered)
{
  auto const pair = [physical](auto const& low_bytes,
                               auto const& high_bytes) -> std::optional<footer_bounds> {
    auto const low  = plain_integer(low_bytes, physical);
    auto const high = plain_integer(high_bytes, physical);
    if (!low.has_value() || !high.has_value() || *low > *high) { return std::nullopt; }
    return footer_bounds{*low, *high};
  };
  if (type_ordered) {
    if (auto const current = pair(statistics.min_value, statistics.max_value)) { return current; }
  }
  return pair(statistics.min, statistics.max);
}

/// Whether the footer says the statistics of leaf @p leaf follow the order of its type.
bool type_ordered(pq::FileMetaData const& metadata, std::size_t leaf)
{
  return metadata.column_orders.has_value() && leaf < metadata.column_orders->size() &&
         (*metadata.column_orders)[leaf].type == pq::ColumnOrder::TYPE_ORDER;
}

/// A key range resolved against one footer.
struct resolved_range {
  pq::SchemaElement const* field = nullptr;
  std::size_t chunk              = 0;  ///< Where the field's chunk was in the last row group
  std::int64_t min               = 0;
  std::int64_t max               = 0;
};

/// The position of top-level leaf @p range.field among @p chunks, or nullopt when it is not there.
/// A row group's chunks follow the schema's leaves in order, so the position rarely moves between
/// row groups; the last one is tried first.
std::optional<std::size_t> chunk_of(std::vector<pq::ColumnChunk> const& chunks,
                                    resolved_range& range)
{
  auto const holds = [&](pq::ColumnChunk const& chunk) {
    auto const& path = chunk.meta_data.path_in_schema;
    return chunk.meta_data.type == range.field->type && path.size() == 1 &&
           path.front() == range.field->name;
  };
  if (range.chunk < chunks.size() && holds(chunks[range.chunk])) { return range.chunk; }
  auto const found = std::ranges::find_if(chunks, holds);
  if (found == chunks.end()) { return std::nullopt; }
  range.chunk = static_cast<std::size_t>(found - chunks.begin());
  return range.chunk;
}

}  // namespace

std::vector<key_range_column> key_range_columns(
  sirius::op::dynamic_filter_snapshot const& filters,
  scan_plan const& plan,
  std::span<sirius::logical_type const> returned_types)
{
  std::vector<key_range_column> columns;
  for (auto const& [column_index, filter] : filters.entries()) {
    auto const& range = filter->key_range();
    // A filter that keeps NULL probe rows cannot rule a row group out by its values.
    if (!range.has_value() || filter->preserves_nulls()) { continue; }
    if (column_index >= plan.output_layout.size()) { continue; }
    auto const& entry = plan.output_layout[column_index];
    if (entry.source != scan_plan::output_entry::DATA || entry.idx >= plan.data_columns.size()) {
      continue;
    }
    auto const& column = plan.data_columns[entry.idx];
    if (column.primary_idx >= returned_types.size()) { continue; }
    auto const type = sirius::get_cudf_type(returned_types[column.primary_idx]);
    if (!type.has_value() || !family_reads(range->family, type->id())) { continue; }
    columns.push_back({entry.idx, type->id(), *range});
  }
  return columns;
}

key_range_selection row_groups_within_key_ranges(
  pq::FileMetaData const& metadata,
  std::span<cudf::size_type const> row_groups,
  std::span<key_range_column const> columns,
  std::optional<std::vector<std::string>> const& read_names)
{
  auto const top_level = top_level_fields(metadata);
  std::vector<resolved_range> ranges;
  ranges.reserve(columns.size());
  for (auto const& column : columns) {
    if (!family_reads(column.range.family, column.type) || column.range.min > column.range.max) {
      continue;
    }
    auto const* field = field_read_as(metadata, top_level, column.batch_index, read_names);
    // The file must store the column as the type the scan reads it as: a bound of another type
    // (a wider integer the scan narrows, a column another file retyped) proves nothing here.
    if (field == nullptr || signed_integer_leaf_type(*field) != column.type) { continue; }
    ranges.push_back({field, 0, column.range.min, column.range.max});
  }

  key_range_selection selection;
  selection.row_groups.reserve(row_groups.size());
  for (auto const row_group : row_groups) {
    bool compared = false;
    bool outside  = false;
    if (row_group >= 0 && static_cast<std::size_t>(row_group) < metadata.row_groups.size()) {
      auto const& chunks = metadata.row_groups[static_cast<std::size_t>(row_group)].columns;
      for (auto& range : ranges) {
        auto const chunk = chunk_of(chunks, range);
        if (!chunk.has_value()) { continue; }
        auto const bounds = bounds_of(
          chunks[*chunk].meta_data.statistics, range.field->type, type_ordered(metadata, *chunk));
        if (!bounds.has_value()) { continue; }
        compared = true;
        if (bounds->high < range.min || bounds->low > range.max) {
          outside = true;
          break;
        }
      }
    }
    if (compared) { ++selection.compared; }
    if (!outside) { selection.row_groups.push_back(row_group); }
  }
  return selection;
}

}  // namespace sirius::op::scan
