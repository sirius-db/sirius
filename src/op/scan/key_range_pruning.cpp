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
#include "op/dynamic_filter/dynamic_filter_key_domain.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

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
[[nodiscard]] std::vector<std::size_t> top_level_fields(pq::FileMetaData const& metadata)
{
  try {
    return sirius::io::parquet_helpers::top_level_schema_indices(metadata);
  } catch (std::exception const&) {
    return {};
  }
}

/// The top-level field that column @p batch_index of a read comes from, or null when the footer
/// has none. See `row_groups_within_key_ranges` for the two ways a read binds.
[[nodiscard]] pq::SchemaElement const* field_read_as(
  pq::FileMetaData const& metadata,
  std::span<std::size_t const> top_level,
  std::size_t batch_index,
  std::optional<std::vector<std::string>> const& read_names,
  std::size_t column_count)
{
  // A place in the read is a column of the scan only when the read gives the scan's columns one
  // for one: as many names as the scan has columns, or a file with as many top-level columns.
  auto const produced = read_names.has_value() ? read_names->size() : top_level.size();
  if (produced != column_count || batch_index >= produced) { return nullptr; }
  if (!read_names.has_value()) { return &metadata.schema[top_level[batch_index]]; }
  auto const name_of = [&](std::size_t index) -> std::string const& {
    return metadata.schema[index].name;
  };
  auto const found = std::ranges::find(top_level, (*read_names)[batch_index], name_of);
  return found != top_level.end() ? &metadata.schema[*found] : nullptr;
}

[[nodiscard]] constexpr std::optional<cudf::type_id> signed_integer_of_width(int bits) noexcept
{
  switch (bits) {
    case 8: return cudf::type_id::INT8;
    case 16: return cudf::type_id::INT16;
    case 32: return cudf::type_id::INT32;
    case 64: return cudf::type_id::INT64;
    default: return std::nullopt;
  }
}

/// The cuDF type the reader decodes @p element to, for the leaves whose footer bounds are plain
/// signed integers: INT32 and INT64 holding signed integers or a DATE. Unsigned integers order
/// their bounds differently, and decimals, times and timestamps carry a scale or unit the key
/// range does not, so those answer nullopt.
[[nodiscard]] std::optional<cudf::type_id> signed_integer_leaf_type(
  pq::SchemaElement const& element)
{
  if (element.num_children != 0 || element.repetition_type == pq::FieldRepetitionType::REPEATED ||
      element.arrow_type.has_value()) {
    return std::nullopt;
  }
  bool const narrow = element.type == pq::Type::INT32;
  if (!narrow && element.type != pq::Type::INT64) { return std::nullopt; }

  // What the annotation says the integers are. The logical type takes precedence over the
  // deprecated converted type, as it does for the reader; no annotation means plain integers.
  std::optional<cudf::type_id> annotated;
  if (element.logical_type.has_value() &&
      element.logical_type->type != pq::LogicalType::UNDEFINED) {
    auto const& logical = *element.logical_type;
    if (logical.type == pq::LogicalType::DATE) {
      annotated = cudf::type_id::TIMESTAMP_DAYS;
    } else if (logical.type == pq::LogicalType::INTEGER && logical.int_type.has_value() &&
               logical.int_type->isSigned) {
      annotated = signed_integer_of_width(logical.int_type->bitWidth);
    }
  } else if (element.converted_type.has_value()) {
    switch (*element.converted_type) {
      case pq::ConvertedType::DATE: annotated = cudf::type_id::TIMESTAMP_DAYS; break;
      case pq::ConvertedType::INT_8: annotated = cudf::type_id::INT8; break;
      case pq::ConvertedType::INT_16: annotated = cudf::type_id::INT16; break;
      case pq::ConvertedType::INT_32: annotated = cudf::type_id::INT32; break;
      case pq::ConvertedType::INT_64: annotated = cudf::type_id::INT64; break;
      default: break;
    }
  } else {
    annotated = narrow ? cudf::type_id::INT32 : cudf::type_id::INT64;
  }
  // An INT64 chunk decodes to INT64 and nothing else; every other of these is an INT32 chunk.
  return annotated.has_value() && (*annotated == cudf::type_id::INT64) != narrow ? annotated
                                                                                 : std::nullopt;
}

template <typename T>
[[nodiscard]] std::optional<std::int64_t> plain_as(std::vector<std::uint8_t> const& bytes)
{
  if (bytes.size() != sizeof(T)) { return std::nullopt; }
  T value{};
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

/// One PLAIN-encoded footer bound of an INT32 or INT64 chunk as an integer.
[[nodiscard]] std::optional<std::int64_t> plain_integer(
  std::optional<std::vector<std::uint8_t>> const& bytes, pq::Type physical)
{
  if (!bytes.has_value()) { return std::nullopt; }
  if (physical == pq::Type::INT32) { return plain_as<std::int32_t>(*bytes); }
  if (physical == pq::Type::INT64) { return plain_as<std::int64_t>(*bytes); }
  return std::nullopt;
}

/// The bounds of a signed INT32 or INT64 chunk, or nullopt when the footer has no pair to trust.
///
/// `min_value`/`max_value` are in the order the footer names for the column and mean nothing
/// without one, so they count only under @p type_ordered. The deprecated `min`/`max` were always
/// compared as signed values, which is the order of these types, so they serve otherwise.
[[nodiscard]] std::optional<footer_bounds> bounds_of(pq::Statistics const& statistics,
                                                     pq::Type physical,
                                                     bool type_ordered)
{
  auto const pair = [physical](auto const& low_bytes,
                               auto const& high_bytes) -> std::optional<footer_bounds> {
    auto const low  = plain_integer(low_bytes, physical);
    auto const high = plain_integer(high_bytes, physical);
    if (!low.has_value() || !high.has_value() || *low > *high) { return std::nullopt; }
    return footer_bounds{.low = *low, .high = *high};
  };
  if (type_ordered) {
    if (auto const current = pair(statistics.min_value, statistics.max_value)) { return current; }
  }
  return pair(statistics.min, statistics.max);
}

/// Whether the footer says the statistics of leaf @p leaf follow the order of its type.
[[nodiscard]] bool type_ordered(pq::FileMetaData const& metadata, std::size_t leaf)
{
  return metadata.column_orders.has_value() && leaf < metadata.column_orders->size() &&
         (*metadata.column_orders)[leaf].type == pq::ColumnOrder::TYPE_ORDER;
}

/// A key range resolved against one footer.
struct resolved_range {
  pq::SchemaElement const* field = nullptr;
  std::size_t chunk              = 0;  ///< The field's place among a row group's chunks
  std::int64_t min               = 0;
  std::int64_t max               = 0;
};

/// What a footer says about one row group.
struct footer_verdict {
  bool compared = false;  ///< It has bounds for a range
  bool outside  = false;  ///< Those bounds put every value outside a range
};

[[nodiscard]] footer_verdict test_row_group(pq::FileMetaData const& metadata,
                                            pq::RowGroup const& row_group,
                                            std::span<resolved_range const> ranges)
{
  footer_verdict verdict;
  for (auto const& range : ranges) {
    if (range.chunk >= row_group.columns.size()) { continue; }
    auto const& chunk = row_group.columns[range.chunk].meta_data;
    // The chunk at the field's place has to be the field's: a one-part path of its name and type.
    if (chunk.type != range.field->type || chunk.path_in_schema.size() != 1 ||
        chunk.path_in_schema.front() != range.field->name) {
      continue;
    }
    auto const bounds =
      bounds_of(chunk.statistics, chunk.type, type_ordered(metadata, range.chunk));
    if (!bounds.has_value()) { continue; }
    verdict.compared = true;
    if (bounds->high < range.min || bounds->low > range.max) {
      verdict.outside = true;
      break;
    }
  }
  return verdict;
}

}  // namespace

std::optional<footer_bounds> chunk_bounds(pq::FileMetaData const& metadata,
                                          pq::RowGroup const& row_group,
                                          std::size_t chunk)
{
  if (chunk >= row_group.columns.size()) { return std::nullopt; }
  auto const& meta = row_group.columns[chunk].meta_data;
  return bounds_of(meta.statistics, meta.type, type_ordered(metadata, chunk));
}

std::optional<std::size_t> key_column_chunk(pq::FileMetaData const& metadata,
                                            std::string const& name,
                                            std::size_t position,
                                            std::size_t column_count,
                                            cudf::type_id type)
{
  auto const top_level = top_level_fields(metadata);
  auto const* by_position =
    field_read_as(metadata, top_level, position, std::nullopt, column_count);
  auto const* by_name = field_read_as(metadata, top_level, 0, std::vector<std::string>{name}, 1);
  if (by_position == nullptr || by_position != by_name ||
      signed_integer_leaf_type(*by_position) != type) {
    return std::nullopt;
  }
  // A top-level leaf has one chunk per row group; more than one under its name is a name two
  // fields share.
  auto const chunks = detail::leaf_indices_for_column(metadata, by_position->name);
  if (chunks.size() != 1) { return std::nullopt; }
  return chunks.front();
}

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
    if (!type.has_value() || sirius::op::key_range_family(*type) != range->family) { continue; }
    columns.push_back({.batch_index = entry.idx, .type = type->id(), .range = *range});
  }
  return columns;
}

key_range_selection row_groups_within_key_ranges(
  pq::FileMetaData const& metadata,
  std::span<cudf::size_type const> row_groups,
  std::span<key_range_column const> columns,
  std::optional<std::vector<std::string>> const& read_names,
  std::size_t column_count)
{
  auto const top_level = top_level_fields(metadata);
  std::vector<resolved_range> ranges;
  ranges.reserve(columns.size());
  for (auto const& column : columns) {
    if (sirius::op::key_range_family(cudf::data_type{column.type}) != column.range.family ||
        column.range.min > column.range.max) {
      continue;
    }
    auto const* field =
      field_read_as(metadata, top_level, column.batch_index, read_names, column_count);
    // The file must store the column as the type the scan reads it as: a bound of another type
    // (a wider integer the scan narrows, a column another file retyped) proves nothing here.
    if (field == nullptr || signed_integer_leaf_type(*field) != column.type) { continue; }
    // A top-level leaf has one chunk per row group, at the same place in each. More than one
    // under its name means a name two fields share, which proves nothing either.
    auto const chunks = detail::leaf_indices_for_column(metadata, field->name);
    if (chunks.size() != 1) { continue; }
    ranges.push_back(
      {.field = field, .chunk = chunks.front(), .min = column.range.min, .max = column.range.max});
  }

  key_range_selection selection;
  selection.row_groups.reserve(row_groups.size());
  for (auto const row_group : row_groups) {
    footer_verdict verdict;
    if (row_group >= 0 && static_cast<std::size_t>(row_group) < metadata.row_groups.size()) {
      verdict =
        test_row_group(metadata, metadata.row_groups[static_cast<std::size_t>(row_group)], ranges);
    }
    if (verdict.compared) { ++selection.compared; }
    if (!verdict.outside) { selection.row_groups.push_back(row_group); }
  }
  return selection;
}

}  // namespace sirius::op::scan
