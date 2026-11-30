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

#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>

namespace sirius::op::scan {

namespace {

namespace pq = cudf::io::parquet;

// Footer statistics hold PLAIN-encoded values, which are little-endian.
static_assert(std::endian::native == std::endian::little);

/// A top-level column of a footer: its schema element and its place among a row group's chunks.
struct footer_leaf {
  pq::SchemaElement const* element = nullptr;
  std::size_t chunk                = 0;
};

/// The one top-level leaf named @p name, or nullopt when there is none, it is a group, or the name
/// is not unique. Column chunks follow the schema's leaves in order, so the chunk ordinal is the
/// number of leaves before the element.
std::optional<footer_leaf> top_level_leaf(pq::FileMetaData const& metadata, std::string const& name)
{
  auto const& schema = metadata.schema;
  if (schema.empty()) { return std::nullopt; }
  std::optional<footer_leaf> found;
  std::size_t leaves = 0;
  std::size_t index  = 1;  // Element 0 is the root; its subtrees follow depth first.
  for (std::int32_t child = 0; child < schema.front().num_children && index < schema.size();
       ++child) {
    auto const& element        = schema[index];
    std::size_t subtree_leaves = element.num_children == 0 ? 1 : 0;
    std::int64_t unvisited     = element.num_children;
    std::size_t next           = index + 1;
    while (unvisited > 0 && next < schema.size()) {
      unvisited += schema[next].num_children - 1;
      if (schema[next].num_children == 0) { ++subtree_leaves; }
      ++next;
    }
    if (element.name == name) {
      if (found.has_value() || element.num_children != 0) { return std::nullopt; }
      found = footer_leaf{&element, leaves};
    }
    leaves += subtree_leaves;
    index = next;
  }
  return found;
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

/// One footer bound as an integer. `min_value`/`max_value` supersede the deprecated `min`/`max`,
/// which order signed integers the same way.
std::optional<std::int64_t> footer_bound(std::optional<std::vector<std::uint8_t>> const& current,
                                         std::optional<std::vector<std::uint8_t>> const& deprecated,
                                         pq::Type physical)
{
  auto const* bytes = current.has_value()      ? &*current
                      : deprecated.has_value() ? &*deprecated
                                               : nullptr;
  if (bytes == nullptr) { return std::nullopt; }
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

/// A key range resolved against one footer.
struct resolved_range {
  std::string const* name = nullptr;
  std::size_t chunk       = 0;
  pq::Type physical       = pq::Type::UNDEFINED;
  std::int64_t min        = 0;
  std::int64_t max        = 0;
};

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
    columns.push_back({column.name, type->id(), *range});
  }
  return columns;
}

std::vector<cudf::size_type> row_groups_within_key_ranges(
  pq::FileMetaData const& metadata,
  std::span<cudf::size_type const> row_groups,
  std::span<key_range_column const> columns)
{
  std::vector<resolved_range> ranges;
  ranges.reserve(columns.size());
  for (auto const& column : columns) {
    if (!family_reads(column.range.family, column.type) || column.range.min > column.range.max) {
      continue;
    }
    auto const leaf = top_level_leaf(metadata, column.name);
    // The file must store the column as the type the scan reads it as: a bound of another type
    // (a wider integer the scan narrows, a column another file retyped) proves nothing here.
    if (!leaf.has_value() || signed_integer_leaf_type(*leaf->element) != column.type) { continue; }
    ranges.push_back(
      {&column.name, leaf->chunk, leaf->element->type, column.range.min, column.range.max});
  }

  std::vector<cudf::size_type> kept(row_groups.begin(), row_groups.end());
  if (ranges.empty()) { return kept; }
  std::erase_if(kept, [&](cudf::size_type row_group) {
    if (row_group < 0 || static_cast<std::size_t>(row_group) >= metadata.row_groups.size()) {
      return false;
    }
    auto const& chunks = metadata.row_groups[static_cast<std::size_t>(row_group)].columns;
    for (auto const& range : ranges) {
      if (range.chunk >= chunks.size()) { continue; }
      auto const& chunk = chunks[range.chunk].meta_data;
      if (chunk.type != range.physical || chunk.path_in_schema.size() != 1 ||
          chunk.path_in_schema.front() != *range.name) {
        continue;
      }
      auto const& statistics = chunk.statistics;
      auto const low         = footer_bound(statistics.min_value, statistics.min, range.physical);
      auto const high        = footer_bound(statistics.max_value, statistics.max, range.physical);
      if (!low.has_value() || !high.has_value() || *low > *high) { continue; }
      if (*high < range.min || *low > range.max) { return true; }
    }
    return false;
  });
  return kept;
}

}  // namespace sirius::op::scan
