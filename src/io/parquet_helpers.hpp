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

#pragma once

#include <cudf/io/parquet_schema.hpp>

#include <duckdb/common/types.hpp>
#include <duckdb/common/vector.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>

namespace sirius::io::parquet_helpers {

/// Column types + names inferred from a parquet file footer, in file-schema
/// order. Produced at bind time by @c extract_schema and copied into the
/// DuckDB table-function bind out-parameters.
struct schema_info {
  duckdb::vector<duckdb::LogicalType> types;
  duckdb::vector<std::string> names;
};

/// Walk the top-level columns of a parquet @c FileMetaData and map each to a
/// DuckDB @c LogicalType.
///
/// Leaf columns map by physical/logical type:
///  - BOOLEAN
///  - INT32 / INT64 (and their signed/unsigned width variants)
///  - INT96
///  - FLOAT / DOUBLE
///  - BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY (UTF8 → VARCHAR, otherwise BLOB)
///  - DECIMAL, DATE, TIME, TIMESTAMP
///
/// Nested columns recurse over the preorder schema subtree:
///  - plain group → @c LogicalType::STRUCT(children)
///  - group annotated LIST (the standard 3-level @c LIST → repeated group →
///    element encoding) → @c LogicalType::LIST(element)
///  - group annotated MAP (@c MAP → repeated key_value → {key, value}) →
///    @c LogicalType::MAP(key, value)
///
/// The mapping matches DuckDB's own @c read_parquet bind shape for the same
/// file.
///
/// @throws std::runtime_error on a malformed / truncated nested subtree or an
///         unsupported physical type.
duckdb::LogicalType leaf_schema_type(cudf::io::parquet::SchemaElement const& element,
                                     bool original_logical_annotation = true);

/// With decoded=true, preserve cuDF temporal units and mark unexportable durations SQLNULL.
schema_info extract_schema(cudf::io::parquet::FileMetaData const& meta,
                           bool decoded                                          = false,
                           std::span<uint8_t const> original_logical_annotations = {});

// Exact root-child schema indices, including normalized cuDF child links.
std::vector<std::size_t> top_level_schema_indices(cudf::io::parquet::FileMetaData const&);
// A scalar projection view: nested/repeated top-level columns are SQLNULL markers,
// never recursively interpreted as selected scalar columns. Footer is unchanged.
schema_info extract_top_level_scalar_schema(
  cudf::io::parquet::FileMetaData const&,
  std::span<uint8_t const> original_logical_annotations = {});
// Root children in schema order, as extract_schema enumerates them. No type is mapped.
std::vector<std::size_t> root_children(cudf::io::parquet::FileMetaData const&);
// Of @p names, those that are also the dotted path of a field below a root child, such as
// `a.b` for the child `b` of a root `a`. The cuDF reader names nested fields that way when it
// selects columns by name, so it cannot tell such a field from a root child of that name.
// Walks the nested fields once, however many names there are, and not at all for no name.
std::unordered_set<std::string_view> nested_field_paths_among(
  cudf::io::parquet::FileMetaData const&, std::unordered_set<std::string_view> const& names);
// The first of @p names that the walk of the nested fields finds to be such a path, as the
// view held in @p names; nullopt when none is. The walk ends at that field: nothing is collected
// and no field is visited after it, so a caller that needs one collision needs no allocation
// once it is found.
std::optional<std::string_view> first_nested_field_path_among(
  cudf::io::parquet::FileMetaData const&, std::unordered_set<std::string_view> const& names);
// Whether @p name is such a path.
bool names_nested_field(cudf::io::parquet::FileMetaData const&, std::string_view name);
// The decoded type of one root child, as extract_schema(meta, true, ...) maps it; throws as
// extract_schema does for a subtree it cannot map.
duckdb::LogicalType root_child_decoded_type(
  cudf::io::parquet::FileMetaData const&,
  std::size_t schema_index,
  std::span<uint8_t const> original_logical_annotations = {});

}  // namespace sirius::io::parquet_helpers
