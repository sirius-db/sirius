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

#include "op/scan/table_scan/scan_contract.hpp"

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <span>
#include <stdexcept>

namespace sirius::op::scan {
struct malformed_parquet_footer : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct parquet_encryption_evidence {
  bool footer_encrypted  = false;
  bool columns_encrypted = false;
  bool complete          = false;
};
// Compact-Thrift evidence is independent of cuDF's schema, which drops crypto fields.
parquet_encryption_evidence inspect_parquet_encryption(std::span<uint8_t const> footer);
std::unique_ptr<cudf::io::datasource::buffer> fetch_plaintext_parquet_footer(
  cudf::io::datasource& source, scan_contract_id contract, std::string const& identity);

struct physical_profile_result {
  bool approved         = false;
  verdict_reason reason = verdict_reason::none;
  std::string text;
  validation_set validation;
  profile_id profile       = 0;
  uint64_t type_mismatches = 0;
};
std::optional<type_conversion> qualified_type_conversion(parquet_physical_type,
                                                         parquet_logical_type,
                                                         duckdb::LogicalType const&);
physical_profile_result check_parquet_split_profile(
  cudf::io::parquet::FileMetaData const&,
  parquet_encryption_evidence const&,
  bound_table_scan const&,
  effective_reader_projection const&,
  std::span<std::size_t const> retained_row_groups,
  leaf_set const& semantic_columns,
  std::span<uint8_t const> original_logical_annotations = {});

// Checks a declared schema against the footer's: each declared column must be one top-level
// field of that name with that decoded type, stored with the physical type and the annotation
// the Parquet format defines for that type. A declared name that is also the dotted path of a
// nested field is refused, whichever of the two fields comes first. Reads the schema tree, so
// it holds for a file without row groups and for columns the scan does not read.
// If declared nullability is supplied, a required field needs REQUIRED in the raw footer.
physical_profile_result check_declared_parquet_schema(
  cudf::io::parquet::FileMetaData const&,
  std::span<std::string const> declared_names,
  std::span<duckdb::LogicalType const> declared_types,
  std::span<uint8_t const> original_logical_annotations = {},
  std::span<uint8_t const> declared_nullable            = {},
  std::span<uint8_t const> original_required_fields     = {});

// Refuses a file in which one of @p names, the names a scan reads the file's columns by, can
// select a field other than the one bound to it:
// - the file has root fields whose names are equal without regard to case. DuckDB's Parquet
//   reader renames the later ones, so a name it bound need not be the name of its field and
//   may be the name of another;
// - a name is also the dotted path of a nested field, which is how the cuDF reader names
//   nested fields, whichever of the two fields comes first.
// It does not check that a name exists, has a type, or is at a position. Approves when there
// is no name. Reads the schema tree only.
physical_profile_result check_parquet_read_names(cudf::io::parquet::FileMetaData const&,
                                                 std::span<std::string const> names);

// Refuses a file unless its one root field called @p name is marked as always NULL (logical type
// UNKNOWN). DuckDB binds such a column as SQLNULL from one file, and another file can hold values.
physical_profile_result check_always_null_column(cudf::io::parquet::FileMetaData const&,
                                                 std::string const& name);

struct iceberg_table_schema {
  struct field {
    std::string name;
    int32_t id;
    std::string type;
  };
  std::vector<field> fields;  // Preorder, containers included with empty type.
};
physical_profile_result check_iceberg_file_schema(
  cudf::io::parquet::FileMetaData const&,
  iceberg_table_schema const&,
  std::string_view probe_path,
  std::span<uint8_t const> original_logical_annotations = {});
}  // namespace sirius::op::scan
