// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::op::scan::paimon_parquet {

// The physical projection and the admission route belong to the same split.
// Put the requested fields (including filters) in output order first. For
// name binding, append every remaining field so even a narrow read checks
// the entire unchanged schema. Only the requested prefix is decoded.
struct field {
  int32_t id;
  std::string name;
  // Zero precision denotes BIGINT. Decimals have precision 10 to 18.
  int32_t precision;
  int32_t scale;
  bool nullable;
  bool signed_byte{false};  // Reserved for the keyed _VALUE_KIND field.
  bool operator==(field const&) const = default;
};
struct file {
  std::string path;
  int64_t file_size, row_count, schema_id;
};
struct partition_value {
  int32_t field_id;
  std::optional<int64_t> value;
  bool operator==(partition_value const&) const = default;
};
struct append_split {
  enum class eligibility { unknown, independent_append, merge, raw_dv };
  int64_t snapshot_id, schema_id;
  std::size_t split_index;
  std::vector<field> fields;
  std::vector<file> files;
  enum class mapping { field_ids, same_schema_names };
  eligibility admission{eligibility::unknown};
  // Name binding requires the planner to prove the same schema, with no rename.
  mapping binding{mapping::field_ids};
  std::optional<std::size_t> projection_count{};
  // In schema partition-key order. The matching suffix of fields describes
  // optional physical columns, never part of the decode projection.
  std::vector<partition_value> partition{};

  std::span<field const> projection() const
  {
    auto n = projection_count.value_or(fields.size());
    if (!n || n > fields.size() || partition.size() > fields.size() - n)
      throw std::invalid_argument("Invalid Paimon projection");
    return std::span<field const>{fields}.first(n);
  }
};

}  // namespace sirius::op::scan::paimon_parquet
