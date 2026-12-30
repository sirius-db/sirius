// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <absl/container/inlined_vector.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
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
struct partition_value {
  int32_t field_id;
  std::optional<int64_t> value;
  bool operator==(partition_value const&) const = default;
};
// Resolved once from each file's SDK ordinals. Never infer a missing
// source from a failed name lookup. Constants travel with their file even
// when several split descriptors share one packed read.
struct null_value {
  bool operator==(null_value const&) const = default;
};
struct mapped_field {
  field target;
  std::variant<field, partition_value, null_value> from;
  bool operator==(mapped_field const&) const = default;
};
using file_mapping  = std::vector<mapped_field>;
using plan_mappings = std::vector<std::vector<file_mapping>>;
struct filter_literal {
  enum class kind : uint8_t { bigint, decimal12, decimal15 };
  kind type{kind::bigint};
  int64_t unscaled{0};
  bool operator==(filter_literal const&) const = default;
};
struct filter_node {
  // Same recursion limit before SDK construction and after SDK rewriting.
  static constexpr std::size_t max_depth = 32;
  enum class op : uint8_t {
    and_op,
    or_op,
    equal,
    not_equal,
    less_than,
    less_or_equal,
    greater_than,
    greater_or_equal,
    in_list,
    not_in_list,
    is_null,
    is_not_null
  };
  op operation{op::and_op};
  int32_t field_id{-1};
  // Keep a comparison inline even when deletion vectors need all pool headroom.
  absl::InlinedVector<filter_literal, 1> literals{};
  std::vector<filter_node> children{};
  bool operator==(filter_node const&) const = default;
};
struct file {
  std::string path;
  int64_t file_size, row_count, schema_id;
  file_mapping mapping{};
  std::optional<filter_node> pushdown_filter{};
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
  // In schema partition-key order. Legacy and keyed inputs describe these
  // in a suffix. Mapped append can project them at any logical ordinal.
  std::vector<partition_value> partition{};

  bool mapped_append() const
  {
    return !files.empty() && !files.front().mapping.empty() &&
           admission == eligibility::independent_append;
  }

  std::span<field const> projection() const
  {
    auto n = projection_count.value_or(fields.size());
    if (!n || n > fields.size() || (!mapped_append() && partition.size() > fields.size() - n))
      throw std::invalid_argument("Invalid Paimon projection");
    return std::span<field const>{fields}.first(n);
  }
};

}  // namespace sirius::op::scan::paimon_parquet
