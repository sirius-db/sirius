// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_api/handle_internal.hpp"

#include <sirius-c/plan/plan.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::c_api::plan {
template <class T>
struct release {
  void operator()(T* value) const noexcept { c_api::release(value); }
};
template <class T>
using owner = std::unique_ptr<T, release<T>>;
template <class T>
owner<T> acquire(const T* value) noexcept
{
  auto* handle = const_cast<T*>(value);
  c_api::retain(handle);
  return owner<T>{handle};
}
struct field {
  std::string name;
  sirius_data_type type;
  bool nullable;
};
struct column {
  size_t index;
};
struct comparison {
  owner<sirius_expression> left;
  owner<sirius_expression> right;
  sirius_comparison operation;
};
struct date {
  int32_t days;
};
struct logical {
  std::vector<owner<sirius_expression>> operands;
  sirius_logical operation;
};
struct binary {
  owner<sirius_expression> left;
  owner<sirius_expression> right;
  sirius_binary_operator operation;
};
struct case_branch {
  owner<sirius_expression> condition;
  owner<sirius_expression> value;
};
struct choice {
  std::vector<case_branch> branches;
  owner<sirius_expression> otherwise;
};
struct like {
  owner<sirius_expression> input;
  std::string pattern;
};
struct is_not_null {
  owner<sirius_expression> input;
};
struct year {
  owner<sirius_expression> input;
};
struct null_literal {};
struct is_null {
  owner<sirius_expression> input;
};
struct negation {
  owner<sirius_expression> input;
};
struct cast {
  owner<sirius_expression> input;
};
struct substring {
  owner<sirius_expression> input;
  int32_t start;
  int32_t length;
};
struct local_file {
  std::string path;
};
struct s3_object {
  std::string uri;
  std::size_t bucket_end;
};
class parquet_scan {
 public:
  using source_type = std::variant<local_file, s3_object>;
  static parquet_scan parse_scan_source(char const* location, std::size_t location_size);
  source_type const& source() const noexcept { return source_; }

 private:
  explicit parquet_scan(source_type source) : source_(std::move(source)) {}
  source_type source_;
};
struct split {
  std::string path;
  uint64_t offset;
  uint64_t length;
};
struct parquet_split_scan {
  std::string table;
  std::vector<split> splits;
};
struct filter {
  owner<sirius_plan_node> input;
  owner<sirius_expression> predicate;
};
struct output {
  std::string name;
  owner<sirius_plan_node> input;
};
struct project {
  owner<sirius_plan_node> input;
  std::vector<owner<sirius_expression>> columns;
};
struct sort_key {
  size_t column;
  bool descending;
  bool nulls_first;
};
struct sort {
  owner<sirius_plan_node> input;
  std::vector<sort_key> keys;
};
struct top_n {
  owner<sirius_plan_node> input;
  std::vector<sort_key> keys;
  uint64_t limit;
};
struct hash_join {
  owner<sirius_plan_node> left;
  owner<sirius_plan_node> right;
  std::vector<size_t> left_keys;
  std::vector<size_t> right_keys;
  sirius_join_type type;
  sirius_join_build_side build_side;
};
struct nested_loop_join {
  owner<sirius_plan_node> left;
  owner<sirius_plan_node> right;
  sirius_join_build_side build_side;
};
struct measure {
  sirius_aggregate_function function;
  size_t column;
};
/// The state of one measure of a PARTIAL aggregate: its function and the type of its input,
/// which is 0 for a COUNT_STAR.
struct aggregate_state {
  sirius_aggregate_function function;
  sirius_data_type input;
  bool operator==(const aggregate_state&) const = default;
};
struct aggregate {
  owner<sirius_plan_node> input;
  sirius_aggregate_phase phase;
  std::vector<size_t> keys;
  std::vector<measure> measures;
};
/// The contract of one end of an edge, as a checked sirius_port states it.
struct port {
  uint32_t edge_id;
  sirius_partition_scheme scheme;
  sirius_hash_function hash;
  std::vector<size_t> keys;
  uint32_t partition_count;
  uint32_t sender_count;
  // Of a sink: the states of its input. Of a source: the states it declares.
  std::vector<aggregate_state> states;
};
struct exchange_sink {
  owner<sirius_plan_node> input;
  plan::port port;
};
struct exchange_source {
  plan::port port;
  uint32_t partition;
};
struct runtime_filter_sink {
  owner<sirius_plan_node> input;
  uint32_t filter_id;
  size_t column;
};
struct runtime_filter_source {
  owner<sirius_plan_node> input;
  uint32_t filter_id;
  size_t column;
  sirius_filter_wait wait;
};
inline constexpr size_t max_depth = 256;
// Each occurrence of a shared operand needs its own node in the execution AST.
inline constexpr size_t max_expanded_nodes = 100'000;
/// The name of @p type; nullptr for an unknown id.
const char* type_name(sirius_data_type type) noexcept;
/// The states of a node, in the order of their columns, and the number of key columns before
/// its state columns.
struct node_states {
  std::vector<aggregate_state> states;
  size_t key_columns;
};
/// The states of @p node and the number of key columns before its state columns; none for a
/// node that has no states.
std::optional<node_states> states_of(const sirius_plan_node& node);
/// The types of the columns that hold @p states, in order: one per state, and the sum and the
/// Int64 count of an average.
std::vector<sirius_data_type> state_column_types(const std::vector<aggregate_state>& states);
}  // namespace sirius::c_api::plan

struct sirius_schema {
  std::atomic<size_t> references{1};
  const std::vector<sirius::c_api::plan::field> fields;
  explicit sirius_schema(std::vector<sirius::c_api::plan::field> fields) : fields(std::move(fields))
  {
  }
};
struct sirius_expression {
  using value_type = std::variant<int64_t,
                                  bool,
                                  sirius::c_api::plan::column,
                                  sirius::c_api::plan::comparison,
                                  double,
                                  sirius::c_api::plan::date,
                                  std::string,
                                  sirius::c_api::plan::logical,
                                  sirius::c_api::plan::binary,
                                  sirius::c_api::plan::choice,
                                  sirius::c_api::plan::like,
                                  sirius::c_api::plan::is_not_null,
                                  sirius::c_api::plan::year,
                                  int32_t,
                                  sirius::c_api::plan::null_literal,
                                  sirius::c_api::plan::is_null,
                                  sirius::c_api::plan::negation,
                                  sirius::c_api::plan::cast,
                                  sirius::c_api::plan::substring,
                                  float>;
  std::atomic<size_t> references{1};
  const sirius_data_type type;
  const bool nullable;
  const sirius::c_api::plan::owner<sirius_plan_node> scope;
  const value_type value;
  const size_t depth;
  const size_t expanded_nodes;  // Saturates at SIZE_MAX.
  sirius_expression(sirius_data_type type,
                    bool nullable,
                    sirius::c_api::plan::owner<sirius_plan_node> scope,
                    value_type value,
                    size_t depth,
                    size_t expanded_nodes = 1)
    : type(type),
      nullable(nullable),
      scope(std::move(scope)),
      value(std::move(value)),
      depth(depth),
      expanded_nodes(expanded_nodes)
  {
  }
};
struct sirius_plan_node {
  using value_type = std::variant<sirius::c_api::plan::parquet_scan,
                                  sirius::c_api::plan::filter,
                                  sirius::c_api::plan::parquet_split_scan,
                                  sirius::c_api::plan::aggregate,
                                  sirius::c_api::plan::exchange_sink,
                                  sirius::c_api::plan::exchange_source,
                                  sirius::c_api::plan::output,
                                  sirius::c_api::plan::project,
                                  sirius::c_api::plan::sort,
                                  sirius::c_api::plan::hash_join,
                                  sirius::c_api::plan::top_n,
                                  sirius::c_api::plan::nested_loop_join,
                                  sirius::c_api::plan::runtime_filter_sink,
                                  sirius::c_api::plan::runtime_filter_source>;
  std::atomic<size_t> references{1};
  const sirius::c_api::plan::owner<sirius_schema> schema;
  const value_type value;
  const size_t depth;
  sirius_plan_node(sirius::c_api::plan::owner<sirius_schema> schema, value_type value, size_t depth)
    : schema(std::move(schema)), value(std::move(value)), depth(depth)
  {
  }
};
struct sirius_plan {
  std::atomic<size_t> references{1};
  const sirius::c_api::plan::owner<sirius_plan_node> root;
  const std::string description;
  sirius_plan(sirius::c_api::plan::owner<sirius_plan_node> root, std::string description)
    : root(std::move(root)), description(std::move(description))
  {
  }
};
