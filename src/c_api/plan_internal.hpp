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
  owner<sirius_expression> left;
  owner<sirius_expression> right;
  sirius_logical operation;
};
struct arithmetic {
  owner<sirius_expression> left;
  owner<sirius_expression> right;
  sirius_arithmetic operation;
};
struct choice {
  owner<sirius_expression> condition;
  owner<sirius_expression> then;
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
struct runtime_filter {
  uint32_t id;
  size_t column;            // of a scan's schema, or a position in a join's key lists
  sirius_filter_wait wait;  // of a scan; a join states SIRIUS_FILTER_WAIT_NEVER
};
struct parquet_split_scan {
  std::string table;
  std::vector<split> splits;
  std::vector<runtime_filter> filters;
};
struct filter {
  owner<sirius_plan_node> input;
  owner<sirius_expression> predicate;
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
  owner<sirius_plan_node> probe;
  owner<sirius_plan_node> build;
  std::vector<size_t> probe_keys;
  std::vector<size_t> build_keys;
  sirius_join_type type;
  std::vector<runtime_filter> filters;
};
struct nested_loop_join {
  owner<sirius_plan_node> probe;
  owner<sirius_plan_node> build;
};
struct measure {
  sirius_aggregate_function function;
  size_t column;
};
struct aggregate {
  owner<sirius_plan_node> input;
  sirius_aggregate_phase phase;
  std::vector<size_t> keys;
  std::vector<measure> measures;
};
struct exchange_sink {
  owner<sirius_plan_node> input;
  uint32_t exchange_id;
  sirius_exchange_mode mode;
  std::vector<size_t> keys;
  owner<sirius_worker_set> targets;
};
struct exchange_source {
  uint32_t exchange_id;
  owner<sirius_worker_set> senders;
  // As the exchange's sink states them.
  sirius_exchange_mode mode;
  std::vector<size_t> keys;
  owner<sirius_worker_set> targets;
};
struct output {
  owner<sirius_plan_node> input;
  std::string name;
};
struct instance {
  owner<sirius_worker_set> workers;
  size_t worker;
};
inline constexpr size_t max_depth = 256;
}  // namespace sirius::c_api::plan

struct sirius_worker_set {
  std::atomic<size_t> references{1};
  const std::string name;
  const size_t size;
  sirius_worker_set(std::string name, size_t size) : name(std::move(name)), size(size) {}
};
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
                                  sirius::c_api::plan::arithmetic,
                                  sirius::c_api::plan::choice,
                                  sirius::c_api::plan::like,
                                  sirius::c_api::plan::is_not_null,
                                  sirius::c_api::plan::year,
                                  int32_t,
                                  sirius::c_api::plan::null_literal,
                                  sirius::c_api::plan::is_null,
                                  sirius::c_api::plan::negation,
                                  sirius::c_api::plan::cast,
                                  sirius::c_api::plan::substring>;
  std::atomic<size_t> references{1};
  const sirius_data_type type;
  const bool nullable;
  const sirius::c_api::plan::owner<sirius_plan_node> scope;
  const value_type value;
  const size_t depth;
  sirius_expression(sirius_data_type type,
                    bool nullable,
                    sirius::c_api::plan::owner<sirius_plan_node> scope,
                    value_type value,
                    size_t depth)
    : type(type), nullable(nullable), scope(std::move(scope)), value(std::move(value)), depth(depth)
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
                                  sirius::c_api::plan::nested_loop_join>;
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
  const std::optional<sirius::c_api::plan::instance> instance;
  const std::string description;
  sirius_plan(sirius::c_api::plan::owner<sirius_plan_node> root,
              std::optional<sirius::c_api::plan::instance> instance,
              std::string description)
    : root(std::move(root)), instance(std::move(instance)), description(std::move(description))
  {
  }
};
