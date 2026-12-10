// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/error_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "io/s3/scope_policy.hpp"
#include "sirius/exception.hpp"

#include <absl/strings/ascii.h>
#include <absl/strings/escaping.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using namespace sirius::c_api::plan;
class plan_input_error : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};
void require(bool condition, const char* message)
{
  if (!condition) { throw plan_input_error(message); }
}
template <class F>
sirius_status checked(sirius_error** error, F&& operation) noexcept
{
  return sirius::c_api::invoke(error, [&] {
    try {
      operation();
      return sirius_status{SIRIUS_SUCCESS};
    } catch (const plan_input_error& e) {
      return sirius::c_api::fail(SIRIUS_INVALID_ARGUMENT, e.what(), error);
    } catch (const sirius::not_implemented_exception& e) {
      return sirius::c_api::fail(SIRIUS_UNSUPPORTED, e.what(), error);
    }
  });
}
template <class T, class F>
sirius_status create(T** out, sirius_error** error, F&& operation) noexcept
{
  if (out) { *out = nullptr; }
  return checked(error, [&] {
    require(out != nullptr, "Output pointer is NULL");
    *out = operation();
  });
}
std::string bytes(const char* data, size_t size)
{
  require(data && size, "Expected nonempty bytes");
  std::string result(data, size);
  require(result.find('\0') == std::string::npos, "Embedded NUL is not allowed");
  return result;
}
bool has_uri_scheme(std::string_view path)
{
  auto colon = path.find(':');
  if (colon == std::string_view::npos || colon == 0 || !absl::ascii_isalpha(path.front())) {
    return false;
  }
  return path.substr(0, colon).find_first_not_of(
           "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+.-") ==
         std::string_view::npos;
}
bool is_valid_utf8(std::string_view text)
{
  while (!text.empty()) {
    utf8proc_int32_t codepoint;
    auto length = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                   std::min<size_t>(text.size(), 4),
                                   &codepoint);
    if (length < 0) { return false; }
    text.remove_prefix(static_cast<size_t>(length));
  }
  return true;
}
std::string quote(std::string_view value) { return "\"" + absl::CHexEscape(value) + "\""; }
/// @p days since 1970-01-01 as `YYYY-MM-DD`, in the proleptic Gregorian calendar. A year
/// before 0000 has a sign before its digits.
std::string date_text(int32_t days)
{
  // Not std::chrono::year_month_day: its year has 16 bits, and a Date32 reaches the year 5881580.
  int64_t const z      = int64_t{days} + 719468;
  int64_t const era    = (z >= 0 ? z : z - 146096) / 146097;
  auto const doe       = static_cast<unsigned>(z - era * 146097);
  unsigned const yoe   = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  unsigned const doy   = doe - (365 * yoe + yoe / 4 - yoe / 100);
  unsigned const mp    = (5 * doy + 2) / 153;
  unsigned const day   = doy - (153 * mp + 2) / 5 + 1;
  unsigned const month = mp < 10 ? mp + 3 : mp - 9;
  auto const year      = static_cast<int64_t>(yoe) + era * 400 + (month <= 2 ? 1 : 0);
  char text[32];
  std::snprintf(text,
                sizeof text,
                "%s%04lld-%02u-%02u",
                year < 0 ? "-" : "",
                static_cast<long long>(year < 0 ? -year : year),
                month,
                day);
  return text;
}
/// @p value in the shortest form that reads back as the same floating-point type.
template <typename Float>
std::string float_text(Float value)
{
  // A comparison takes every NaN for one value; to_chars would print the sign bit of each.
  if (std::isnan(value)) { return "nan"; }
  char text[32];
  auto const end = std::to_chars(text, text + sizeof text, value).ptr;
  return std::string(text, end);
}
/// The name of @p type; nullptr for an unknown id.
const char* type_name(sirius_data_type type) noexcept
{
  switch (type) {
    case SIRIUS_TYPE_BOOLEAN: return "Boolean";
    case SIRIUS_TYPE_INT32: return "Int32";
    case SIRIUS_TYPE_INT64: return "Int64";
    case SIRIUS_TYPE_FLOAT32: return "Float32";
    case SIRIUS_TYPE_FLOAT64: return "Float64";
    case SIRIUS_TYPE_STRING: return "String";
    case SIRIUS_TYPE_DATE32: return "Date32";
  }
  return nullptr;
}
/// The symbol of @p operation; nullptr for an unknown operator.
const char* binary_symbol(sirius_binary_operator operation) noexcept
{
  switch (operation) {
    case SIRIUS_BINARY_ADD: return "+";
    case SIRIUS_BINARY_SUBTRACT: return "-";
    case SIRIUS_BINARY_MULTIPLY: return "*";
    case SIRIUS_BINARY_DIVIDE: return "/";
  }
  return nullptr;
}
/// The description of a plan. An expression is defined once, on a line of its own, and nodes
/// and other expressions refer to it by its label: expanding a shared DAG can grow
/// exponentially.
class describer {
 public:
  /// The definitions of the expressions under @p root, its nodes and its output schema.
  std::string text(const sirius_plan_node& root);

 private:
  /// The label of @p expression, which is defined the first time it is asked for.
  std::string label_of(const sirius_expression& expression);
  /// The line of @p node, without its inputs.
  std::string node_text(const sirius_plan_node& node);
  /// The lines of @p node and of what is under it: @p first before its own line, @p rest before
  /// the lines of its inputs.
  std::string tree_text(const sirius_plan_node& node,
                        const std::string& first,
                        const std::string& rest);
  std::unordered_map<const sirius_expression*, size_t> ids_;
  std::string definitions_;
};
std::string describer::label_of(const sirius_expression& expression)
{
  auto [position, inserted] = ids_.emplace(&expression, ids_.size());
  auto label                = "e" + std::to_string(position->second);
  if (!inserted) { return label; }
  std::string value;
  if (auto literal = std::get_if<int64_t>(&expression.value)) {
    value = std::to_string(*literal);
  } else if (auto literal = std::get_if<int32_t>(&expression.value)) {
    value = "int32 " + std::to_string(*literal);
  } else if (auto literal = std::get_if<bool>(&expression.value)) {
    value = *literal ? "true" : "false";
  } else if (auto reference = std::get_if<column>(&expression.value)) {
    value = "$" + std::to_string(reference->index);
  } else if (auto literal = std::get_if<double>(&expression.value)) {
    value = "float64 " + float_text(*literal);
  } else if (auto literal = std::get_if<float>(&expression.value)) {
    value = "float32 " + float_text(*literal);
  } else if (auto literal = std::get_if<date>(&expression.value)) {
    value = "date32 '" + date_text(literal->days) + "'";
  } else if (auto literal = std::get_if<std::string>(&expression.value)) {
    value = quote(*literal);
  } else if (std::holds_alternative<null_literal>(expression.value)) {
    value = std::string("NULL ") + type_name(expression.type);
  } else if (auto joined = std::get_if<logical>(&expression.value)) {
    auto const* connective = joined->operation == SIRIUS_LOGICAL_AND ? " AND " : " OR ";
    for (const auto& operand : joined->operands) {
      if (!value.empty()) { value += connective; }
      value += label_of(*operand);
    }
  } else if (auto chosen = std::get_if<choice>(&expression.value)) {
    value = "CASE";
    for (const auto& branch : chosen->branches) {
      value += " WHEN " + label_of(*branch.condition);
      value += " THEN " + label_of(*branch.value);
    }
    value += " ELSE " + label_of(*chosen->otherwise) + " END";
  } else if (auto operation = std::get_if<binary>(&expression.value)) {
    auto left  = label_of(*operation->left);
    auto right = label_of(*operation->right);
    value      = left + " " + binary_symbol(operation->operation) + " " + right;
  } else if (auto matched = std::get_if<like>(&expression.value)) {
    value = label_of(*matched->input) + " LIKE " + quote(matched->pattern);
  } else if (auto tested = std::get_if<is_not_null>(&expression.value)) {
    value = label_of(*tested->input) + " IS NOT NULL";
  } else if (auto tested = std::get_if<is_null>(&expression.value)) {
    value = label_of(*tested->input) + " IS NULL";
  } else if (auto negated = std::get_if<negation>(&expression.value)) {
    value = "NOT " + label_of(*negated->input);
  } else if (auto extracted = std::get_if<year>(&expression.value)) {
    value = "year(" + label_of(*extracted->input) + ")";
  } else if (auto converted = std::get_if<cast>(&expression.value)) {
    value = "CAST(" + label_of(*converted->input) + " AS " + type_name(expression.type) + ")";
  } else if (auto sliced = std::get_if<substring>(&expression.value)) {
    value = "substring(" + label_of(*sliced->input) + ", " + std::to_string(sliced->start) + ", " +
            std::to_string(sliced->length) + ")";
  } else {
    const auto& comparison = std::get<sirius::c_api::plan::comparison>(expression.value);
    constexpr std::array symbols{"=", "!=", "<", "<=", ">", ">="};
    auto left  = label_of(*comparison.left);
    auto right = label_of(*comparison.right);
    value      = left + " " + symbols[comparison.operation] + " " + right;
  }
  definitions_ += label + " = " + value + "\n";
  return label;
}
const sirius_plan_node* input_of(const sirius_plan_node& node)
{
  if (auto value = std::get_if<filter>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<aggregate>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<exchange_sink>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<output>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<project>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<sort>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<top_n>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<output>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<runtime_filter_sink>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<runtime_filter_source>(&node.value)) { return value->input.get(); }
  if (auto value = std::get_if<hash_join>(&node.value)) { return value->left.get(); }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) { return value->left.get(); }
  return nullptr;
}
const sirius_plan_node* right_of(const sirius_plan_node& node)
{
  if (auto value = std::get_if<hash_join>(&node.value)) { return value->right.get(); }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) { return value->right.get(); }
  return nullptr;
}
bool is_terminal(const sirius_plan_node& node)
{
  return std::holds_alternative<exchange_sink>(node.value) ||
         std::holds_alternative<output>(node.value);
}
/// The build side a join @p node states; AUTO for a node that is not a join.
sirius_join_build_side build_side_of(const sirius_plan_node& node)
{
  if (auto value = std::get_if<hash_join>(&node.value)) { return value->build_side; }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) { return value->build_side; }
  return SIRIUS_JOIN_BUILD_AUTO;
}
const char* build_side_text(sirius_join_build_side side)
{
  constexpr std::array sides{" build=auto", " build=left", " build=right"};
  return sides[side];
}
/// The names of @p schema's fields, or of those at @p columns, as `a, b`.
std::string column_names(const sirius_schema& schema, const std::vector<size_t>* columns = nullptr)
{
  std::string result;
  auto count = columns ? columns->size() : schema.fields.size();
  for (size_t i = 0; i < count; ++i) {
    if (i) { result += ", "; }
    result += absl::CHexEscape(schema.fields[columns ? (*columns)[i] : i].name);
  }
  return result;
}
/// @p function as a plan description names it.
const char* function_name(sirius_aggregate_function function)
{
  constexpr std::array functions{"count", "sum", "avg", "min", "max", "count"};
  return functions[function - SIRIUS_AGGREGATE_COUNT_STAR];
}
/// The contract of @p port over the columns of @p schema, as
/// `edge=2 hash=murmur3 keys=[a, b] partitions=4 senders=2 states=[count(*), sum(Int64)]`.
std::string port_text(const sirius_schema& schema, const port& port)
{
  std::string states;
  for (const auto& state : port.states) {
    states += states.empty() ? " states=[" : ", ";
    states += std::string(function_name(state.function)) + "(" +
              (state.input ? type_name(state.input) : "*") + ")";
  }
  if (!states.empty()) { states += "]"; }
  constexpr std::array hashes{"murmur3"};
  std::string scheme = "broadcast";
  if (port.scheme == SIRIUS_PARTITION_SINGLE) { scheme = "single"; }
  if (port.scheme == SIRIUS_PARTITION_HASH) {
    scheme = std::string("hash=") + hashes[port.hash - SIRIUS_HASH_MURMUR3] + " keys=[" +
             column_names(schema, &port.keys) + "]";
  }
  return "edge=" + std::to_string(port.edge_id) + " " + scheme +
         " partitions=" + std::to_string(port.partition_count) +
         " senders=" + std::to_string(port.sender_count) + states;
}
/// The keys of a sort or a top-N over @p schema, as `a asc, b desc nulls first`.
std::string sort_keys_text(const sirius_schema& schema, const std::vector<sort_key>& keys)
{
  std::string result;
  for (const auto& key : keys) {
    if (!result.empty()) { result += ", "; }
    result += absl::CHexEscape(schema.fields[key.column].name) +
              (key.descending ? " desc" : " asc") + (key.nulls_first ? " nulls first" : "");
  }
  return result;
}
std::string describer::node_text(const sirius_plan_node& node)
{
  if (auto scan = std::get_if<parquet_scan>(&node.value)) {
    struct {
      std::string operator()(local_file const& file) const
      {
        return "ParquetScan(path=" + quote(file.path) + ")";
      }
      std::string operator()(s3_object const&) const
      {
        return "ParquetScan(uri=\"" + std::string(sirius::io::s3::redacted_s3_location) + "\")";
      }
    } show;
    return std::visit(show, scan->source());
  }
  if (auto value = std::get_if<filter>(&node.value)) {
    return "Filter(" + label_of(*value->predicate) + ")";
  }
  if (auto scan = std::get_if<parquet_split_scan>(&node.value)) {
    return "Scan " + absl::CHexEscape(scan->table) + " [" + column_names(*node.schema) +
           "]  shards=explicit_splits";
  }
  if (auto sink = std::get_if<exchange_sink>(&node.value)) {
    return "ExchangeSink " + port_text(*node.schema, sink->port);
  }
  if (auto source = std::get_if<exchange_source>(&node.value)) {
    return "ExchangeSource " + port_text(*node.schema, source->port) +
           " partition=" + std::to_string(source->partition);
  }
  if (auto value = std::get_if<output>(&node.value)) {
    return "Output(name=" + quote(value->name) + ")";
  }
  if (auto value = std::get_if<project>(&node.value)) {
    std::string columns;
    for (size_t i = 0; i < value->columns.size(); ++i) {
      if (i) { columns += ", "; }
      columns +=
        absl::CHexEscape(node.schema->fields[i].name) + " := " + label_of(*value->columns[i]);
    }
    return "Project [" + columns + "]";
  }
  if (auto value = std::get_if<sort>(&node.value)) {
    return "Sort [" + sort_keys_text(*node.schema, value->keys) + "]";
  }
  if (auto value = std::get_if<top_n>(&node.value)) {
    return "TopN " + std::to_string(value->limit) + " [" +
           sort_keys_text(*node.schema, value->keys) + "]";
  }
  if (auto value = std::get_if<hash_join>(&node.value)) {
    constexpr std::array types{
      "inner", "left_semi", "left", "right_semi", "right_anti", "null_aware_left_anti", "right"};
    return std::string("HashJoin ") + types[value->type - SIRIUS_JOIN_INNER] + " [" +
           column_names(*value->left->schema, &value->left_keys) + "] = [" +
           column_names(*value->right->schema, &value->right_keys) + "]" +
           build_side_text(value->build_side);
  }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) {
    return std::string("NestedLoopJoin inner") + build_side_text(value->build_side);
  }
  if (auto value = std::get_if<runtime_filter_sink>(&node.value)) {
    return "RuntimeFilterSink filter=" + std::to_string(value->filter_id) +
           " column=" + absl::CHexEscape(node.schema->fields[value->column].name);
  }
  if (auto value = std::get_if<runtime_filter_source>(&node.value)) {
    return "RuntimeFilterSource filter=" + std::to_string(value->filter_id) +
           " column=" + absl::CHexEscape(node.schema->fields[value->column].name) +
           (value->wait == SIRIUS_FILTER_WAIT_BUILD ? " wait=build" : " wait=never");
  }
  const auto& value = std::get<aggregate>(node.value);
  const auto& input = *value.input->schema;
  std::string measures;
  // The first output column of each measure: a partial average has a second, its count.
  size_t column = value.keys.size();
  for (const auto& measure : value.measures) {
    if (!measures.empty()) { measures += ", "; }
    measures += absl::CHexEscape(node.schema->fields[column].name) + " := ";
    measures += measure.function == SIRIUS_AGGREGATE_COUNT_STAR
                  ? "count(*)"
                  : std::string(function_name(measure.function)) + "(" +
                      absl::CHexEscape(input.fields[measure.column].name) + ")";
    bool two = value.phase == SIRIUS_AGGREGATE_PARTIAL && measure.function == SIRIUS_AGGREGATE_AVG;
    column += two ? 2 : 1;
  }
  constexpr std::array phases{"single", "partial", "final"};
  return std::string("Aggregate ") + phases[value.phase - SIRIUS_AGGREGATE_SINGLE] + " keys=[" +
         column_names(input, &value.keys) + "] measures=[" + measures + "]";
}
std::string describer::tree_text(const sirius_plan_node& node,
                                 const std::string& first,
                                 const std::string& rest)
{
  auto result = first + node_text(node) + '\n';
  if (auto* right = right_of(node)) {
    result += tree_text(*input_of(node), rest + "├─ ", rest + "│  ");
    result += tree_text(*right, rest + "└─ ", rest + "   ");
  } else if (auto* input = input_of(node)) {
    result += tree_text(*input, rest + "└─ ", rest + "   ");
  }
  return result;
}
/// The type of @p function over an input column of type @p input; nullopt where the function
/// is not defined for that type. A count of rows reads no column.
std::optional<sirius_data_type> measure_type(sirius_aggregate_function function,
                                             sirius_data_type input) noexcept
{
  bool const number = input == SIRIUS_TYPE_INT32 || input == SIRIUS_TYPE_INT64 ||
                      input == SIRIUS_TYPE_FLOAT32 || input == SIRIUS_TYPE_FLOAT64;
  switch (function) {
    case SIRIUS_AGGREGATE_COUNT_STAR:
    case SIRIUS_AGGREGATE_COUNT: return SIRIUS_TYPE_INT64;
    case SIRIUS_AGGREGATE_MIN:
    case SIRIUS_AGGREGATE_MAX: return input;
    case SIRIUS_AGGREGATE_SUM:
      if (!number) { return std::nullopt; }
      return input == SIRIUS_TYPE_INT32 || input == SIRIUS_TYPE_INT64 ? SIRIUS_TYPE_INT64
                                                                      : SIRIUS_TYPE_FLOAT64;
    case SIRIUS_AGGREGATE_AVG:
      if (!number) { return std::nullopt; }
      return SIRIUS_TYPE_FLOAT64;
  }
  return std::nullopt;
}
/// The type of the first column of the state of @p function over an input of type @p input:
/// the type of the measure, and for an average the type of its sum.
sirius_data_type state_type(sirius_aggregate_function function, sirius_data_type input)
{
  return *measure_type(function == SIRIUS_AGGREGATE_AVG ? SIRIUS_AGGREGATE_SUM : function, input);
}
/// The types of the columns that hold @p states, in order: one per state, and the sum and the
/// Int64 count of an average.
std::vector<sirius_data_type> state_column_types(const std::vector<aggregate_state>& states)
{
  std::vector<sirius_data_type> types;
  for (const auto& state : states) {
    types.push_back(state_type(state.function, state.input));
    if (state.function == SIRIUS_AGGREGATE_AVG) { types.push_back(SIRIUS_TYPE_INT64); }
  }
  return types;
}
struct node_states {
  std::vector<aggregate_state> states;
  size_t key_columns;
};
/// The states of @p node and the number of key columns before its state columns; none for a
/// node that has no states.
std::optional<node_states> states_of(const sirius_plan_node& node)
{
  if (auto value = std::get_if<aggregate>(&node.value);
      value && value->phase == SIRIUS_AGGREGATE_PARTIAL) {
    node_states result{{}, value->keys.size()};
    const auto& columns = value->input->schema->fields;
    for (const auto& measure : value->measures) {
      bool counts_rows = measure.function == SIRIUS_AGGREGATE_COUNT_STAR;
      result.states.push_back(
        {measure.function, counts_rows ? sirius_data_type{0} : columns[measure.column].type});
    }
    return result;
  }
  if (auto value = std::get_if<exchange_source>(&node.value);
      value && !value->port.states.empty()) {
    auto state_columns = state_column_types(value->port.states).size();
    return node_states{value->port.states, node.schema->fields.size() - state_columns};
  }
  return std::nullopt;
}
/// The keys of a sort or a top-N over @p input.
std::vector<sort_key> sort_keys_of(const sirius_plan_node& input,
                                   const sirius_sort_key* keys,
                                   size_t key_count)
{
  require(keys && key_count, "Expected at least one sort key");
  std::vector<sort_key> result;
  std::set<size_t> columns;
  for (size_t i = 0; i < key_count; ++i) {
    require(keys[i].column < input.schema->fields.size(), "Sort key column is out of range");
    require(columns.insert(keys[i].column).second, "Duplicate sort key column");
    require(
      keys[i].direction == SIRIUS_SORT_ASCENDING || keys[i].direction == SIRIUS_SORT_DESCENDING,
      "Unknown sort direction");
    require(keys[i].nulls == SIRIUS_NULLS_LAST || keys[i].nulls == SIRIUS_NULLS_FIRST,
            "Unknown NULL order");
    result.push_back({keys[i].column,
                      keys[i].direction == SIRIUS_SORT_DESCENDING,
                      keys[i].nulls == SIRIUS_NULLS_FIRST});
  }
  return result;
}
/// The contract @p stated states for an edge of @p columns columns, checked by the rules of
/// sirius_port.
port port_of(const sirius_port& stated, size_t columns)
{
  port result{stated.edge_id,
              stated.scheme,
              stated.hash,
              {},
              stated.partition_count,
              stated.sender_count,
              {}};
  if (stated.scheme == SIRIUS_PARTITION_HASH) {
    require(stated.hash != 0, "A hash port states its hash function");
    require(stated.hash == SIRIUS_HASH_MURMUR3, "Unknown hash function");
    require(stated.keys && stated.key_count, "A hash port needs a key");
    for (size_t i = 0; i < stated.key_count; ++i) {
      auto key = stated.keys[i];
      require(key < columns, "Key column is out of range");
      require(std::find(result.keys.begin(), result.keys.end(), key) == result.keys.end(),
              "Duplicate key column");
      result.keys.push_back(key);
    }
  } else {
    require(stated.scheme == SIRIUS_PARTITION_SINGLE || stated.scheme == SIRIUS_PARTITION_BROADCAST,
            "Unknown partition scheme");
    require(stated.key_count == 0, "Only a hash port takes keys");
    require(stated.hash == 0, "Only a hash port takes a hash function");
  }
  require(stated.partition_count != 0, "A port has at least one partition");
  require(stated.scheme != SIRIUS_PARTITION_SINGLE || stated.partition_count == 1,
          "A single port has one partition");
  require(stated.sender_count != 0, "A port has at least one sender");
  require(stated.states || !stated.state_count, "Port states are NULL");
  for (size_t i = 0; i < stated.state_count; ++i) {
    auto [function, input] = stated.states[i];
    require(function >= SIRIUS_AGGREGATE_COUNT_STAR && function <= SIRIUS_AGGREGATE_COUNT,
            "Unknown aggregate function");
    bool reads = function == SIRIUS_AGGREGATE_COUNT_STAR
                   ? input == 0
                   : type_name(input) != nullptr && measure_type(function, input).has_value();
    require(reads, "State input type does not fit its function");
    result.states.push_back({function, input});
  }
  return result;
}
std::string describer::text(const sirius_plan_node& root)
{
  std::string result;
  // Scan/filter chains, optionally ending in output, keep their existing description form.
  // Plans containing the new relational nodes use the tree form, root first.
  bool tree = false;
  for (auto* node = &root; node; node = input_of(*node)) {
    tree = tree || !(std::holds_alternative<parquet_scan>(node->value) ||
                     std::holds_alternative<filter>(node->value) ||
                     std::holds_alternative<output>(node->value));
  }
  if (tree) {
    result = tree_text(root, "", "");
  } else {
    size_t depth = 0;
    for (auto* node = &root; node; node = input_of(*node), ++depth) {
      result.append(2 * depth, ' ');
      result += node_text(*node) + '\n';
    }
  }
  result += "Output: ";
  for (size_t i = 0; i < root.schema->fields.size(); ++i) {
    const auto& field = root.schema->fields[i];
    if (i) { result += ", "; }
    result += quote(field.name) + ": " + type_name(field.type) + (field.nullable ? "?" : "");
  }
  return definitions_ + result + '\n';
}
}  // namespace
namespace sirius::c_api::plan {
parquet_scan parquet_scan::parse_scan_source(char const* location, std::size_t location_size)
{
  auto name = bytes(location, location_size);
  if (!has_uri_scheme(name)) { return parquet_scan{local_file{std::move(name)}}; }
  using sirius::io::s3::bucket_defect;
  constexpr std::string_view prefix = "s3://";
  std::string_view const uri        = name;
  require(absl::StartsWithIgnoreCase(uri, prefix),
          "Expected a local file path or an s3://bucket/key URI");
  require(uri.find_first_of("?#", prefix.size()) == std::string_view::npos,
          "S3 URI must not contain '?' or '#'");
  auto const bucket_end = uri.find('/', prefix.size());
  auto const defect =
    sirius::io::s3::check_bucket(uri.substr(prefix.size(), bucket_end - prefix.size()));
  require(defect != bucket_defect::empty_or_dot, "S3 bucket must not be empty, '.' or '..'");
  require(defect != bucket_defect::byte,
          "S3 bucket must use only ASCII letters, digits, '.', '_' or '-'");
  require(bucket_end != std::string_view::npos && bucket_end + 1 < uri.size(),
          "S3 URI has no object key");
  return parquet_scan{s3_object{std::move(name), bucket_end}};
}
}  // namespace sirius::c_api::plan

sirius_status sirius_schema_create(const sirius_field* fields,
                                   size_t count,
                                   sirius_schema** out_schema,
                                   sirius_error** out_error) noexcept
{
  return create(out_schema, out_error, [&] {
    require(fields && count, "Expected a nonempty schema");
    std::vector<field> result;
    std::set<std::string> names;
    for (size_t i = 0; i < count; ++i) {
      auto name = bytes(fields[i].name, fields[i].name_size);
      require(is_valid_utf8(name), "Field name is not UTF-8");
      require(names.insert(name).second, "Duplicate field name");
      require(type_name(fields[i].type) != nullptr, "Unsupported field type");
      require(fields[i].nullable <= 1, "Nullability must be 0 or 1");
      result.push_back({std::move(name), fields[i].type, fields[i].nullable != 0});
    }
    return new sirius_schema(std::move(result));
  });
}
size_t sirius_schema_field_count(const sirius_schema* schema) noexcept
{
  return schema ? schema->fields.size() : 0;
}
sirius_status sirius_schema_field(const sirius_schema* schema,
                                  size_t index,
                                  sirius_field* out_field,
                                  sirius_error** out_error) noexcept
{
  if (out_field) { *out_field = {}; }
  return checked(out_error, [&] {
    require(schema && out_field, "Schema or output pointer is NULL");
    require(index < schema->fields.size(), "Field index is out of range");
    const auto& field = schema->fields[index];
    *out_field = {field.name.c_str(), field.name.size(), field.type, uint32_t{field.nullable}};
  });
}
sirius_status sirius_plan_scan_parquet(const char* location,
                                       size_t location_size,
                                       const sirius_schema* schema,
                                       sirius_plan_node** out_node,
                                       sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(schema != nullptr, "Schema is NULL");
    auto scan = parquet_scan::parse_scan_source(location, location_size);
    return new sirius_plan_node(acquire(schema), std::move(scan), 1);
  });
}
sirius_status sirius_plan_scan_parquet_splits(const char* table,
                                              size_t table_size,
                                              const sirius_scan_split* splits,
                                              size_t split_count,
                                              const sirius_schema* schema,
                                              sirius_plan_node** out_node,
                                              sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(schema != nullptr, "Schema is NULL");
    auto name = bytes(table, table_size);
    require(is_valid_utf8(name), "Table name is not UTF-8");
    require(splits && split_count, "Expected a nonempty list of splits");
    std::vector<split> result;
    std::map<std::string_view, std::vector<std::pair<uint64_t, uint64_t>>> ranges;
    result.reserve(split_count);
    for (size_t i = 0; i < split_count; ++i) {
      auto path = bytes(splits[i].path, splits[i].path_size);
      require(!has_uri_scheme(path), "Expected a local file path without a URI scheme");
      require(splits[i].length != 0, "Split length is zero");
      require(splits[i].offset <= UINT64_MAX - splits[i].length, "Split range overflows");
      result.push_back({std::move(path), splits[i].offset, splits[i].length});
    }
    for (const auto& item : result) {
      ranges[item.path].emplace_back(item.offset, item.offset + item.length);
    }
    for (auto& [path, spans] : ranges) {
      std::sort(spans.begin(), spans.end());
      for (size_t i = 1; i < spans.size(); ++i) {
        require(spans[i - 1].second <= spans[i].first, "Two splits of one file overlap");
      }
    }
    return new sirius_plan_node(
      acquire(schema), parquet_split_scan{std::move(name), std::move(result)}, 1);
  });
}
sirius_status sirius_expression_column(const sirius_plan_node* input,
                                       size_t index,
                                       sirius_expression** out_expression,
                                       sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Input node is NULL");
    require(index < input->schema->fields.size(), "Column index is out of range");
    const auto& field = input->schema->fields[index];
    return new sirius_expression(field.type, field.nullable, acquire(input), column{index}, 1);
  });
}
sirius_status sirius_expression_literal_int64(int64_t value,
                                              sirius_expression** out_expression,
                                              sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    return new sirius_expression(SIRIUS_TYPE_INT64, false, {}, value, 1);
  });
}
sirius_status sirius_expression_literal_int32(int32_t value,
                                              sirius_expression** out_expression,
                                              sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    return new sirius_expression(SIRIUS_TYPE_INT32, false, {}, value, 1);
  });
}
sirius_status sirius_expression_literal_boolean(uint32_t value,
                                                sirius_expression** out_expression,
                                                sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(value <= 1, "Boolean literal must be 0 or 1");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN, false, {}, value != 0, 1);
  });
}
sirius_status sirius_expression_literal_float64(double value,
                                                sirius_expression** out_expression,
                                                sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    return new sirius_expression(SIRIUS_TYPE_FLOAT64, false, {}, value, 1);
  });
}
sirius_status sirius_expression_literal_float32(float value,
                                                sirius_expression** out_expression,
                                                sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    return new sirius_expression(SIRIUS_TYPE_FLOAT32, false, {}, value, 1);
  });
}
sirius_status sirius_expression_literal_date32(int32_t days,
                                               sirius_expression** out_expression,
                                               sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    return new sirius_expression(SIRIUS_TYPE_DATE32, false, {}, date{days}, 1);
  });
}
sirius_status sirius_expression_literal_string(const char* text,
                                               size_t text_size,
                                               sirius_expression** out_expression,
                                               sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(text || !text_size, "String literal is NULL");
    std::string value(text ? text : "", text_size);
    require(value.find('\0') == std::string::npos, "Embedded NUL is not allowed");
    require(is_valid_utf8(value), "String literal is not UTF-8");
    return new sirius_expression(SIRIUS_TYPE_STRING, false, {}, std::move(value), 1);
  });
}
sirius_status sirius_expression_literal_null(sirius_data_type type,
                                             sirius_expression** out_expression,
                                             sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(type_name(type) != nullptr, "Unsupported literal type");
    return new sirius_expression(type, true, {}, null_literal{}, 1);
  });
}
namespace {
/// The scope and depth of an expression over @p operands.
std::pair<owner<sirius_plan_node>, size_t> combined(
  std::span<const sirius_expression* const> operands)
{
  const sirius_plan_node* scope = nullptr;
  size_t depth                  = 0;
  for (auto* operand : operands) {
    require(operand != nullptr, "Operand is NULL");
    if (operand->scope) {
      require(!scope || scope == operand->scope.get(), "Operands belong to different input scopes");
      scope = operand->scope.get();
    }
    depth = std::max(depth, operand->depth);
  }
  require(depth < max_depth, "Expression depth exceeds 256");
  return {acquire(scope), depth + 1};
}
/// Whether a cast of @p from to @p to is defined.
bool castable(sirius_data_type from, sirius_data_type to) noexcept
{
  auto numeric = [](sirius_data_type type) {
    return type == SIRIUS_TYPE_BOOLEAN || type == SIRIUS_TYPE_INT32 || type == SIRIUS_TYPE_INT64 ||
           type == SIRIUS_TYPE_FLOAT32 || type == SIRIUS_TYPE_FLOAT64;
  };
  return from != to && numeric(from) && numeric(to);
}
}  // namespace
sirius_status sirius_expression_logical(sirius_logical operation,
                                        const sirius_expression* const* operands,
                                        size_t operand_count,
                                        sirius_expression** out_expression,
                                        sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(operation <= SIRIUS_LOGICAL_OR, "Unknown logical operation");
    require(operand_count >= 2, "Logical operation takes at least 2 operands");
    require(operands != nullptr, "Logical operands are NULL");
    std::span const inputs(operands, operand_count);
    auto [scope, depth] = combined(inputs);
    std::vector<owner<sirius_expression>> owned;
    owned.reserve(operand_count);
    bool nullable = false;
    for (auto* input : inputs) {
      require(input->type == SIRIUS_TYPE_BOOLEAN, "Logical operand is not Boolean");
      nullable = nullable || input->nullable;
      owned.push_back(acquire(input));
    }
    return new sirius_expression(
      SIRIUS_TYPE_BOOLEAN, nullable, std::move(scope), logical{std::move(owned), operation}, depth);
  });
}
sirius_status sirius_expression_binary(const sirius_expression* left,
                                       sirius_binary_operator operation,
                                       const sirius_expression* right,
                                       sirius_expression** out_expression,
                                       sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    auto [scope, depth] = combined(std::array{left, right});
    require(binary_symbol(operation) != nullptr, "Unknown binary operator");
    require(left->type == right->type, "Arithmetic operand types differ");
    require(left->type == SIRIUS_TYPE_INT64 || left->type == SIRIUS_TYPE_FLOAT64,
            "Arithmetic operands are not Int64 or Float64");
    require(operation != SIRIUS_BINARY_DIVIDE || left->type == SIRIUS_TYPE_FLOAT64,
            "Division operands are not Float64");
    return new sirius_expression(left->type,
                                 left->nullable || right->nullable,
                                 std::move(scope),
                                 binary{acquire(left), acquire(right), operation},
                                 depth);
  });
}
sirius_status sirius_expression_case(const sirius_case_branch* branches,
                                     size_t branch_count,
                                     const sirius_expression* otherwise,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(branch_count >= 1, "Case takes at least 1 branch");
    require(branches != nullptr, "Case branches are NULL");
    std::span const inputs(branches, branch_count);
    std::vector<const sirius_expression*> operands{otherwise};
    for (const auto& branch : inputs) {
      operands.push_back(branch.condition);
      operands.push_back(branch.value);
    }
    auto [scope, depth] = combined(operands);
    std::vector<case_branch> owned;
    owned.reserve(branch_count);
    bool nullable = otherwise->nullable;
    for (const auto& branch : inputs) {
      require(branch.condition->type == SIRIUS_TYPE_BOOLEAN, "Case condition is not Boolean");
      require(branch.value->type == otherwise->type, "Case choices have different types");
      nullable = nullable || branch.value->nullable;
      owned.push_back({acquire(branch.condition), acquire(branch.value)});
    }
    return new sirius_expression(otherwise->type,
                                 nullable,
                                 std::move(scope),
                                 choice{std::move(owned), acquire(otherwise)},
                                 depth);
  });
}
sirius_status sirius_expression_is_not_null(const sirius_expression* input,
                                            sirius_expression** out_expression,
                                            sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 false,
                                 acquire(input->scope.get()),
                                 is_not_null{acquire(input)},
                                 input->depth + 1);
  });
}
sirius_status sirius_expression_is_null(const sirius_expression* input,
                                        sirius_expression** out_expression,
                                        sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 false,
                                 acquire(input->scope.get()),
                                 is_null{acquire(input)},
                                 input->depth + 1);
  });
}
sirius_status sirius_expression_not(const sirius_expression* input,
                                    sirius_expression** out_expression,
                                    sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->type == SIRIUS_TYPE_BOOLEAN, "Not input is not Boolean");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 input->nullable,
                                 acquire(input->scope.get()),
                                 negation{acquire(input)},
                                 input->depth + 1);
  });
}
sirius_status sirius_expression_cast(const sirius_expression* input,
                                     sirius_data_type type,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(type_name(type) != nullptr, "Unsupported cast type");
    if (!castable(input->type, type)) {
      throw plan_input_error(
        absl::StrCat("No cast from ", type_name(input->type), " to ", type_name(type)));
    }
    require(input->depth < max_depth, "Expression depth exceeds 256");
    const auto size_limit = std::numeric_limits<size_t>::max();
    const auto expanded =
      input->expanded_nodes == size_limit ? size_limit : input->expanded_nodes + 1;
    return new sirius_expression(type,
                                 input->nullable,
                                 acquire(input->scope.get()),
                                 cast{acquire(input)},
                                 input->depth + 1,
                                 expanded);
  });
}
namespace {
using call_arguments = std::span<const sirius_expression* const>;
sirius_expression* call_like(call_arguments arguments)
{
  auto* input = arguments[0];
  require(input->type == SIRIUS_TYPE_STRING, "Like input is not String");
  auto* pattern = std::get_if<std::string>(&arguments[1]->value);
  require(pattern != nullptr, "Like pattern is not a non-NULL String literal");
  require(input->depth < max_depth, "Expression depth exceeds 256");
  return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                               input->nullable,
                               acquire(input->scope.get()),
                               like{acquire(input), *pattern},
                               input->depth + 1);
}
sirius_expression* call_year(call_arguments arguments)
{
  auto* input = arguments[0];
  require(input->type == SIRIUS_TYPE_DATE32, "Year input is not Date32");
  require(input->depth < max_depth, "Expression depth exceeds 256");
  return new sirius_expression(SIRIUS_TYPE_INT64,
                               input->nullable,
                               acquire(input->scope.get()),
                               year{acquire(input)},
                               input->depth + 1);
}
sirius_expression* call_substring(call_arguments arguments)
{
  auto* input = arguments[0];
  require(input->type == SIRIUS_TYPE_STRING, "Substring input is not String");
  auto* start  = std::get_if<int32_t>(&arguments[1]->value);
  auto* length = std::get_if<int32_t>(&arguments[2]->value);
  require(start != nullptr, "Substring start is not a non-NULL Int32 literal");
  require(length != nullptr, "Substring length is not a non-NULL Int32 literal");
  require(*start >= 1, "Substring start is less than 1");
  require(*length >= 0, "Substring length is less than 0");
  require(input->depth < max_depth, "Expression depth exceeds 256");
  return new sirius_expression(SIRIUS_TYPE_STRING,
                               input->nullable,
                               acquire(input->scope.get()),
                               substring{acquire(input), *start, *length},
                               input->depth + 1);
}
struct builtin {
  std::string_view name;
  size_t argument_count;
  const char* count_refusal;
  sirius_expression* (*call)(call_arguments);
};
constexpr std::array builtins{
  builtin{"like", 2, "Like takes 2 arguments", call_like},
  builtin{"year", 1, "Year takes 1 argument", call_year},
  builtin{"substring", 3, "Substring takes 3 arguments", call_substring}};
}  // namespace
sirius_status sirius_expression_call(const char* name,
                                     size_t name_size,
                                     const sirius_expression* const* arguments,
                                     size_t argument_count,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(name != nullptr, "Function name is NULL");
    std::string_view const function(name, name_size);
    auto const found = std::ranges::find(builtins, function, &builtin::name);
    if (found == builtins.end()) { throw plan_input_error("Unknown function " + quote(function)); }
    require(argument_count == found->argument_count, found->count_refusal);
    require(arguments != nullptr, "Function arguments are NULL");
    call_arguments const operands(arguments, argument_count);
    require(std::ranges::find(operands, nullptr) == operands.end(), "Operand is NULL");
    return found->call(operands);
  });
}
sirius_status sirius_expression_compare(const sirius_expression* left,
                                        sirius_comparison operation,
                                        const sirius_expression* right,
                                        sirius_expression** out_expression,
                                        sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(left && right, "Comparison operand is NULL");
    require(operation <= SIRIUS_COMPARISON_GREATER_EQUAL, "Unknown comparison");
    require(left->type == right->type, "Comparison types differ");
    require(left->type != SIRIUS_TYPE_BOOLEAN || operation <= SIRIUS_COMPARISON_NOT_EQUAL,
            "Boolean comparisons support only equality and inequality");
    require(!left->scope || !right->scope || left->scope.get() == right->scope.get(),
            "Comparison operands belong to different input scopes");
    auto depth = 1 + std::max(left->depth, right->depth);
    require(depth <= max_depth, "Expression depth exceeds 256");
    constexpr auto size_limit = std::numeric_limits<size_t>::max();
    const auto expanded_nodes = left->expanded_nodes >= size_limit - right->expanded_nodes
                                  ? size_limit
                                  : left->expanded_nodes + right->expanded_nodes + 1;
    auto scope                = acquire(left->scope ? left->scope.get() : right->scope.get());
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 left->nullable || right->nullable,
                                 std::move(scope),
                                 comparison{acquire(left), acquire(right), operation},
                                 depth,
                                 expanded_nodes);
  });
}
sirius_status sirius_plan_filter(const sirius_plan_node* input,
                                 const sirius_expression* predicate,
                                 sirius_plan_node** out_node,
                                 sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input && predicate, "Filter input or predicate is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(predicate->type == SIRIUS_TYPE_BOOLEAN, "Filter predicate is not Boolean");
    require(!predicate->scope || predicate->scope.get() == input,
            "Filter predicate belongs to another input scope");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    return new sirius_plan_node(
      acquire(input->schema.get()), filter{acquire(input), acquire(predicate)}, input->depth + 1);
  });
}
sirius_status sirius_plan_project(const sirius_plan_node* input,
                                  const sirius_named_expression* columns,
                                  size_t column_count,
                                  sirius_plan_node** out_node,
                                  sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Project input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(columns && column_count, "Expected at least one output column");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    project value{acquire(input), {}};
    std::vector<field> output;
    std::set<std::string> names;
    for (size_t i = 0; i < column_count; ++i) {
      const auto* expression = columns[i].expression;
      require(expression != nullptr, "Output expression is NULL");
      require(!expression->scope || expression->scope.get() == input,
              "Output expression belongs to another input scope");
      auto name = bytes(columns[i].name, columns[i].name_size);
      require(is_valid_utf8(name), "Output column name is not UTF-8");
      require(names.insert(name).second, "Duplicate output column name");
      value.columns.push_back(acquire(expression));
      output.push_back({std::move(name), expression->type, expression->nullable});
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(std::move(schema), std::move(value), input->depth + 1);
  });
}
sirius_status sirius_plan_aggregate(const sirius_plan_node* input,
                                    sirius_aggregate_phase phase,
                                    const size_t* keys,
                                    size_t key_count,
                                    const sirius_measure* measures,
                                    size_t measure_count,
                                    sirius_plan_node** out_node,
                                    sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Aggregate input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(phase >= SIRIUS_AGGREGATE_SINGLE && phase <= SIRIUS_AGGREGATE_FINAL,
            "Unknown aggregate phase");
    require(key_count || measure_count, "Expected at least one key or measure");
    require((keys || !key_count) && (measures || !measure_count), "Keys or measures are NULL");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    const auto& columns = input->schema->fields;
    aggregate value{acquire(input), phase, {}, {}};
    std::vector<field> output;
    std::set<std::string> names;
    for (size_t i = 0; i < key_count; ++i) {
      require(keys[i] < columns.size(), "Key column is out of range");
      require(std::find(value.keys.begin(), value.keys.end(), keys[i]) == value.keys.end(),
              "Duplicate key column");
      value.keys.push_back(keys[i]);
      output.push_back(columns[keys[i]]);
      names.insert(columns[keys[i]].name);
    }
    bool merges = phase == SIRIUS_AGGREGATE_FINAL;
    std::vector<aggregate_state> merged;
    if (merges) {
      auto states = states_of(*input);
      require(states || !measure_count, "Final aggregate input has no states");
      auto key_columns = states ? states->key_columns : columns.size();
      if (states) { merged = std::move(states->states); }
      require(measure_count == merged.size(),
              "A final aggregate has one measure per state of its input");
      bool in_order = key_count == key_columns;
      for (size_t i = 0; in_order && i < key_count; ++i) {
        in_order = keys[i] == i;
      }
      require(in_order, "A final aggregate keeps the key columns of its input in order");
    }
    size_t state_column = key_count;
    for (size_t i = 0; i < measure_count; ++i) {
      const auto& measure = measures[i];
      require(measure.function >= SIRIUS_AGGREGATE_COUNT_STAR &&
                measure.function <= SIRIUS_AGGREGATE_COUNT,
              "Unknown aggregate function");
      bool counts = measure.function == SIRIUS_AGGREGATE_COUNT_STAR ||
                    measure.function == SIRIUS_AGGREGATE_COUNT;
      bool averages    = measure.function == SIRIUS_AGGREGATE_AVG;
      bool counts_rows = measure.function == SIRIUS_AGGREGATE_COUNT_STAR && !merges;
      // The type of the column the measure is over: a count of rows is over none.
      sirius_data_type input_type = 0;
      if (merges) {
        require(measure.function == merged[i].function,
                "A final measure differs from the state of its input");
        require(measure.column == state_column,
                "A final measure reads the first column of its state");
        state_column += averages ? 2 : 1;
        input_type = merged[i].input;
      } else if (!counts_rows) {
        require(measure.column < columns.size(), "Measure column is out of range");
        input_type = columns[measure.column].type;
      }
      auto defined = measure_type(measure.function, input_type);
      require(defined.has_value(),
              measure.function == SIRIUS_AGGREGATE_SUM ? "Sum column is not a number"
                                                       : "Average column is not a number");
      bool partial = phase == SIRIUS_AGGREGATE_PARTIAL;
      auto type    = partial ? state_type(measure.function, input_type) : *defined;
      auto name    = bytes(measure.name, measure.name_size);
      require(is_valid_utf8(name), "Measure name is not UTF-8");
      require(names.insert(name).second, "Duplicate output column name");
      value.measures.push_back({measure.function, counts_rows ? 0 : measure.column});
      auto count = name + "[count]";
      output.push_back({std::move(name), type, !counts});
      if (averages && partial) {
        require(names.insert(count).second, "Duplicate output column name");
        output.push_back({std::move(count), SIRIUS_TYPE_INT64, false});
      }
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(std::move(schema), std::move(value), input->depth + 1);
  });
}
sirius_status sirius_plan_hash_join(const sirius_plan_node* left,
                                    const sirius_plan_node* right,
                                    sirius_join_type type,
                                    sirius_join_build_side build_side,
                                    const size_t* left_keys,
                                    const size_t* right_keys,
                                    size_t key_count,
                                    sirius_plan_node** out_node,
                                    sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(left && right, "Join input is NULL");
    require(!is_terminal(*left) && !is_terminal(*right), "A terminal node cannot be an input");
    require(type >= SIRIUS_JOIN_INNER && type <= SIRIUS_JOIN_RIGHT, "Unknown join type");
    require(build_side <= SIRIUS_JOIN_BUILD_RIGHT, "Unknown join build side");
    require(left_keys && right_keys && key_count, "Expected at least one pair of join keys");
    // NOT IN over a row of keys is NULL by a rule of its own, which the engine's join has not.
    require(type != SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI || key_count == 1,
            "A null-aware left anti join has one key");
    auto depth = 1 + std::max(left->depth, right->depth);
    require(depth <= max_depth, "Plan node depth exceeds 256");
    hash_join value{acquire(left), acquire(right), {}, {}, type, build_side};
    const auto& left_columns  = left->schema->fields;
    const auto& right_columns = right->schema->fields;
    for (size_t i = 0; i < key_count; ++i) {
      require(left_keys[i] < left_columns.size() && right_keys[i] < right_columns.size(),
              "Join key column is out of range");
      require(left_columns[left_keys[i]].type == right_columns[right_keys[i]].type,
              "Join key types differ");
      value.left_keys.push_back(left_keys[i]);
      value.right_keys.push_back(right_keys[i]);
    }
    std::vector<field> output;
    if (type != SIRIUS_JOIN_RIGHT_SEMI && type != SIRIUS_JOIN_RIGHT_ANTI) { output = left_columns; }
    if (type == SIRIUS_JOIN_RIGHT) {
      for (auto& column : output) {
        column.nullable = true;
      }
    }
    if (type != SIRIUS_JOIN_LEFT_SEMI && type != SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI) {
      for (const auto& column : right_columns) {
        output.push_back({column.name, column.type, column.nullable || type == SIRIUS_JOIN_LEFT});
      }
    }
    std::set<std::string> names;
    for (const auto& column : output) {
      require(names.insert(column.name).second, "Duplicate output column name");
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(std::move(schema), std::move(value), depth);
  });
}
sirius_status sirius_plan_nested_loop_join(const sirius_plan_node* left,
                                           const sirius_plan_node* right,
                                           sirius_join_build_side build_side,
                                           sirius_plan_node** out_node,
                                           sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(left && right, "Join input is NULL");
    require(!is_terminal(*left) && !is_terminal(*right), "A terminal node cannot be an input");
    require(build_side <= SIRIUS_JOIN_BUILD_RIGHT, "Unknown join build side");
    auto depth = 1 + std::max(left->depth, right->depth);
    require(depth <= max_depth, "Plan node depth exceeds 256");
    auto output = left->schema->fields;
    output.insert(output.end(), right->schema->fields.begin(), right->schema->fields.end());
    std::set<std::string> names;
    for (const auto& column : output) {
      require(names.insert(column.name).second, "Duplicate output column name");
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(
      std::move(schema), nested_loop_join{acquire(left), acquire(right), build_side}, depth);
  });
}
sirius_status sirius_plan_sort(const sirius_plan_node* input,
                               const sirius_sort_key* keys,
                               size_t key_count,
                               sirius_plan_node** out_node,
                               sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Sort input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    sort value{acquire(input), sort_keys_of(*input, keys, key_count)};
    return new sirius_plan_node(acquire(input->schema.get()), std::move(value), input->depth + 1);
  });
}
sirius_status sirius_plan_top_n(const sirius_plan_node* input,
                                uint64_t limit,
                                const sirius_sort_key* keys,
                                size_t key_count,
                                sirius_plan_node** out_node,
                                sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Top-N input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(limit != 0, "A top-N keeps at least one row");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    top_n value{acquire(input), sort_keys_of(*input, keys, key_count), limit};
    return new sirius_plan_node(acquire(input->schema.get()), std::move(value), input->depth + 1);
  });
}
sirius_status sirius_plan_exchange_sink(const sirius_plan_node* input,
                                        const sirius_port* port,
                                        sirius_plan_node** out_node,
                                        sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input && port, "Sink input or port is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    auto contract = port_of(*port, input->schema->fields.size());
    auto states   = states_of(*input);
    auto carried  = states ? std::move(states->states) : std::vector<aggregate_state>{};
    require(contract.states.empty() || contract.states == carried,
            "The states of a sink's port are those of its input");
    contract.states = std::move(carried);
    return new sirius_plan_node(acquire(input->schema.get()),
                                exchange_sink{acquire(input), std::move(contract)},
                                input->depth + 1);
  });
}
sirius_status sirius_plan_exchange_source(const sirius_schema* schema,
                                          const sirius_port* port,
                                          uint32_t partition,
                                          sirius_plan_node** out_node,
                                          sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(schema && port, "Source schema or port is NULL");
    auto contract = port_of(*port, schema->fields.size());
    require(partition < contract.partition_count, "Partition is out of range");
    auto types          = state_column_types(contract.states);
    const auto& columns = schema->fields;
    require(
      types.size() <= columns.size() &&
        std::equal(types.begin(),
                   types.end(),
                   columns.end() - static_cast<std::ptrdiff_t>(types.size()),
                   [](sirius_data_type type, const field& column) { return type == column.type; }),
      "Port states do not fit the schema");
    return new sirius_plan_node(
      acquire(schema), exchange_source{std::move(contract), partition}, 1);
  });
}
sirius_status sirius_plan_output(const sirius_plan_node* input,
                                 const char* name,
                                 size_t name_size,
                                 sirius_plan_node** out_node,
                                 sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Output input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    auto text = bytes(name, name_size);
    require(is_valid_utf8(text), "Output name is not UTF-8");
    return new sirius_plan_node(
      acquire(input->schema.get()), output{std::move(text), acquire(input)}, input->depth + 1);
  });
}
sirius_status sirius_plan_runtime_filter_sink(const sirius_plan_node* input,
                                              uint32_t filter_id,
                                              size_t column,
                                              sirius_plan_node** out_node,
                                              sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Runtime filter input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(column < input->schema->fields.size(), "Runtime filter column is out of range");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    return new sirius_plan_node(acquire(input->schema.get()),
                                runtime_filter_sink{acquire(input), filter_id, column},
                                input->depth + 1);
  });
}
sirius_status sirius_plan_runtime_filter_source(const sirius_plan_node* input,
                                                uint32_t filter_id,
                                                size_t column,
                                                sirius_filter_wait wait,
                                                sirius_plan_node** out_node,
                                                sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input != nullptr, "Runtime filter input is NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(column < input->schema->fields.size(), "Runtime filter column is out of range");
    require(wait <= SIRIUS_FILTER_WAIT_BUILD, "Unknown runtime filter wait");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    return new sirius_plan_node(acquire(input->schema.get()),
                                runtime_filter_source{acquire(input), filter_id, column, wait},
                                input->depth + 1);
  });
}
sirius_data_type sirius_expression_type(const sirius_expression* value) noexcept
{
  return value ? value->type : 0;
}
uint32_t sirius_expression_nullable(const sirius_expression* value) noexcept
{
  return value && value->nullable;
}
sirius_plan_node_kind sirius_plan_node_get_kind(const sirius_plan_node* node) noexcept
{
  if (!node) { return 0; }
  constexpr std::array<sirius_plan_node_kind, 14> kinds{SIRIUS_NODE_PARQUET_SCAN,
                                                        SIRIUS_NODE_FILTER,
                                                        SIRIUS_NODE_PARQUET_SPLIT_SCAN,
                                                        SIRIUS_NODE_AGGREGATE,
                                                        SIRIUS_NODE_EXCHANGE_SINK,
                                                        SIRIUS_NODE_EXCHANGE_SOURCE,
                                                        SIRIUS_NODE_OUTPUT,
                                                        SIRIUS_NODE_PROJECT,
                                                        SIRIUS_NODE_SORT,
                                                        SIRIUS_NODE_HASH_JOIN,
                                                        SIRIUS_NODE_TOP_N,
                                                        SIRIUS_NODE_NESTED_LOOP_JOIN,
                                                        SIRIUS_NODE_RUNTIME_FILTER_SINK,
                                                        SIRIUS_NODE_RUNTIME_FILTER_SOURCE};
  return kinds[node->value.index()];
}
sirius_plan_node* sirius_plan_node_input(const sirius_plan_node* node) noexcept
{
  return node ? const_cast<sirius_plan_node*>(input_of(*node)) : nullptr;
}
sirius_plan_node* sirius_plan_node_right_input(const sirius_plan_node* node) noexcept
{
  return node ? const_cast<sirius_plan_node*>(right_of(*node)) : nullptr;
}
sirius_join_build_side sirius_plan_node_join_build_side(const sirius_plan_node* node) noexcept
{
  return node ? build_side_of(*node) : sirius_join_build_side{SIRIUS_JOIN_BUILD_AUTO};
}
sirius_schema* sirius_plan_node_schema(const sirius_plan_node* node) noexcept
{
  return node ? node->schema.get() : nullptr;
}
sirius_status sirius_plan_from_root(const sirius_plan_node* root,
                                    sirius_plan** out_plan,
                                    sirius_error** out_error) noexcept
{
  return create(out_plan, out_error, [&] {
    require(root != nullptr, "Root is NULL");
    return new sirius_plan(acquire(root), describer().text(*root));
  });
}
sirius_plan_node* sirius_plan_root(const sirius_plan* plan) noexcept
{
  return plan ? plan->root.get() : nullptr;
}
const char* sirius_plan_describe(const sirius_plan* plan) noexcept
{
  return plan ? plan->description.c_str() : "";
}
void sirius_schema_retain(sirius_schema* value) noexcept { sirius::c_api::retain(value); }
void sirius_schema_release(sirius_schema* value) noexcept { sirius::c_api::release(value); }
void sirius_expression_retain(sirius_expression* value) noexcept { sirius::c_api::retain(value); }
void sirius_expression_release(sirius_expression* value) noexcept { sirius::c_api::release(value); }
void sirius_plan_node_retain(sirius_plan_node* value) noexcept { sirius::c_api::retain(value); }
void sirius_plan_node_release(sirius_plan_node* value) noexcept { sirius::c_api::release(value); }
void sirius_plan_retain(sirius_plan* value) noexcept { sirius::c_api::retain(value); }
void sirius_plan_release(sirius_plan* value) noexcept { sirius::c_api::release(value); }
