// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/error_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "io/s3/scope_policy.hpp"

#include <absl/strings/ascii.h>
#include <absl/strings/escaping.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <set>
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
std::string quoted(std::string_view value) { return "\"" + absl::CHexEscape(value) + "\""; }
/// @p days since 1970-01-01 as `YYYY-MM-DD`, in the proleptic Gregorian calendar.
std::string date_text(int32_t days)
{
  // <chrono> would bring std::quoted into the overload set of quoted() above.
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
  std::snprintf(text, sizeof text, "%04lld-%02u-%02u", static_cast<long long>(year), month, day);
  return text;
}
// Print shared expression nodes once; expanding a shared DAG can grow exponentially.
std::string expression_text(const sirius_expression& expression,
                            std::unordered_map<const sirius_expression*, size_t>& ids,
                            std::string& definitions)
{
  auto [position, inserted] = ids.emplace(&expression, ids.size());
  auto label                = "e" + std::to_string(position->second);
  if (!inserted) { return label; }
  std::string value;
  if (auto literal = std::get_if<int64_t>(&expression.value)) {
    value = std::to_string(*literal);
  } else if (auto literal = std::get_if<int32_t>(&expression.value)) {
    value = std::to_string(*literal);
  } else if (auto literal = std::get_if<bool>(&expression.value)) {
    value = *literal ? "true" : "false";
  } else if (auto reference = std::get_if<column>(&expression.value)) {
    value = "$" + std::to_string(reference->index);
  } else if (auto literal = std::get_if<double>(&expression.value)) {
    value = absl::StrCat(*literal);
  } else if (auto literal = std::get_if<date>(&expression.value)) {
    value = "date32 '" + date_text(literal->days) + "'";
  } else if (auto literal = std::get_if<std::string>(&expression.value)) {
    value = quoted(*literal);
  } else if (std::holds_alternative<null_literal>(expression.value)) {
    value = "NULL";
  } else if (auto both = std::get_if<logical>(&expression.value)) {
    auto left  = expression_text(*both->left, ids, definitions);
    auto right = expression_text(*both->right, ids, definitions);
    value      = left + (both->operation == SIRIUS_LOGICAL_AND ? " AND " : " OR ") + right;
  } else if (auto chosen = std::get_if<choice>(&expression.value)) {
    auto condition = expression_text(*chosen->condition, ids, definitions);
    auto then      = expression_text(*chosen->then, ids, definitions);
    auto otherwise = expression_text(*chosen->otherwise, ids, definitions);
    value          = "CASE WHEN " + condition + " THEN " + then + " ELSE " + otherwise + " END";
  } else if (auto operation = std::get_if<arithmetic>(&expression.value)) {
    constexpr std::array symbols{"+", "-", "*", "/"};
    auto left  = expression_text(*operation->left, ids, definitions);
    auto right = expression_text(*operation->right, ids, definitions);
    value      = left + " " + symbols[operation->operation] + " " + right;
  } else if (auto matched = std::get_if<like>(&expression.value)) {
    value =
      expression_text(*matched->input, ids, definitions) + " LIKE " + quoted(matched->pattern);
  } else if (auto tested = std::get_if<is_not_null>(&expression.value)) {
    value = expression_text(*tested->input, ids, definitions) + " IS NOT NULL";
  } else if (auto tested = std::get_if<is_null>(&expression.value)) {
    value = expression_text(*tested->input, ids, definitions) + " IS NULL";
  } else if (auto negated = std::get_if<negation>(&expression.value)) {
    value = "NOT " + expression_text(*negated->input, ids, definitions);
  } else if (auto extracted = std::get_if<year>(&expression.value)) {
    value = "year(" + expression_text(*extracted->input, ids, definitions) + ")";
  } else if (auto converted = std::get_if<cast>(&expression.value)) {
    value = "CAST(" + expression_text(*converted->input, ids, definitions) + " AS Float64)";
  } else if (auto sliced = std::get_if<substring>(&expression.value)) {
    value = "substring(" + expression_text(*sliced->input, ids, definitions) + ", " +
            std::to_string(sliced->start) + ", " + std::to_string(sliced->length) + ")";
  } else {
    const auto& comparison = std::get<sirius::c_api::plan::comparison>(expression.value);
    constexpr std::array symbols{"=", "!=", "<", "<=", ">", ">="};
    auto left  = expression_text(*comparison.left, ids, definitions);
    auto right = expression_text(*comparison.right, ids, definitions);
    value      = left + " " + symbols[comparison.operation] + " " + right;
  }
  definitions += label + " = " + value + "\n";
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
  if (auto value = std::get_if<hash_join>(&node.value)) { return value->probe.get(); }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) { return value->probe.get(); }
  return nullptr;
}
const sirius_plan_node* build_of(const sirius_plan_node& node)
{
  if (auto value = std::get_if<hash_join>(&node.value)) { return value->build.get(); }
  if (auto value = std::get_if<nested_loop_join>(&node.value)) { return value->build.get(); }
  return nullptr;
}
bool is_terminal(const sirius_plan_node& node)
{
  return std::holds_alternative<exchange_sink>(node.value) ||
         std::holds_alternative<output>(node.value);
}
/// The worker set @p set and its number of workers, as `name[4]`.
std::string workers_text(const sirius_worker_set& set)
{
  return absl::CHexEscape(set.name) + "[" + std::to_string(set.size) + "]";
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
/// How an exchange of @p schema's columns routes its rows, as `hash(a, b)`, `gather` or
/// `broadcast`.
std::string routing_text(const sirius_schema& schema,
                         sirius_exchange_mode mode,
                         const std::vector<size_t>& keys)
{
  if (mode == SIRIUS_EXCHANGE_GATHER) { return "gather"; }
  if (mode == SIRIUS_EXCHANGE_BROADCAST) { return "broadcast"; }
  return "hash(" + column_names(schema, &keys) + ")";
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
/// The runtime filters at @p columns of @p schema, as `rf2:a, rf5:b`.
std::string filters_text(const sirius_schema& schema,
                         const std::vector<runtime_filter>& filters,
                         const std::vector<size_t>* columns = nullptr)
{
  std::string result;
  for (const auto& filter : filters) {
    if (!result.empty()) { result += ", "; }
    auto column = columns ? (*columns)[filter.column] : filter.column;
    result += "rf" + std::to_string(filter.id) + ":" + absl::CHexEscape(schema.fields[column].name);
  }
  return result;
}
std::string node_text(const sirius_plan_node& node,
                      std::unordered_map<const sirius_expression*, size_t>& expressions,
                      std::string& definitions)
{
  if (auto scan = std::get_if<parquet_scan>(&node.value)) {
    struct {
      std::string operator()(local_file const& file) const
      {
        return "ParquetScan(path=" + quoted(file.path) + ")";
      }
      std::string operator()(s3_object const&) const
      {
        return "ParquetScan(uri=\"" + std::string(sirius::io::s3::redacted_s3_location) + "\")";
      }
    } show;
    return std::visit(show, scan->source());
  }
  if (auto value = std::get_if<filter>(&node.value)) {
    return "Filter(" + expression_text(*value->predicate, expressions, definitions) + ")";
  }
  if (auto scan = std::get_if<parquet_split_scan>(&node.value)) {
    return "Scan " + absl::CHexEscape(scan->table) + " [" + column_names(*node.schema) +
           "]  shards=explicit_splits" +
           (scan->filters.empty() ? ""
                                  : " filters=[" + filters_text(*node.schema, scan->filters) + "]");
  }
  if (auto sink = std::get_if<exchange_sink>(&node.value)) {
    return "ExchangeSink x" + std::to_string(sink->exchange_id) + " " +
           routing_text(*node.schema, sink->mode, sink->keys) + " -> " +
           workers_text(*sink->targets);
  }
  if (auto source = std::get_if<exchange_source>(&node.value)) {
    // The stage that sends is the one that ends in the exchange's sink.
    return "ExchangeSource x" + std::to_string(source->exchange_id) + " " +
           routing_text(*node.schema, source->mode, source->keys) + " <- S" +
           std::to_string(source->exchange_id) + " senders=" + workers_text(*source->senders);
  }
  if (auto result = std::get_if<output>(&node.value)) { return "Output " + quoted(result->name); }
  if (auto value = std::get_if<project>(&node.value)) {
    std::string columns;
    for (size_t i = 0; i < value->columns.size(); ++i) {
      if (i) { columns += ", "; }
      columns += absl::CHexEscape(node.schema->fields[i].name) +
                 " := " + expression_text(*value->columns[i], expressions, definitions);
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
           column_names(*value->probe->schema, &value->probe_keys) + "] = build [" +
           column_names(*value->build->schema, &value->build_keys) + "]" +
           (value->filters.empty()
              ? ""
              : " builds=[" +
                  filters_text(*value->build->schema, value->filters, &value->build_keys) + "]");
  }
  if (std::holds_alternative<nested_loop_join>(node.value)) { return "NestedLoopJoin inner"; }
  const auto& value = std::get<aggregate>(node.value);
  const auto& input = *value.input->schema;
  std::string measures;
  for (const auto& measure : value.measures) {
    if (!measures.empty()) { measures += ", "; }
    constexpr std::array functions{"sum", "avg", "min", "max", "count"};
    measures += measure.function == SIRIUS_AGGREGATE_COUNT_STAR
                  ? "count(*)"
                  : std::string(functions[measure.function - SIRIUS_AGGREGATE_SUM]) + "(" +
                      absl::CHexEscape(input.fields[measure.column].name) + ")";
  }
  constexpr std::array phases{"partial", "final", "single"};
  return std::string("Aggregate ") + phases[value.phase - 1] + " keys=[" +
         column_names(input, &value.keys) + "] measures=[" + measures + "]";
}
/// The lines of @p node and of what is under it: @p first before its own line, @p rest before
/// the lines of its inputs.
void tree_text(const sirius_plan_node& node,
               const std::string& first,
               const std::string& rest,
               std::string& result,
               std::unordered_map<const sirius_expression*, size_t>& expressions,
               std::string& definitions)
{
  result += first + node_text(node, expressions, definitions) + '\n';
  if (auto* build = build_of(node)) {
    tree_text(*input_of(node), rest + "├─ ", rest + "│  ", result, expressions, definitions);
    tree_text(*build, rest + "└─ ", rest + "   ", result, expressions, definitions);
  } else if (auto* input = input_of(node)) {
    tree_text(*input, rest + "└─ ", rest + "   ", result, expressions, definitions);
  }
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
    require(keys[i].descending <= 1 && keys[i].nulls_first <= 1,
            "Sort key direction and NULL placement must be 0 or 1");
    result.push_back({keys[i].column, keys[i].descending != 0, keys[i].nulls_first != 0});
  }
  return result;
}
/// The runtime filters of a scan of @p columns columns, which state a wait up to @p last_wait,
/// or of a join of that many keys, which state none.
std::vector<runtime_filter> runtime_filters_of(const sirius_runtime_filter* filters,
                                               size_t filter_count,
                                               size_t columns,
                                               sirius_filter_wait last_wait)
{
  require(filters || !filter_count, "Runtime filters are NULL");
  std::vector<runtime_filter> result;
  std::set<uint32_t> ids;
  for (size_t i = 0; i < filter_count; ++i) {
    require(filters[i].column < columns, "Runtime filter column is out of range");
    require(filters[i].wait <= last_wait,
            last_wait == SIRIUS_FILTER_WAIT_NEVER
              ? "A runtime filter states its wait on the scan that applies it"
              : "Unknown runtime filter wait");
    require(ids.insert(filters[i].id).second, "Duplicate runtime filter id");
    result.push_back({filters[i].id, filters[i].column, filters[i].wait});
  }
  return result;
}
/// The key positions of @p exchange, checked by the rules of its mode against the @p columns
/// columns that cross it.
std::vector<size_t> exchange_keys_of(const sirius_exchange& exchange, size_t columns)
{
  std::vector<size_t> keys;
  if (exchange.mode == SIRIUS_EXCHANGE_GATHER) {
    require(exchange.key_count == 0, "A gather exchange takes no keys");
    require(exchange.targets->size == 1, "A gather exchange has one target worker");
  } else if (exchange.mode == SIRIUS_EXCHANGE_BROADCAST) {
    require(exchange.key_count == 0, "A broadcast exchange takes no keys");
  } else {
    require(exchange.mode == SIRIUS_EXCHANGE_HASH, "Unknown exchange mode");
    require(exchange.keys && exchange.key_count, "A hash exchange needs a key");
    for (size_t i = 0; i < exchange.key_count; ++i) {
      auto key = exchange.keys[i];
      require(key < columns, "Key column is out of range");
      require(std::find(keys.begin(), keys.end(), key) == keys.end(), "Duplicate key column");
      keys.push_back(key);
    }
  }
  return keys;
}
const char* type_name(sirius_data_type type)
{
  constexpr std::array names{"Boolean", "Int64", "String", "Float64", "Date32", "Int32"};
  return names[type - 1];
}
std::string describe(const sirius_plan_node& root, const instance* stage = nullptr)
{
  std::string result;
  std::string definitions;
  if (stage) {
    // A stage is named after what it ends in: the exchange it sends on, or its output.
    auto sink = std::get_if<exchange_sink>(&root.value);
    result    = "Stage S" +
             (sink ? std::to_string(sink->exchange_id)
                   : ":" + absl::CHexEscape(std::get<output>(root.value).name)) +
             " instance " + absl::CHexEscape(stage->workers->name) + "#" +
             std::to_string(stage->worker) + "\n";
  }
  std::unordered_map<const sirius_expression*, size_t> expressions;
  // A file scan under filters keeps the chain form; anything else is a tree, root first.
  bool tree = false;
  for (auto* node = &root; node; node = input_of(*node)) {
    tree = tree || !(std::holds_alternative<parquet_scan>(node->value) ||
                     std::holds_alternative<filter>(node->value));
  }
  if (tree) {
    tree_text(root, "", "", result, expressions, definitions);
  } else {
    size_t depth = 0;
    for (auto* node = &root; node; node = input_of(*node), ++depth) {
      result.append(2 * depth, ' ');
      result += node_text(*node, expressions, definitions) + '\n';
    }
  }
  if (tree) { return definitions + result; }
  result += "Output: ";
  for (size_t i = 0; i < root.schema->fields.size(); ++i) {
    const auto& field = root.schema->fields[i];
    if (i) { result += ", "; }
    result += quoted(field.name) + ": " + type_name(field.type) + (field.nullable ? "?" : "");
  }
  return definitions + result + '\n';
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
      require(fields[i].type >= SIRIUS_TYPE_BOOLEAN && fields[i].type <= SIRIUS_TYPE_INT32,
              "Unsupported field type");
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
                                              const sirius_runtime_filter* filters,
                                              size_t filter_count,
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
    auto applied =
      runtime_filters_of(filters, filter_count, schema->fields.size(), SIRIUS_FILTER_WAIT_BUILD);
    return new sirius_plan_node(
      acquire(schema),
      parquet_split_scan{std::move(name), std::move(result), std::move(applied)},
      1);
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
    require(std::isfinite(value), "Float64 literal is not finite");
    return new sirius_expression(SIRIUS_TYPE_FLOAT64, false, {}, value, 1);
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
    require(type >= SIRIUS_TYPE_BOOLEAN && type <= SIRIUS_TYPE_INT32, "Unsupported literal type");
    return new sirius_expression(type, true, {}, null_literal{}, 1);
  });
}
namespace {
/// The scope and depth of an expression over @p left and @p right.
std::pair<owner<sirius_plan_node>, size_t> combined(const sirius_expression* left,
                                                    const sirius_expression* right)
{
  require(left && right, "Operand is NULL");
  require(!left->scope || !right->scope || left->scope.get() == right->scope.get(),
          "Operands belong to different input scopes");
  auto depth = 1 + std::max(left->depth, right->depth);
  require(depth <= max_depth, "Expression depth exceeds 256");
  return {acquire(left->scope ? left->scope.get() : right->scope.get()), depth};
}
}  // namespace
sirius_status sirius_expression_logical(const sirius_expression* left,
                                        sirius_logical operation,
                                        const sirius_expression* right,
                                        sirius_expression** out_expression,
                                        sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    auto [scope, depth] = combined(left, right);
    require(operation <= SIRIUS_LOGICAL_OR, "Unknown logical operation");
    require(left->type == SIRIUS_TYPE_BOOLEAN && right->type == SIRIUS_TYPE_BOOLEAN,
            "Logical operand is not Boolean");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 left->nullable || right->nullable,
                                 std::move(scope),
                                 logical{acquire(left), acquire(right), operation},
                                 depth);
  });
}
sirius_status sirius_expression_arithmetic(const sirius_expression* left,
                                           sirius_arithmetic operation,
                                           const sirius_expression* right,
                                           sirius_expression** out_expression,
                                           sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    auto [scope, depth] = combined(left, right);
    require(operation <= SIRIUS_ARITHMETIC_DIVIDE, "Unknown arithmetic operation");
    require(left->type == right->type, "Arithmetic operand types differ");
    require(left->type == SIRIUS_TYPE_INT64 || left->type == SIRIUS_TYPE_FLOAT64,
            "Arithmetic operands are not Int64 or Float64");
    require(operation != SIRIUS_ARITHMETIC_DIVIDE || left->type == SIRIUS_TYPE_FLOAT64,
            "Division operands are not Float64");
    return new sirius_expression(left->type,
                                 left->nullable || right->nullable,
                                 std::move(scope),
                                 arithmetic{acquire(left), acquire(right), operation},
                                 depth);
  });
}
sirius_status sirius_expression_case(const sirius_expression* condition,
                                     const sirius_expression* then,
                                     const sirius_expression* otherwise,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(condition != nullptr, "Operand is NULL");
    auto [scope, depth] = combined(then, otherwise);
    require(condition->type == SIRIUS_TYPE_BOOLEAN, "Case condition is not Boolean");
    require(then->type == otherwise->type, "Case choices have different types");
    require(!condition->scope || !scope || condition->scope.get() == scope.get(),
            "Operands belong to different input scopes");
    depth = std::max(depth, condition->depth + 1);
    require(depth <= max_depth, "Expression depth exceeds 256");
    if (!scope) { scope = acquire(condition->scope.get()); }
    return new sirius_expression(then->type,
                                 then->nullable || otherwise->nullable,
                                 std::move(scope),
                                 choice{acquire(condition), acquire(then), acquire(otherwise)},
                                 depth);
  });
}
sirius_status sirius_expression_like(const sirius_expression* input,
                                     const char* pattern,
                                     size_t pattern_size,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->type == SIRIUS_TYPE_STRING, "Like input is not String");
    require(pattern || !pattern_size, "Like pattern is NULL");
    std::string text(pattern ? pattern : "", pattern_size);
    require(text.find('\0') == std::string::npos, "Embedded NUL is not allowed");
    require(is_valid_utf8(text), "Like pattern is not UTF-8");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 input->nullable,
                                 acquire(input->scope.get()),
                                 like{acquire(input), std::move(text)},
                                 input->depth + 1);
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
    require(input->type == SIRIUS_TYPE_INT32 || input->type == SIRIUS_TYPE_INT64,
            "Cast input is not Int32 or Int64");
    require(type == SIRIUS_TYPE_FLOAT64, "Cast type is not Float64");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(
      type, input->nullable, acquire(input->scope.get()), cast{acquire(input)}, input->depth + 1);
  });
}
sirius_status sirius_expression_year(const sirius_expression* input,
                                     sirius_expression** out_expression,
                                     sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->type == SIRIUS_TYPE_DATE32, "Year input is not Date32");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_INT64,
                                 input->nullable,
                                 acquire(input->scope.get()),
                                 year{acquire(input)},
                                 input->depth + 1);
  });
}
sirius_status sirius_expression_substring(const sirius_expression* input,
                                          int32_t start,
                                          int32_t length,
                                          sirius_expression** out_expression,
                                          sirius_error** out_error) noexcept
{
  return create(out_expression, out_error, [&] {
    require(input != nullptr, "Operand is NULL");
    require(input->type == SIRIUS_TYPE_STRING, "Substring input is not String");
    require(start >= 1, "Substring start is less than 1");
    require(length >= 0, "Substring length is less than 0");
    require(input->depth < max_depth, "Expression depth exceeds 256");
    return new sirius_expression(SIRIUS_TYPE_STRING,
                                 input->nullable,
                                 acquire(input->scope.get()),
                                 substring{acquire(input), start, length},
                                 input->depth + 1);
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
    auto scope = acquire(left->scope ? left->scope.get() : right->scope.get());
    return new sirius_expression(SIRIUS_TYPE_BOOLEAN,
                                 left->nullable || right->nullable,
                                 std::move(scope),
                                 comparison{acquire(left), acquire(right), operation},
                                 depth);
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
    require(phase >= SIRIUS_AGGREGATE_PARTIAL && phase <= SIRIUS_AGGREGATE_SINGLE,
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
    for (size_t i = 0; i < measure_count; ++i) {
      const auto& measure = measures[i];
      require(measure.function >= SIRIUS_AGGREGATE_COUNT_STAR &&
                measure.function <= SIRIUS_AGGREGATE_COUNT,
              "Unknown aggregate function");
      bool averages = measure.function == SIRIUS_AGGREGATE_AVG;
      bool counts   = measure.function == SIRIUS_AGGREGATE_COUNT_STAR ||
                    measure.function == SIRIUS_AGGREGATE_COUNT;
      // Only a count of rows reads no column: every other measure reads one, the Int64 states
      // of a count or the Int64 or Float64 input of a count of values, or the input or states
      // of a sum, a min or a max.
      bool counts_rows =
        measure.function == SIRIUS_AGGREGATE_COUNT_STAR && phase != SIRIUS_AGGREGATE_FINAL;
      sirius_data_type type = SIRIUS_TYPE_INT64;
      if (!counts_rows) {
        require(measure.column < columns.size(), "Measure column is out of range");
        type = columns[measure.column].type;
        if (averages) {
          // The state of an average is its sum, then its count.
          require(type == SIRIUS_TYPE_FLOAT64, "Average column is not Float64");
          require(phase != SIRIUS_AGGREGATE_FINAL ||
                    (measure.column + 1 < columns.size() &&
                     columns[measure.column + 1].type == SIRIUS_TYPE_INT64),
                  "Average state has no Int64 count after its sum");
        } else {
          bool state = counts && phase == SIRIUS_AGGREGATE_FINAL;
          require(type == SIRIUS_TYPE_INT64 || (type == SIRIUS_TYPE_FLOAT64 && !state),
                  state ? "Measure column is not Int64" : "Measure column is not Int64 or Float64");
          if (counts) { type = SIRIUS_TYPE_INT64; }
        }
      }
      auto name = bytes(measure.name, measure.name_size);
      require(is_valid_utf8(name), "Measure name is not UTF-8");
      require(names.insert(name).second, "Duplicate output column name");
      value.measures.push_back({measure.function, counts_rows ? 0 : measure.column});
      auto count = name + ".count";
      output.push_back({std::move(name), type, !counts});
      if (averages && phase == SIRIUS_AGGREGATE_PARTIAL) {
        require(names.insert(count).second, "Duplicate output column name");
        output.push_back({std::move(count), SIRIUS_TYPE_INT64, false});
      }
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(std::move(schema), std::move(value), input->depth + 1);
  });
}
sirius_status sirius_plan_hash_join(const sirius_plan_node* probe,
                                    const sirius_plan_node* build,
                                    sirius_join_type type,
                                    const size_t* probe_keys,
                                    const size_t* build_keys,
                                    size_t key_count,
                                    const sirius_join_options* options,
                                    sirius_plan_node** out_node,
                                    sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(probe && build, "Join input is NULL");
    require(!is_terminal(*probe) && !is_terminal(*build), "A terminal node cannot be an input");
    require(type >= SIRIUS_JOIN_INNER && type <= SIRIUS_JOIN_RIGHT, "Unknown join type");
    require(probe_keys && build_keys && key_count, "Expected at least one pair of join keys");
    // NOT IN over a row of keys is NULL by a rule of its own, which the engine's join has not.
    require(type != SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI || key_count == 1,
            "A null-aware left anti join has one key");
    auto const* filters     = options ? options->filters : nullptr;
    auto const filter_count = options ? options->filter_count : 0;
    // A filter of the build keys would drop the probe rows a left join returns unmatched.
    require(type != SIRIUS_JOIN_LEFT || !filter_count, "A left join builds no runtime filter");
    require(type != SIRIUS_JOIN_RIGHT_SEMI || !filter_count,
            "A right semi join builds no runtime filter");
    require(type != SIRIUS_JOIN_RIGHT_ANTI || !filter_count,
            "A right anti join builds no runtime filter");
    // It returns the probe rows without a match, which a filter of the build keys would drop.
    require(type != SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI || !filter_count,
            "A null-aware left anti join builds no runtime filter");
    require(type != SIRIUS_JOIN_RIGHT || !filter_count, "A right join builds no runtime filter");
    auto depth = 1 + std::max(probe->depth, build->depth);
    require(depth <= max_depth, "Plan node depth exceeds 256");
    hash_join value{acquire(probe),
                    acquire(build),
                    {},
                    {},
                    type,
                    runtime_filters_of(filters, filter_count, key_count, SIRIUS_FILTER_WAIT_NEVER)};
    const auto& left  = probe->schema->fields;
    const auto& right = build->schema->fields;
    for (size_t i = 0; i < key_count; ++i) {
      require(probe_keys[i] < left.size() && build_keys[i] < right.size(),
              "Join key column is out of range");
      require(left[probe_keys[i]].type == right[build_keys[i]].type, "Join key types differ");
      value.probe_keys.push_back(probe_keys[i]);
      value.build_keys.push_back(build_keys[i]);
    }
    std::vector<field> output;
    if (type != SIRIUS_JOIN_RIGHT_SEMI && type != SIRIUS_JOIN_RIGHT_ANTI) { output = left; }
    if (type == SIRIUS_JOIN_RIGHT) {
      for (auto& column : output) {
        column.nullable = true;
      }
    }
    if (type != SIRIUS_JOIN_LEFT_SEMI && type != SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI) {
      for (const auto& column : right) {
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
sirius_status sirius_plan_nested_loop_join(const sirius_plan_node* probe,
                                           const sirius_plan_node* build,
                                           sirius_plan_node** out_node,
                                           sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(probe && build, "Join input is NULL");
    require(!is_terminal(*probe) && !is_terminal(*build), "A terminal node cannot be an input");
    auto depth = 1 + std::max(probe->depth, build->depth);
    require(depth <= max_depth, "Plan node depth exceeds 256");
    auto output = probe->schema->fields;
    output.insert(output.end(), build->schema->fields.begin(), build->schema->fields.end());
    std::set<std::string> names;
    for (const auto& column : output) {
      require(names.insert(column.name).second, "Duplicate output column name");
    }
    owner<sirius_schema> schema(new sirius_schema(std::move(output)));
    return new sirius_plan_node(
      std::move(schema), nested_loop_join{acquire(probe), acquire(build)}, depth);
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
sirius_status sirius_worker_set_create(const char* name,
                                       size_t name_size,
                                       size_t size,
                                       sirius_worker_set** out_set,
                                       sirius_error** out_error) noexcept
{
  return create(out_set, out_error, [&] {
    auto text = bytes(name, name_size);
    require(is_valid_utf8(text), "Worker set name is not UTF-8");
    require(size != 0, "A worker set has at least one worker");
    return new sirius_worker_set(std::move(text), size);
  });
}
size_t sirius_worker_set_size(const sirius_worker_set* set) noexcept { return set ? set->size : 0; }
sirius_status sirius_plan_exchange_sink(const sirius_plan_node* input,
                                        uint32_t exchange_id,
                                        const sirius_exchange* exchange,
                                        sirius_plan_node** out_node,
                                        sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(input && exchange && exchange->targets, "Sink input, exchange or targets are NULL");
    require(!is_terminal(*input), "A terminal node cannot be an input");
    require(input->depth < max_depth, "Plan node depth exceeds 256");
    auto keys = exchange_keys_of(*exchange, input->schema->fields.size());
    return new sirius_plan_node(
      acquire(input->schema.get()),
      exchange_sink{
        acquire(input), exchange_id, exchange->mode, std::move(keys), acquire(exchange->targets)},
      input->depth + 1);
  });
}
sirius_status sirius_plan_exchange_source(uint32_t exchange_id,
                                          const sirius_schema* schema,
                                          const sirius_exchange* exchange,
                                          const sirius_worker_set* senders,
                                          sirius_plan_node** out_node,
                                          sirius_error** out_error) noexcept
{
  return create(out_node, out_error, [&] {
    require(schema && senders, "Source schema or senders are NULL");
    require(exchange && exchange->targets, "Source exchange or targets are NULL");
    auto keys = exchange_keys_of(*exchange, schema->fields.size());
    return new sirius_plan_node(
      acquire(schema),
      exchange_source{
        exchange_id, acquire(senders), exchange->mode, std::move(keys), acquire(exchange->targets)},
      1);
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
      acquire(input->schema.get()), output{acquire(input), std::move(text)}, input->depth + 1);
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
  constexpr std::array<sirius_plan_node_kind, 12> kinds{SIRIUS_NODE_PARQUET_SCAN,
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
                                                        SIRIUS_NODE_NESTED_LOOP_JOIN};
  return kinds[node->value.index()];
}
sirius_plan_node* sirius_plan_node_input(const sirius_plan_node* node) noexcept
{
  return node ? const_cast<sirius_plan_node*>(input_of(*node)) : nullptr;
}
sirius_plan_node* sirius_plan_node_build_input(const sirius_plan_node* node) noexcept
{
  return node ? const_cast<sirius_plan_node*>(build_of(*node)) : nullptr;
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
    return new sirius_plan(acquire(root), std::nullopt, describe(*root));
  });
}
sirius_status sirius_plan_create_instance(const sirius_plan_node* terminal,
                                          const sirius_worker_set* workers,
                                          size_t worker,
                                          sirius_plan** out_plan,
                                          sirius_error** out_error) noexcept
{
  return create(out_plan, out_error, [&] {
    require(terminal && workers, "Terminal or workers are NULL");
    require(is_terminal(*terminal), "An instance ends in an exchange sink or an output");
    require(worker < workers->size, "Worker number is out of range");
    instance value{acquire(workers), worker};
    auto description = describe(*terminal, &value);
    return new sirius_plan(acquire(terminal), std::move(value), std::move(description));
  });
}
uint32_t sirius_plan_is_instance(const sirius_plan* plan) noexcept
{
  return plan && plan->instance.has_value();
}
size_t sirius_plan_instance_worker(const sirius_plan* plan) noexcept
{
  return plan && plan->instance ? plan->instance->worker : 0;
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
void sirius_worker_set_retain(sirius_worker_set* value) noexcept { sirius::c_api::retain(value); }
void sirius_worker_set_release(sirius_worker_set* value) noexcept { sirius::c_api::release(value); }
void sirius_plan_retain(sirius_plan* value) noexcept { sirius::c_api::retain(value); }
void sirius_plan_release(sirius_plan* value) noexcept { sirius::c_api::release(value); }
