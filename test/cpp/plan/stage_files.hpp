// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// Reads the stage files of one query: `query.json`, which states the query's number, the
// process of each worker of each worker set and the stage files in dependency order, and one
// JSON file per stage and worker, which states the stage's plan as the plan API takes it.
// stages_from_description.py writes them from a plan stated by hand, and
// test/cpp/starrocks/stages_from_fragments.py from the fragments a StarRocks frontend planned.
//
// A stage file:
//
//   { "set": "join", "worker": 2, "root": NODE,
//     "terminal": { "kind": "exchange_sink", "exchange": 3, "mode": "hash", "keys": [0],
//                   "target_set": "final" } }       or { "kind": "output", "name": "result" }
//
// A stage has no name: one that ends in the sink of exchange k is S<k>. An exchange source
// states the exchange as its sink does:
//
//   { "op": "exchange_source", "exchange": 3, "columns": [...], "sender_set": "join",
//     "mode": "hash", "keys": [0], "target_set": "final" }
//
// "keys" is stated for a hash only.
// A runtime filter of a scan states "wait": "build" or "never", as without one.

#pragma once

#include "plan/lower_instance_plan.hpp"
#include "yyjson.hpp"

#include <sirius/plan/plan.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::test::stage_files {

using namespace duckdb_yyjson;  // NOLINT

[[noreturn]] inline void fail(const std::string& what)
{
  throw std::runtime_error("stage file: " + what);
}

/// The value of a plan API call, or its error as an exception.
template <typename Result>
auto ok(Result&& result)
{
  if (!result.has_value()) { fail(result.error().message); }
  return std::move(*result);
}

inline yyjson_val* member(yyjson_val* object, const char* key)
{
  auto* value = yyjson_obj_get(object, key);
  if (value == nullptr) { fail(std::string("missing field '") + key + "'"); }
  return value;
}

inline std::string text(yyjson_val* object, const char* key)
{
  auto* value = member(object, key);
  if (!yyjson_is_str(value)) { fail(std::string("field '") + key + "' is not a string"); }
  return {yyjson_get_str(value), yyjson_get_len(value)};
}

inline std::uint64_t number(yyjson_val* object, const char* key)
{
  auto* value = member(object, key);
  if (!yyjson_is_int(value)) { fail(std::string("field '") + key + "' is not an integer"); }
  return yyjson_get_uint(value);
}

inline std::vector<yyjson_val*> list(yyjson_val* object, const char* key)
{
  auto* array = member(object, key);
  if (!yyjson_is_arr(array)) { fail(std::string("field '") + key + "' is not a list"); }
  std::vector<yyjson_val*> elements;
  std::size_t index;
  std::size_t count;
  yyjson_val* element;
  yyjson_arr_foreach(array, index, count, element) { elements.push_back(element); }
  return elements;
}

inline std::vector<std::size_t> positions(yyjson_val* object, const char* key)
{
  std::vector<std::size_t> values;
  for (auto* element : list(object, key)) {
    values.push_back(yyjson_get_uint(element));
  }
  return values;
}

struct document {
  yyjson_doc* doc;
  explicit document(const std::filesystem::path& path)
    : doc(yyjson_read_file(path.c_str(), 0, nullptr, nullptr))
  {
    if (doc == nullptr) { fail("cannot read " + path.string()); }
  }
  ~document() { yyjson_doc_free(doc); }
  document(const document&)            = delete;
  document& operator=(const document&) = delete;
  [[nodiscard]] yyjson_val* root() const { return yyjson_doc_get_root(doc); }
};

inline sirius::DataType type_of(const std::string& name)
{
  if (name == "int64") { return sirius::DataType::int64; }
  if (name == "int32") { return sirius::DataType::int32; }
  if (name == "float64") { return sirius::DataType::float64; }
  if (name == "date32") { return sirius::DataType::date32; }
  if (name == "string") { return sirius::DataType::string; }
  if (name == "bool") { return sirius::DataType::boolean; }
  fail("unknown type '" + name + "'");
}

inline sirius::Schema schema_of(yyjson_val* node)
{
  std::vector<sirius::Field> fields;
  for (auto* column : list(node, "columns")) {
    fields.push_back({text(column, "name"),
                      type_of(text(column, "type")),
                      yyjson_get_bool(member(column, "nullable"))});
  }
  return ok(sirius::Schema::create(fields));
}

inline sirius::Expression expression(yyjson_val* e, const sirius::PlanNode& input)
{
  using sirius::Comparison;
  using sirius::Expression;
  auto const kind = text(e, "e");
  if (kind == "col") { return ok(input.column(number(e, "index"))); }
  if (kind == "lit") {
    auto const type = text(e, "type");
    auto* value     = member(e, "value");
    if (type == "int64") { return ok(Expression::literal_int64(yyjson_get_sint(value))); }
    if (type == "int32") {
      return ok(Expression::literal_int32(static_cast<std::int32_t>(yyjson_get_sint(value))));
    }
    if (type == "float64") { return ok(Expression::literal_float64(yyjson_get_num(value))); }
    if (type == "date32") {
      return ok(Expression::literal_date32(static_cast<std::int32_t>(yyjson_get_sint(value))));
    }
    if (type == "string") {
      return ok(Expression::literal_string({yyjson_get_str(value), yyjson_get_len(value)}));
    }
    if (type == "bool") { return ok(Expression::literal_boolean(yyjson_get_bool(value))); }
    fail("unknown literal type '" + type + "'");
  }
  if (kind == "null") { return ok(Expression::literal_null(type_of(text(e, "type")))); }
  if (kind == "case") {
    return ok(expression(member(e, "when"), input)
                .case_(expression(member(e, "then"), input), expression(member(e, "else"), input)));
  }
  if (kind == "like") { return ok(expression(member(e, "input"), input).like(text(e, "pattern"))); }
  if (kind == "is_not_null") { return ok(expression(member(e, "input"), input).is_not_null()); }
  if (kind == "is_null") { return ok(expression(member(e, "input"), input).is_null()); }
  if (kind == "not") { return ok(expression(member(e, "input"), input).not_()); }
  if (kind == "year") { return ok(expression(member(e, "input"), input).year()); }
  if (kind == "cast") {
    return ok(expression(member(e, "input"), input).cast(type_of(text(e, "type"))));
  }
  if (kind == "substring") {
    return ok(expression(member(e, "input"), input)
                .substring(static_cast<std::int32_t>(number(e, "start")),
                           static_cast<std::int32_t>(number(e, "length"))));
  }
  auto const left  = expression(member(e, "l"), input);
  auto const right = expression(member(e, "r"), input);
  if (kind == "and") { return ok(left.and_(right)); }
  if (kind == "or") { return ok(left.or_(right)); }
  auto const op = text(e, "op");
  if (kind == "cmp") {
    static const std::map<std::string, Comparison> comparisons{{"eq", Comparison::equal},
                                                               {"ne", Comparison::not_equal},
                                                               {"lt", Comparison::less},
                                                               {"le", Comparison::less_equal},
                                                               {"gt", Comparison::greater},
                                                               {"ge", Comparison::greater_equal}};
    return ok(left.compare(comparisons.at(op), right));
  }
  if (kind == "arith") {
    if (op == "add") { return ok(left.add(right)); }
    if (op == "sub") { return ok(left.sub(right)); }
    if (op == "mul") { return ok(left.mul(right)); }
    if (op == "div") { return ok(left.div(right)); }
  }
  fail("unknown expression '" + kind + "'");
}

/// The runtime filters of a scan or a join, whose @p column is "column" or "key"; none where
/// the node has no "runtime_filters". A filter's "scope" is "stage", as without one.
/// A scan's filter states its "wait": "never", as without one, or "build"; a join's states none.
inline std::vector<sirius::RuntimeFilter> runtime_filters(yyjson_val* n, const char* column)
{
  std::vector<sirius::RuntimeFilter> filters;
  if (yyjson_obj_get(n, "runtime_filters") == nullptr) { return filters; }
  for (auto* filter : list(n, "runtime_filters")) {
    if (yyjson_obj_get(filter, "scope") != nullptr) {
      auto const stated = text(filter, "scope");
      if (stated == "query") {
        fail("a runtime filter of \"scope\": \"query\" is not supported");
      } else if (stated != "stage") {
        fail("unknown runtime filter scope '" + stated + "'");
      }
    }
    auto wait = sirius::FilterWait::never;
    if (yyjson_obj_get(filter, "wait") != nullptr) {
      auto const stated = text(filter, "wait");
      if (stated == "build") {
        wait = sirius::FilterWait::build;
      } else if (stated != "never") {
        fail("unknown runtime filter wait '" + stated + "'");
      }
    }
    filters.push_back(
      {static_cast<std::uint32_t>(number(filter, "id")), number(filter, column), wait});
  }
  return filters;
}

using worker_sets = std::map<std::string, sirius::WorkerSet>;

/// The exchange that @p n states, an exchange sink's terminal or an exchange source: its "mode",
/// the "keys" of a hash and its "target_set".
inline sirius::Exchange exchange_of(yyjson_val* n, const worker_sets& sets)
{
  using sirius::Exchange;
  auto const& targets = sets.at(text(n, "target_set"));
  auto const mode     = text(n, "mode");
  if (mode == "gather") { return Exchange::gather(targets); }
  if (mode == "broadcast") { return Exchange::broadcast(targets); }
  if (mode == "hash") { return Exchange::hash(positions(n, "keys"), targets); }
  fail("unknown exchange mode '" + mode + "'");
}

inline sirius::PlanNode node(yyjson_val* n, const worker_sets& sets)
{
  using namespace sirius;
  auto const op = text(n, "op");
  if (op == "scan") {
    std::vector<ScanSplit> splits;
    for (auto* split : list(n, "splits")) {
      splits.push_back({text(split, "path"), number(split, "offset"), number(split, "length")});
    }
    auto const scan = ok(PlanNode::scan_parquet_splits(
      text(n, "table"), splits, schema_of(n), runtime_filters(n, "column")));
    if (yyjson_obj_get(n, "predicate") != nullptr) {
      fail("a scan's \"predicate\" is not supported");
    }
    return scan;
  }
  if (op == "exchange_source") {
    auto* shared = yyjson_obj_get(n, "shared");
    if (shared != nullptr && yyjson_get_bool(shared)) {
      fail("an exchange source that states \"shared\" is not supported");
    }
    auto const exchange = exchange_of(n, sets);
    return ok(PlanNode::exchange_source(static_cast<std::uint32_t>(number(n, "exchange")),
                                        schema_of(n),
                                        exchange,
                                        sets.at(text(n, "sender_set"))));
  }
  if (op == "join") {
    auto const probe      = node(member(n, "probe"), sets);
    auto const build      = node(member(n, "build"), sets);
    auto const probe_keys = positions(n, "probe_keys");
    auto const build_keys = positions(n, "build_keys");
    if (text(n, "type") == "count") { fail("a join of \"type\": \"count\" is not supported"); }
    static const std::map<std::string, JoinType> types{
      {"inner", JoinType::inner},
      {"left_semi", JoinType::left_semi},
      {"left", JoinType::left},
      {"right_semi", JoinType::right_semi},
      {"right_anti", JoinType::right_anti},
      {"null_aware_left_anti", JoinType::null_aware_left_anti},
      {"right", JoinType::right}};
    auto const type = types.find(text(n, "type"));
    if (type == types.end()) { fail("unknown join type '" + text(n, "type") + "'"); }
    if (yyjson_obj_get(n, "filter_merge") != nullptr) {
      fail("a join's \"filter_merge\" is not supported");
    }
    auto const filters = runtime_filters(n, "key");
    return ok(probe.hash_join(build, type->second, probe_keys, build_keys, {.filters = filters}));
  }
  if (op == "nested_loop_join") {
    return ok(node(member(n, "probe"), sets).nested_loop_join(node(member(n, "build"), sets)));
  }
  auto const input = node(member(n, "input"), sets);
  if (op == "filter") { return ok(input.filter(expression(member(n, "predicate"), input))); }
  if (op == "project") {
    std::vector<NamedExpression> columns;
    for (auto* column : list(n, "columns")) {
      columns.push_back({text(column, "name"), expression(member(column, "expr"), input)});
    }
    return ok(input.project(columns));
  }
  if (op == "aggregate") {
    std::vector<Measure> measures;
    for (auto* measure : list(n, "measures")) {
      auto const fn = text(measure, "fn");
      auto function = fn == "sum"     ? AggregateFunction::sum
                      : fn == "avg"   ? AggregateFunction::avg
                      : fn == "min"   ? AggregateFunction::min
                      : fn == "max"   ? AggregateFunction::max
                      : fn == "count" ? AggregateFunction::count
                      : fn == "count_star"
                        ? AggregateFunction::count_star
                        : (fail("unknown aggregate '" + fn + "'"), AggregateFunction::sum);
      measures.push_back({function, number(measure, "column"), text(measure, "name")});
    }
    static const std::map<std::string, AggregatePhase> phases{{"partial", AggregatePhase::partial},
                                                              {"final", AggregatePhase::final},
                                                              {"single", AggregatePhase::single}};
    auto const phase = phases.at(text(n, "phase"));
    auto const keys  = positions(n, "keys");
    auto const rows  = ok(input.aggregate(phase, keys, measures));
    if (yyjson_obj_get(n, "having") != nullptr) {
      fail("an aggregate's \"having\" is not supported");
    }
    return rows;
  }
  if (op == "sort" || op == "top_n") {
    std::vector<SortKey> keys;
    for (auto* key : list(n, "keys")) {
      keys.push_back({number(key, "column"),
                      yyjson_get_bool(member(key, "desc")),
                      yyjson_get_bool(member(key, "nulls_first"))});
    }
    return ok(op == "sort" ? input.sort(keys) : input.top_n(number(n, "limit"), keys));
  }
  fail("unknown node '" + op + "'");
}

/// One stage file as an instance plan.
inline sirius::Plan stage_plan(const std::filesystem::path& path, const worker_sets& sets)
{
  using namespace sirius;
  document file(path);
  auto* stage         = file.root();
  auto const body     = node(member(stage, "root"), sets);
  auto* terminal      = member(stage, "terminal");
  auto const kind     = text(terminal, "kind");
  auto const instance = sets.at(text(stage, "set")).at(number(stage, "worker"));
  if (kind == "output") {
    return ok(Plan::create_instance(instance, ok(body.output(text(terminal, "name")))));
  }
  if (kind != "exchange_sink") { fail("unknown terminal '" + kind + "'"); }
  return ok(Plan::create_instance(
    instance,
    ok(body.exchange_sink(static_cast<std::uint32_t>(number(terminal, "exchange")),
                          exchange_of(terminal, sets)))));
}

/// The worker sets of query.json, and in @p bindings the process of each worker of each set.
inline worker_sets worker_sets_of(yyjson_val* query_json, sirius::plan::instance_bindings& bindings)
{
  worker_sets sets;
  auto* set_list = member(query_json, "worker_sets");
  std::size_t index;
  std::size_t count;
  yyjson_val* name;
  yyjson_val* members;
  yyjson_obj_foreach(set_list, index, count, name, members)
  {
    std::string const set_name{yyjson_get_str(name), yyjson_get_len(name)};
    auto& ranks = bindings.worker_ranks[set_name];
    std::size_t at;
    std::size_t size;
    yyjson_val* cn;
    yyjson_arr_foreach(members, at, size, cn)
    {
      ranks.push_back(static_cast<sirius::exchange::worker_t>(yyjson_get_uint(cn)));
    }
    sets.emplace(set_name, ok(sirius::WorkerSet::create(set_name, ranks.size())));
  }
  return sets;
}

}  // namespace sirius::test::stage_files
