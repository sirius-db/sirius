// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// The rows that lowered plans return, against values worked out by hand from the rows of small
// Parquet files: what the plan API states about an expression or a measure is what the engine
// computes.

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_workers.hpp"
#include "exec/streaming_fragment.hpp"
#include "plan/prepare.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::exec::streaming_fragment;
using sirius::plan::execution_bindings;
using sirius::plan::prepare;
using sirius::plan::prepared;
using sirius::plan::unsupported;
using sirius::test::exchange_utils::loopback_workers;

namespace {

using rows = std::vector<std::vector<std::string>>;

/// One engine, with a connection for the fragments and one that writes the test's files.
struct engine {
  duckdb::Connection con;
  duckdb::Connection writer;

  engine() : con(connection()), writer(connection())
  {
    REQUIRE_FALSE(writer.Query("SET gpu_execution = false")->HasError());
  }

  static duckdb::Connection connection()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    return sirius::test::g_integration_env->make_connection();
  }
};

/// A Parquet file of the rows of a query, written by DuckDB and removed with this object.
struct parquet_file {
  std::string path;

  parquet_file(engine& one, const std::string& name, const std::string& select)
    : path((std::filesystem::temp_directory_path() /
            ("sirius_plan_values_" + std::to_string(::getpid()) + "_" + name + ".parquet"))
             .string())
  {
    auto const written =
      one.writer.Query("COPY (" + select + ") TO '" + path + "' (FORMAT parquet)");
    REQUIRE_FALSE(written->HasError());
  }
  parquet_file(const parquet_file&)            = delete;
  parquet_file& operator=(const parquet_file&) = delete;
  ~parquet_file() { std::filesystem::remove(path); }
};

sirius::Relation scan_of(const parquet_file& file, std::span<const sirius::Field> fields)
{
  return sirius::Relation::scan_parquet(file.path, sirius::Schema::create(fields).value()).value();
}

sirius::Plan plan_of(const sirius::Terminal& root) { return sirius::Plan::from_root(root).value(); }
sirius::Plan plan_of(const sirius::Relation& root)
{
  return plan_of(root.output("result").value());
}

/// What prepare() makes of the plan of @p root, which has no port.
std::variant<prepared, unsupported> lowered(const sirius::Relation& root)
{
  auto const plan          = plan_of(root);
  const sirius_plan* one[] = {plan.c_plan()};
  return prepare(one, execution_bindings{});
}

/// The rows of @p result, each as its values' text.
rows rows_of(duckdb::QueryResult& result)
{
  rows values;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      auto& texts = values.emplace_back();
      for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
        texts.push_back(chunk.GetValue(column, row).ToString());
      }
    }
  }
  return values;
}

/// The result of the plan of @p root, which has no port, on @p one.
/// @throws what the run of its fragment throws.
duckdb::unique_ptr<duckdb::QueryResult> result_of(engine& one, const sirius::Relation& root)
{
  auto plan = lowered(root);
  if (auto const* refused = std::get_if<unsupported>(&plan)) {
    FAIL(refused->node << ": " << refused->reason);
  }
  duckdb::unique_ptr<duckdb::QueryResult> result;
  one.con.BeginTransaction();
  try {
    streaming_fragment fragment(*one.con.context, std::move(std::get<prepared>(plan).spec));
    fragment.build();
    fragment.run();
    result = fragment.take_result();
  } catch (...) {
    one.con.Rollback();
    throw;
  }
  one.con.Rollback();
  REQUIRE_FALSE(result->HasError());
  return result;
}

/// The DuckDB types of a result whose columns are those of @p schema.
duckdb::vector<duckdb::LogicalType> types_of(const sirius::Schema& schema)
{
  duckdb::vector<duckdb::LogicalType> types;
  for (std::size_t i = 0; i < schema.size(); ++i) {
    switch (schema.field(i).value().type) {
      case sirius::DataType::boolean: types.push_back(duckdb::LogicalType::BOOLEAN); break;
      case sirius::DataType::int32: types.push_back(duckdb::LogicalType::INTEGER); break;
      case sirius::DataType::int64: types.push_back(duckdb::LogicalType::BIGINT); break;
      case sirius::DataType::float32: types.push_back(duckdb::LogicalType::FLOAT); break;
      case sirius::DataType::float64: types.push_back(duckdb::LogicalType::DOUBLE); break;
      case sirius::DataType::string: types.push_back(duckdb::LogicalType::VARCHAR); break;
      case sirius::DataType::date32: types.push_back(duckdb::LogicalType::DATE); break;
    }
  }
  return types;
}

/// The rows of the plan of @p root, in columns of the types that its schema states.
rows run(engine& one, const sirius::Relation& root)
{
  auto const result = result_of(one, root);
  CHECK(result->GetTypes() == types_of(root.schema()));
  return rows_of(*result);
}

/// The `id` values, in order, of the rows of @p input that pass @p predicate over its columns.
/// `id` is the first column of @p input.
rows ids_where(engine& one, const sirius::Relation& input, const sirius::Expression& predicate)
{
  auto const kept              = input.filter(predicate).value();
  sirius::NamedExpression id[] = {{"id", kept.column(0).value()}};
  sirius::SortKey in_order[]   = {{0}};
  return run(one, kept.project(id).value().sort(in_order).value());
}

rows ids(std::initializer_list<int> values)
{
  rows result;
  for (auto const value : values) {
    result.push_back({std::to_string(value)});
  }
  return result;
}

/// Runs @p body under each expression strategy of the engine: a plan states one result for an
/// expression, whichever of them computes it.
template <typename Body>
void under_each_strategy(engine& one, Body&& body)
{
  for (const char* strategy : {"nvrtc_jit", "ast_jit", "ast_interpret", "materialize"}) {
    INFO("expression_evaluator_strategy = " << strategy);
    REQUIRE_FALSE(
      one.con.Query(std::string("SET expression_evaluator_strategy = '") + strategy + "'")
        ->HasError());
    body();
  }
}

std::string sql_of(std::optional<bool> value)
{
  return !value ? "NULL" : *value ? "true" : "false";
}

// The rows that the measure tests aggregate. Key 1 has a NULL in every measured column, and its
// Int32 values add up past the largest Int32.
const char* const measured_rows[] = {"(1, true, 2000000000, 10, 1.5, 'pear', DATE '2024-03-01')",
                                     "(1, false, 2000000000, 20, 2.5, 'apple', DATE '2023-01-15')",
                                     "(1, NULL, NULL, NULL, NULL, NULL, NULL)",
                                     "(2, true, -5, 7, -1.0, 'fig', DATE '2025-12-31')",
                                     "(2, true, 6, 8, 0.25, 'Zebra', DATE '1969-12-31')",
                                     "(2, true, 2, 9, 3.75, 'kiwi', DATE '2000-02-29')"};

const sirius::Field measured_fields[] = {{"k", sirius::DataType::int64, true},
                                         {"b", sirius::DataType::boolean, true},
                                         {"i", sirius::DataType::int32, true},
                                         {"l", sirius::DataType::int64, true},
                                         {"d", sirius::DataType::float64, true},
                                         {"s", sirius::DataType::string, true},
                                         {"t", sirius::DataType::date32, true},
                                         {"f", sirius::DataType::float32, true}};

/// The query of the rows of measured_rows[] at @p positions, in the types of measured_fields[].
std::string measured_select(std::initializer_list<int> positions)
{
  std::string values;
  for (auto const position : positions) {
    values += (values.empty() ? "" : ", ") + std::string(measured_rows[position]);
  }
  return "SELECT k::BIGINT AS k, b::BOOLEAN AS b, i::INTEGER AS i, l::BIGINT AS l, d::DOUBLE AS "
         "d, s::VARCHAR AS s, t::DATE AS t, (CASE WHEN k = 1 AND l = 10 THEN 16777216.0 "
         "WHEN k = 1 AND l = 20 THEN 1.0 WHEN k = 2 AND l = 7 THEN -16777216.0 "
         "ELSE d END)::FLOAT AS f FROM (VALUES " +
         values + ") AS r(k, b, i, l, d, s, t)";
}

/// A measure over a column of measured_rows[], and its value for key 1, for key 2 and over all
/// the rows. A count of rows reads no column.
struct measured {
  sirius::AggregateFunction function;
  std::size_t column;
  const char* of_key_1;
  const char* of_key_2;
  const char* of_all;
};

using F = sirius::AggregateFunction;
// Strings order by their bytes, so 'Zebra' is before 'apple'.
const measured measures[] = {{F::count_star, 0, "3", "3", "6"},
                             {F::count, 1, "2", "3", "5"},
                             {F::count, 2, "2", "3", "5"},
                             {F::count, 3, "2", "3", "5"},
                             {F::count, 4, "2", "3", "5"},
                             {F::count, 5, "2", "3", "5"},
                             {F::count, 6, "2", "3", "5"},
                             {F::min, 1, "false", "true", "false"},
                             {F::min, 2, "2000000000", "-5", "-5"},
                             {F::min, 3, "10", "7", "7"},
                             {F::min, 4, "1.5", "-1.0", "-1.0"},
                             {F::min, 5, "apple", "Zebra", "Zebra"},
                             {F::min, 6, "2023-01-15", "1969-12-31", "1969-12-31"},
                             {F::max, 1, "true", "true", "true"},
                             {F::max, 2, "2000000000", "6", "2000000000"},
                             {F::max, 3, "20", "9", "20"},
                             {F::max, 4, "2.5", "3.75", "3.75"},
                             {F::max, 5, "pear", "kiwi", "pear"},
                             {F::max, 6, "2024-03-01", "2025-12-31", "2025-12-31"},
                             {F::sum, 2, "4000000000", "3", "4000000003"},
                             {F::sum, 3, "30", "24", "54"},
                             {F::sum, 4, "4.0", "3.0", "7.0"},
                             {F::avg, 2, "2000000000.0", "1.0", "800000000.6"},
                             {F::avg, 3, "15.0", "8.0", "10.8"},
                             {F::avg, 4, "2.0", "1.0", "1.4"},
                             {F::count, 7, "2", "3", "5"},
                             {F::min, 7, "1.0", "-16777216.0", "-16777216.0"},
                             {F::max, 7, "16777216.0", "3.75", "16777216.0"},
                             {F::sum, 7, "16777217.0", "-16777212.0", "5.0"},
                             {F::avg, 7, "8388608.5", "-5592404.0", "1.0"}};

/// The port of edge 3 with two senders: hashed on the first column, or a single partition.
sirius::Port two_senders(bool keyed)
{
  return keyed ? sirius::Port{3,
                              sirius::PartitionScheme::hash,
                              sirius::HashFunction::murmur3,
                              {0},
                              1,
                              2}
               : sirius::Port{3, sirius::PartitionScheme::single, std::nullopt, {}, 1, 2};
}

/// The rows of the plan of @p reader on the last of three loopback ranks, where it reads edge 3
/// after the first two ranks ran the plans of @p first and @p second, which send on it.
/// @throws what the run of a fragment throws.
rows merged(engine& one,
            const sirius::Terminal& first,
            const sirius::Terminal& second,
            const sirius::Relation& reader,
            const std::string& id)
{
  auto const context =
    one.con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  loopback_workers ranks(
    3, *context->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0));
  auto const spec_of = [&](const auto& root, sirius::exchange::worker_t rank) {
    auto const plan          = plan_of(root);
    const sirius_plan* one[] = {plan.c_plan()};
    auto result = prepare(one, execution_bindings{{{3, {2}}}, ranks.all[rank].service, id});
    if (auto const* refused = std::get_if<unsupported>(&result)) {
      FAIL(refused->node << ": " << refused->reason);
    }
    return std::move(std::get<prepared>(result).spec);
  };
  duckdb::unique_ptr<duckdb::QueryResult> result;
  one.con.BeginTransaction();
  try {
    auto read_spec   = spec_of(reader, 2);
    auto const query = read_spec.edges->query;
    streaming_fragment merging(*one.con.context, std::move(read_spec));
    merging.build();
    for (auto const* sender : {&first, &second}) {
      streaming_fragment sending(*one.con.context, spec_of(*sender, sender == &first ? 0 : 1));
      sending.build();
      sending.run();
    }
    // A lost row or end fails the test after a minute instead of hanging it.
    auto run = std::async(std::launch::async, [&] { merging.run(); });
    if (run.wait_for(std::chrono::minutes{1}) != std::future_status::ready) {
      ranks.all[2].service->abort(query, "the test's fragment waited a minute for its senders");
    }
    run.get();
    result = merging.take_result();
  } catch (...) {
    one.con.Rollback();
    throw;
  }
  one.con.Rollback();
  REQUIRE_FALSE(result->HasError());
  CHECK(result->GetTypes() == types_of(reader.schema()));
  return rows_of(*result);
}

}  // namespace

TEST_CASE("an AND and an OR of three operands follow SQL's three-valued logic",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  // Every combination of true, false and NULL in three columns, numbered from 1.
  const std::optional<bool> states[] = {true, false, std::nullopt};
  std::string values;
  rows expected;
  rows all_true;
  rows any_true;
  int id = 0;
  for (auto const a : states) {
    for (auto const b : states) {
      for (auto const c : states) {
        ++id;
        values += (id == 1 ? "(" : ", (") + std::to_string(id) + ", " + sql_of(a) + ", " +
                  sql_of(b) + ", " + sql_of(c) + ")";
        // AND is false where an operand is false, else NULL where one is NULL, else true; OR is
        // true where an operand is true, else NULL where one is NULL, else false.
        auto const one_false = a == false || b == false || c == false;
        auto const one_true  = a == true || b == true || c == true;
        auto const one_null  = !a || !b || !c;
        auto const all       = one_false ? "false" : one_null ? "NULL" : "true";
        auto const any       = one_true ? "true" : one_null ? "NULL" : "false";
        expected.push_back({std::to_string(id), all, any});
        if (all == std::string("true")) { all_true.push_back({std::to_string(id)}); }
        if (any == std::string("true")) { any_true.push_back({std::to_string(id)}); }
      }
    }
  }
  parquet_file const flags(one,
                           "logic",
                           "SELECT id::BIGINT AS id, a::BOOLEAN AS a, b::BOOLEAN AS b, c::BOOLEAN "
                           "AS c FROM (VALUES " +
                             values + ") AS t(id, a, b, c)");
  Field fields[]              = {{"id", DataType::int64, true},
                                 {"a", DataType::boolean, true},
                                 {"b", DataType::boolean, true},
                                 {"c", DataType::boolean, true}};
  auto const scan             = scan_of(flags, fields);
  const Expression operands[] = {
    scan.column(1).value(), scan.column(2).value(), scan.column(3).value()};
  auto const all            = Expression::and_(operands).value();
  auto const any            = Expression::or_(operands).value();
  NamedExpression columns[] = {{"id", scan.column(0).value()}, {"all", all}, {"any", any}};
  SortKey in_order[]        = {{0}};
  under_each_strategy(one, [&] {
    CHECK(run(one, scan.project(columns).value().sort(in_order).value()) == expected);
    // A filter keeps the rows whose predicate is true, and drops those where it is NULL.
    CHECK(ids_where(one, scan, all) == all_true);
    CHECK(ids_where(one, scan, any) == any_true);
  });
  REQUIRE(all_true == ids({1}));
  REQUIRE(any_true.size() == 19);
}

TEST_CASE("a CASE takes the value of its first branch whose condition is true",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  parquet_file const numbers(
    one, "case", "SELECT * FROM (VALUES (1::BIGINT), (5), (10), (NULL)) AS t(x)");
  Field fields[]   = {{"x", DataType::int64, true}};
  auto const scan  = scan_of(numbers, fields);
  auto const x     = scan.column(0).value();
  auto const below = [&](std::int64_t bound) {
    return x.compare(Comparison::less, Expression::literal_int64(bound).value()).value();
  };
  // 1 is below both bounds and takes the first branch. A NULL condition chooses no branch.
  const CaseBranch branches[] = {{below(3), Expression::literal_int64(100).value()},
                                 {below(7), Expression::literal_int64(200).value()}};
  auto const chosen = Expression::case_(branches, Expression::literal_int64(300).value()).value();
  // A branch can give NULL, and a column.
  const CaseBranch with_null[] = {{below(3), Expression::literal_null(DataType::int64).value()},
                                  {below(7), x}};
  auto const nulled = Expression::case_(with_null, Expression::literal_int64(300).value()).value();
  NamedExpression columns[] = {{"x", x}, {"chosen", chosen}, {"nulled", nulled}};
  under_each_strategy(one, [&] {
    CHECK(
      run(one, scan.project(columns).value()) ==
      rows{{"1", "100", "NULL"}, {"5", "200", "5"}, {"10", "300", "300"}, {"NULL", "300", "300"}});
  });
}

TEST_CASE("a cast converts as the plan API states, whichever expression strategy runs it",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  // 9007199254740993 is 2^53 + 1, which no Float64 holds. The Float64 values are halves, which
  // round to the even integer, and values on either side of a half.
  parquet_file const numbers(
    one,
    "casts",
    "SELECT id::INTEGER AS id, i::INTEGER AS i, l::BIGINT AS l, f::DOUBLE AS f FROM (VALUES (1, "
    "1, 9007199254740993, 0.5), (2, -2147483648, -3, 1.5), (3, 2147483647, 9223372036854775807, "
    "2.5), (4, NULL, NULL, -0.5), (5, 0, 0, -1.5), (6, 7, 7, 3.5), (7, 7, 7, -2.5), (8, 7, 7, "
    "2.4), (9, 7, 7, 2.6), (10, 7, 7, -2.6), (11, 7, 7, NULL), (12, 7, 7, 1073741823.5)) AS "
    "t(id, i, l, f)");
  Field fields[]     = {{"id", DataType::int32, true},
                        {"i", DataType::int32, true},
                        {"l", DataType::int64, true},
                        {"f", DataType::float64, true}};
  auto const scan    = scan_of(numbers, fields);
  auto const id      = scan.column(0).value();
  auto const i       = scan.column(1).value();
  auto const l       = scan.column(2).value();
  auto const f       = scan.column(3).value();
  auto const i_to_l  = i.cast(DataType::int64).value();
  auto const i_to_f  = i.cast(DataType::float64).value();
  auto const l_to_f  = l.cast(DataType::float64).value();
  auto const f_to_i  = f.cast(DataType::int32).value();
  auto const two     = Expression::literal_int64(2).value();
  auto const half    = Expression::literal_float64(0.5).value();
  SortKey in_order[] = {{0}};

  NamedExpression alone[] = {
    {"id", id}, {"i_to_l", i_to_l}, {"i_to_f", i_to_f}, {"l_to_f", l_to_f}, {"f_to_i", f_to_i}};
  // The same casts as operands, where a strategy can compute a cast and its operation as one.
  NamedExpression inside[] = {{"id", id},
                              {"i_to_l", i_to_l.add(two).value()},
                              {"i_to_f", i_to_f.add(half).value()},
                              {"l_to_f", l_to_f.add(half).value()},
                              {"f_to_i", f_to_i.cast(DataType::int64).value().add(two).value()}};
  under_each_strategy(one, [&] {
    CHECK(run(one, scan.project(alone).value().sort(in_order).value()) ==
          rows{{"1", "1", "1.0", "9007199254740992.0", "0"},
               {"2", "-2147483648", "-2147483648.0", "-3.0", "2"},
               {"3", "2147483647", "2147483647.0", "9.223372036854776e+18", "2"},
               {"4", "NULL", "NULL", "NULL", "0"},
               {"5", "0", "0.0", "0.0", "-2"},
               {"6", "7", "7.0", "7.0", "4"},
               {"7", "7", "7.0", "7.0", "-2"},
               {"8", "7", "7.0", "7.0", "2"},
               {"9", "7", "7.0", "7.0", "3"},
               {"10", "7", "7.0", "7.0", "-3"},
               {"11", "7", "7.0", "7.0", "NULL"},
               {"12", "7", "7.0", "7.0", "1073741824"}});
    CHECK(run(one, scan.project(inside).value().sort(in_order).value()) ==
          rows{{"1", "3", "1.5", "9007199254740992.0", "2"},
               {"2", "-2147483646", "-2147483647.5", "-2.5", "4"},
               {"3", "2147483649", "2147483647.5", "9.223372036854776e+18", "4"},
               {"4", "NULL", "NULL", "NULL", "2"},
               {"5", "2", "0.5", "0.5", "0"},
               {"6", "9", "7.5", "7.5", "6"},
               {"7", "9", "7.5", "7.5", "0"},
               {"8", "9", "7.5", "7.5", "4"},
               {"9", "9", "7.5", "7.5", "5"},
               {"10", "9", "7.5", "7.5", "-1"},
               {"11", "9", "7.5", "7.5", "NULL"},
               {"12", "9", "7.5", "7.5", "1073741826"}});
    // 1.5, 2.5 and 2.4 are the values that round to 2.
    CHECK(
      ids_where(one,
                scan,
                f_to_i.compare(Comparison::equal, Expression::literal_int32(2).value()).value()) ==
      ids({2, 3, 8}));
  });

  // Float64-to-Int64 uses the same checked, ties-to-even cast under every strategy,
  // including nested expressions that previously had inconsistent rounding.
  auto const f_to_l   = f.cast(DataType::int64).value();
  auto const is_two   = f_to_l.compare(Comparison::equal, two).value();
  auto const is_seven = l.compare(Comparison::equal, Expression::literal_int64(7).value()).value();
  const Expression both[]         = {is_seven, is_two};
  const CaseBranch on_condition[] = {{is_two, two}};
  const CaseBranch on_value[]     = {{is_seven, f_to_l}};
  const CaseBranch on_seven[]     = {{is_seven, two}};
  const NamedExpression holders[] = {
    {"left operand", f_to_l.add(two).value()},
    {"right operand", two.add(f_to_l).value()},
    {"operand of an AND", Expression::and_(both).value()},
    {"condition of a CASE", Expression::case_(on_condition, two).value()},
    {"value of a CASE", Expression::case_(on_value, two).value()},
    {"otherwise of a CASE", Expression::case_(on_seven, f_to_l).value()},
    {"input of a cast", f_to_l.cast(DataType::float64).value()},
    {"input of a NULL test", f_to_l.is_null().value()}};
  const char* sql[] = {"CAST(f AS BIGINT) + 2::BIGINT",
                       "2::BIGINT + CAST(f AS BIGINT)",
                       "(l = 7::BIGINT) AND (CAST(f AS BIGINT) = 2::BIGINT)",
                       "CASE WHEN CAST(f AS BIGINT) = 2::BIGINT THEN 2::BIGINT ELSE 2::BIGINT END",
                       "CASE WHEN l = 7::BIGINT THEN CAST(f AS BIGINT) ELSE 2::BIGINT END",
                       "CASE WHEN l = 7::BIGINT THEN 2::BIGINT ELSE CAST(f AS BIGINT) END",
                       "CAST(CAST(f AS BIGINT) AS DOUBLE)",
                       "CAST(f AS BIGINT) IS NULL"};
  for (std::size_t h = 0; h < std::size(holders); ++h) {
    INFO("the cast is the " << holders[h].name);
    NamedExpression columns[] = {{"id", id}, {"held", holders[h].expression}};
    auto expected = one.writer.Query("SELECT id, " + std::string(sql[h]) + " FROM read_parquet('" +
                                     numbers.path + "') ORDER BY id");
    REQUIRE_FALSE(expected->HasError());
    auto const values = rows_of(*expected);
    under_each_strategy(one, [&] {
      CHECK(run(one, scan.project(columns).value().sort(in_order).value()) == values);
    });
  }
  under_each_strategy(one, [&] { CHECK(ids_where(one, scan, is_two) == ids({2, 3, 8})); });

  // All distinct pairs of the five numeric types are supported by the current builder.

  const Expression of_each_type[] = {Expression::literal_boolean(true).value(),
                                     Expression::literal_int32(1).value(),
                                     Expression::literal_int64(1).value(),
                                     Expression::literal_float64(1.0).value(),
                                     Expression::literal_float32(1.0f).value(),
                                     Expression::literal_string("1").value(),
                                     Expression::literal_date32(1).value()};
  int accepted                    = 0;
  for (auto const& from : of_each_type) {
    for (auto const to : {DataType::boolean,
                          DataType::int32,
                          DataType::int64,
                          DataType::float64,
                          DataType::float32,
                          DataType::string,
                          DataType::date32}) {
      accepted += from.cast(to).has_value();
    }
  }
  CHECK(accepted == 20);
}

TEST_CASE("a Float64 comparison puts NaN above every other value and -0.0 beside 0.0",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  parquet_file const numbers(
    one,
    "nan",
    "SELECT id::INTEGER AS id, x, y FROM (VALUES (1, 'nan'::DOUBLE, 'inf'::DOUBLE), (2, 1.0, "
    "'nan'::DOUBLE), (3, 'inf'::DOUBLE, 'inf'::DOUBLE), (4, '-inf'::DOUBLE, '-inf'::DOUBLE), (5, "
    "'-0.0'::DOUBLE, 0.0), (6, 0.0, 1.0), (7, NULL, 1.0), (8, 2.5, NULL), (9, -('nan'::DOUBLE), "
    "'nan'::DOUBLE)) AS t(id, x, y)");
  Field fields[] = {
    {"id", DataType::int32, true}, {"x", DataType::float64, true}, {"y", DataType::float64, true}};
  auto const scan    = scan_of(numbers, fields);
  auto const x       = scan.column(1).value();
  auto const y       = scan.column(2).value();
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  constexpr auto inf = std::numeric_limits<double>::infinity();
  struct comparison {
    Comparison operation;
    double literal;
    rows kept;
  };
  // The NULL of row 7 passes no comparison. Rows 1 and 9 hold NaN, with either sign bit.
  const comparison comparisons[] = {{Comparison::equal, nan, ids({1, 9})},
                                    {Comparison::not_equal, nan, ids({2, 3, 4, 5, 6, 8})},
                                    {Comparison::less, nan, ids({2, 3, 4, 5, 6, 8})},
                                    {Comparison::less_equal, nan, ids({1, 2, 3, 4, 5, 6, 8, 9})},
                                    {Comparison::greater, nan, ids({})},
                                    {Comparison::greater_equal, nan, ids({1, 9})},
                                    {Comparison::greater, inf, ids({1, 9})},
                                    {Comparison::greater_equal, inf, ids({1, 3, 9})},
                                    {Comparison::equal, inf, ids({3})},
                                    {Comparison::less, inf, ids({2, 4, 5, 6, 8})},
                                    {Comparison::less, -inf, ids({})},
                                    {Comparison::less_equal, -inf, ids({4})},
                                    {Comparison::greater, 1.0, ids({1, 3, 8, 9})},
                                    {Comparison::equal, 0.0, ids({5, 6})},
                                    {Comparison::equal, -0.0, ids({5, 6})},
                                    {Comparison::less, 0.0, ids({4})},
                                    {Comparison::greater, -0.0, ids({1, 2, 3, 8, 9})}};
  auto const second              = scan
                        .filter(scan.column(0)
                                  .value()
                                  .compare(Comparison::equal, Expression::literal_int32(2).value())
                                  .value())
                        .value();
  NamedExpression literals[] = {{"inf", Expression::literal_float64(inf).value()},
                                {"minus_inf", Expression::literal_float64(-inf).value()},
                                {"nan", Expression::literal_float64(nan).value()}};
  under_each_strategy(one, [&] {
    for (auto const& compared : comparisons) {
      INFO("comparison " << static_cast<int>(compared.operation) << " with " << compared.literal);
      CHECK(ids_where(
              one,
              scan,
              x.compare(compared.operation, Expression::literal_float64(compared.literal).value())
                .value()) == compared.kept);
    }
    // Two columns compare as a column and a literal do: in rows 9, 1 and 2 a NaN is equal to
    // the NaN, above the infinity and above 1.0 beside it.
    CHECK(ids_where(one, scan, x.compare(Comparison::equal, y).value()) == ids({3, 4, 5, 9}));
    CHECK(ids_where(one, scan, x.compare(Comparison::greater, y).value()) == ids({1}));
    CHECK(ids_where(one, scan, x.compare(Comparison::less, y).value()) == ids({2, 6}));
    // A literal that is not finite is a value like any other.
    CHECK(run(one, second.project(literals).value()) == rows{{"inf", "-inf", "nan"}});
  });
}

TEST_CASE("a measure gives its value over each input type that the builder accepts",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  parquet_file const whole(one, "measured", measured_select({0, 1, 2, 3, 4, 5}));
  auto const scan = scan_of(whole, measured_fields);
  // The first file holds two values of each key, so its sum of the Int32 column is past Int32,
  // and the second the NULLs of key 1 and one value of key 2: a final aggregate that counted
  // the states of a key, or averaged them, would give other values.
  parquet_file const part_a(one, "measured_a", measured_select({0, 1, 3, 4}));
  parquet_file const part_b(one, "measured_b", measured_select({2, 5}));
  std::size_t key[]  = {0};
  SortKey in_order[] = {{0}};
  for (auto const function : {F::count_star, F::count, F::min, F::max, F::sum, F::avg}) {
    for (std::size_t column = 1; column < std::size(measured_fields); ++column) {
      if (function == F::count_star && column > 1) { continue; }
      INFO("function " << static_cast<int>(function) << " of column "
                       << measured_fields[column].name);
      Measure measure[]   = {{function, column, "m"}};
      auto const expected = std::ranges::find_if(measures, [&](const measured& known) {
        return known.function == function && (function == F::count_star || known.column == column);
      });
      if (!scan.aggregate(AggregatePhase::single, {}, measure)) {
        // The builder defines no sum and no average of a column that is not a number.
        CHECK(expected == std::end(measures));
        continue;
      }
      // A measure that the builder accepts has a value here: none is left to the engine untested.
      REQUIRE(expected != std::end(measures));
      for (bool const keyed : {true, false}) {
        INFO((keyed ? "by key" : "without keys"));
        auto const keys =
          keyed ? std::span<const std::size_t>(key) : std::span<const std::size_t>();
        auto const values = keyed ? rows{{"1", expected->of_key_1}, {"2", expected->of_key_2}}
                                  : rows{{expected->of_all}};
        auto const sorted = [&](const Relation& node) {
          return keyed ? node.sort(in_order).value() : node;
        };
        CHECK(run(one, sorted(scan.aggregate(AggregatePhase::single, keys, measure).value())) ==
              values);

        // The same measure as a partial aggregate on two ranks and a final one on a third.
        auto const partial = [&](const parquet_file& part) {
          return scan_of(part, measured_fields)
            .aggregate(AggregatePhase::partial, keys, measure)
            .value();
        };
        auto const sent  = two_senders(keyed);
        auto read        = sent;
        read.states      = {function == F::count_star
                              ? AggregateState{function}
                              : AggregateState{function, measured_fields[column].type}};
        Measure merge[]  = {{function, keys.size(), "m"}};
        auto const final = Relation::exchange_source(partial(part_a).schema(), read, 0)
                             .value()
                             .aggregate(AggregatePhase::final, keys, merge)
                             .value();
        CHECK(merged(one,
                     partial(part_a).exchange_sink(sent).value(),
                     partial(part_b).exchange_sink(sent).value(),
                     sorted(final),
                     "measure " + std::to_string(static_cast<int>(function)) + " " +
                       std::to_string(column) + (keyed ? " by key" : "")) == values);
      }
    }
  }
}

TEST_CASE("a sum of Int64 values that does not fit in Int64 fails its plan", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  // 4611686018427387904 is 2^62. Three of them are past the largest Int64, 2^63 - 1.
  const std::string big = "4611686018427387904";
  parquet_file const wide(one,
                          "wide",
                          "SELECT k::BIGINT AS k, v::BIGINT AS v FROM (VALUES (1, " + big +
                            "), (1, " + big + "), (1, " + big + "), (2, 5)) AS t(k, v)");
  Field fields[]     = {{"k", DataType::int64, true}, {"v", DataType::int64, true}};
  std::size_t key[]  = {0};
  SortKey in_order[] = {{0}};
  Measure sum[]      = {{F::sum, 1, "total"}};
  Measure avg[]      = {{F::avg, 1, "mean"}};
  auto const scan    = scan_of(wide, fields);
  // Key 1 is 2^62 after it was 2^63.
  parquet_file const cancelling(one,
                                "cancelling",
                                "SELECT k::BIGINT AS k, v::BIGINT AS v FROM (VALUES (1, " + big +
                                  "), (1, " + big + "), (1, -" + big + "), (2, 5)) AS t(k, v)");
  auto const fitting = scan_of(cancelling, fields);
  // The cast that returns a sum as the Int64 its plan states is an expression.
  under_each_strategy(one, [&] {
    // The plan fails: it returns neither a wrapped nor a saturated sum. The cast's error is
    // worded by the strategy that runs it.
    CHECK_THROWS_WITH(run(one, scan.aggregate(AggregatePhase::single, {}, sum).value()),
                      ContainsSubstring("out of range") || ContainsSubstring("Overflow"));
    CHECK_THROWS_WITH(run(one, scan.aggregate(AggregatePhase::single, key, sum).value()),
                      ContainsSubstring("out of range") || ContainsSubstring("Overflow"));
    // The average of the same values is a Float64, which holds it.
    CHECK(run(one, scan.aggregate(AggregatePhase::single, {}, avg).value()) ==
          rows{{"3.458764513820541e+18"}});
    CHECK(
      run(one, scan.aggregate(AggregatePhase::single, key, avg).value().sort(in_order).value()) ==
      rows{{"1", "4.611686018427388e+18"}, {"2", "5.0"}});

    // Values that add up past Int64 on the way and whose sum fits are added up right.
    CHECK(run(one, fitting.aggregate(AggregatePhase::single, {}, sum).value()) ==
          rows{{"4611686018427387909"}});
    CHECK(run(one,
              fitting.aggregate(AggregatePhase::single, key, sum).value().sort(in_order).value()) ==
          rows{{"1", big}, {"2", "5"}});
  });

  // Across two phases too: the partial sum of key 1 on the first rank passes Int64 on the way
  // to 2^62, and the final sum of the two ranks is 7.
  parquet_file const rest(one,
                          "cancelling_rest",
                          "SELECT k::BIGINT AS k, v::BIGINT AS v FROM (VALUES (1, -" + big +
                            "), (1, 7), (2, 6)) AS t(k, v)");
  for (bool const keyed : {true, false}) {
    auto const keys    = keyed ? std::span<const std::size_t>(key) : std::span<const std::size_t>();
    auto const partial = [&](const parquet_file& part) {
      return scan_of(part, fields).aggregate(AggregatePhase::partial, keys, sum).value();
    };
    auto const sent  = two_senders(keyed);
    auto read        = sent;
    read.states      = {{F::sum, DataType::int64}};
    Measure merge[]  = {{F::sum, keys.size(), "total"}};
    auto const final = Relation::exchange_source(partial(cancelling).schema(), read, 0)
                         .value()
                         .aggregate(AggregatePhase::final, keys, merge)
                         .value();
    CHECK(merged(one,
                 partial(cancelling).exchange_sink(sent).value(),
                 partial(rest).exchange_sink(sent).value(),
                 keyed ? final.sort(in_order).value() : final,
                 keyed ? "cancelling by key" : "cancelling") ==
          (keyed ? rows{{"1", "7"}, {"2", "11"}} : rows{{"18"}}));
  }
}

TEST_CASE(
  "an aggregate without keys gives one row over an input of no rows, and one with keys "
  "gives none",
  "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  parquet_file const some(
    one,
    "some_rows",
    "SELECT k::BIGINT AS k, l::BIGINT AS l, d::DOUBLE AS d, s::VARCHAR AS s "
    "FROM (VALUES (1, 10, 1.5, 'pear'), (2, 20, 2.5, 'fig')) AS t(k, l, d, s)");
  Field fields[]     = {{"k", DataType::int64, true},
                        {"l", DataType::int64, true},
                        {"d", DataType::float64, true},
                        {"s", DataType::string, true}};
  Measure measures[] = {{F::count_star, 0, "rows"},
                        {F::count, 1, "values"},
                        {F::sum, 1, "sum_l"},
                        {F::sum, 2, "sum_d"},
                        {F::min, 1, "least"},
                        {F::max, 2, "most"},
                        {F::avg, 2, "mean"},
                        {F::min, 3, "first"}};
  std::size_t key[]  = {0};
  auto const scan    = scan_of(some, fields);
  // A filter that no row passes hands on the batch it read, without its rows.
  auto const filtered = scan
                          .filter(scan.column(1)
                                    .value()
                                    .compare(Comparison::less, Expression::literal_int64(0).value())
                                    .value())
                          .value();
  // A split owns the row groups that start in its range, and none starts in the last byte of
  // the file, so this scan reads nothing.
  ScanSplit last_byte[] = {{some.path, std::filesystem::file_size(some.path) - 1, 1}};
  auto const unread =
    Relation::scan_parquet_splits("some", last_byte, Schema::create(fields).value()).value();
  for (auto const* input : {&filtered, &unread}) {
    INFO((input == &filtered ? "a filter that no row passes" : "a split without a row group"));
    REQUIRE(run(one, *input).empty());
    // Both counts are 0 and every other measure is NULL.
    CHECK(run(one, input->aggregate(AggregatePhase::single, {}, measures).value()) ==
          rows{{"0", "0", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"}});
    CHECK(run(one, input->aggregate(AggregatePhase::single, key, measures).value()).empty());
  }
  // The same aggregate over the two rows, so the row above is not what any input gives.
  CHECK(run(one, scan.aggregate(AggregatePhase::single, {}, measures).value()) ==
        rows{{"2", "2", "30", "4.0", "10", "2.5", "2.0", "fig"}});
}
