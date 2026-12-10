// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// The rows that lowered plans return, against values worked out by hand from the rows of small
// Parquet files: what the plan API states about an expression or a measure is what the engine
// computes.

#include "exec/streaming_fragment.hpp"
#include "plan/prepare.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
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

sirius::PlanNode scan_of(const parquet_file& file, std::span<const sirius::Field> fields)
{
  return sirius::PlanNode::scan_parquet(file.path, sirius::Schema::create(fields).value()).value();
}

/// What prepare() makes of the plan of @p root, which has no port.
std::variant<prepared, unsupported> lowered(const sirius::PlanNode& root)
{
  auto const plan          = sirius::Plan::from_root(root).value();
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
duckdb::unique_ptr<duckdb::QueryResult> result_of(engine& one, const sirius::PlanNode& root)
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
      case sirius::DataType::float64: types.push_back(duckdb::LogicalType::DOUBLE); break;
      case sirius::DataType::string: types.push_back(duckdb::LogicalType::VARCHAR); break;
      case sirius::DataType::date32: types.push_back(duckdb::LogicalType::DATE); break;
    }
  }
  return types;
}

/// The rows of the plan of @p root, in columns of the types that its schema states.
rows run(engine& one, const sirius::PlanNode& root)
{
  auto const result = result_of(one, root);
  CHECK(result->GetTypes() == types_of(root.schema()));
  return rows_of(*result);
}

/// The `id` values, in order, of the rows of @p input that pass @p predicate over its columns.
/// `id` is the first column of @p input.
rows ids_where(engine& one, const sirius::PlanNode& input, const sirius::Expression& predicate)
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

  // The engine's strategies do not round a Float64 to an Int64 alike, so no plan with that cast
  // is run, wherever an expression holds it.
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
  for (auto const& holder : holders) {
    INFO("the cast is the " << holder.name);
    NamedExpression column[] = {{"held", holder.expression}};
    auto const projected     = lowered(scan.project(column).value());
    REQUIRE(std::holds_alternative<unsupported>(projected));
    CHECK(std::get<unsupported>(projected).node == "Project");
    CHECK_THAT(std::get<unsupported>(projected).reason,
               ContainsSubstring("it casts a Float64 to an Int64"));
  }
  auto const filtered = lowered(scan.filter(is_two).value());
  REQUIRE(std::holds_alternative<unsupported>(filtered));
  CHECK(std::get<unsupported>(filtered).node == "Filter");
  CHECK_THAT(std::get<unsupported>(filtered).reason,
             ContainsSubstring("it casts a Float64 to an Int64"));

  // The builder accepts the five casts above and no other. A sixth has to be run or refused
  // here before this count changes.
  const Expression of_each_type[] = {Expression::literal_boolean(true).value(),
                                     Expression::literal_int32(1).value(),
                                     Expression::literal_int64(1).value(),
                                     Expression::literal_float64(1.0).value(),
                                     Expression::literal_string("1").value(),
                                     Expression::literal_date32(1).value()};
  int accepted                    = 0;
  for (auto const& from : of_each_type) {
    for (auto const to : {DataType::boolean,
                          DataType::int32,
                          DataType::int64,
                          DataType::float64,
                          DataType::string,
                          DataType::date32}) {
      accepted += from.cast(to).has_value();
    }
  }
  CHECK(accepted == 5);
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
