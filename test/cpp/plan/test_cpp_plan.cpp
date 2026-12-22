// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_test_macros.hpp>
#include <sirius-c/plan/plan.h>
#include <sirius/plan/plan.hpp>

#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace {
template <class T>
concept can_be_plan_root = requires(const T& node) { sirius::Plan::from_root(node); };

static_assert(can_be_plan_root<sirius::Terminal>);
static_assert(!can_be_plan_root<sirius::Relation>);
sirius::Plan build_plan()
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}};
  auto schema    = Schema::create(fields).value();
  auto scan      = Relation::scan_parquet("missing.parquet", schema).value();
  auto id        = scan.column(0).value();
  auto ten       = Expression::literal_int64(10).value();
  auto predicate = id.compare(Comparison::greater, ten).value();
  REQUIRE(predicate.type() == DataType::boolean);
  REQUIRE(predicate.nullable());
  return Plan::from_root(scan.filter(predicate)->output("result").value()).value();
}

template <class T, class... Args>
auto c_handle(void (*release)(T*) noexcept, auto create, Args... args)
{
  T* out = nullptr;
  REQUIRE(create(args..., &out, nullptr) == SIRIUS_SUCCESS);
  return std::unique_ptr<T, decltype(release)>(out, release);
}

std::string c_plan_description()
{
  const sirius_field field = {"id", 2, SIRIUS_TYPE_INT64, 1};
  auto schema              = c_handle(sirius_schema_release, sirius_schema_create, &field, 1);
  constexpr std::string_view path = "missing.parquet";
  auto scan                       = c_handle(
    sirius_plan_node_release, sirius_plan_scan_parquet, path.data(), path.size(), schema.get());
  auto id        = c_handle(sirius_expression_release, sirius_expression_column, scan.get(), 0);
  auto ten       = c_handle(sirius_expression_release, sirius_expression_literal_int64, 10);
  auto predicate = c_handle(sirius_expression_release,
                            sirius_expression_compare,
                            id.get(),
                            SIRIUS_COMPARISON_GREATER,
                            ten.get());
  auto filtered =
    c_handle(sirius_plan_node_release, sirius_plan_filter, scan.get(), predicate.get());
  auto output = c_handle(sirius_plan_node_release, sirius_plan_output, filtered.get(), "result", 6);
  auto plan   = c_handle(sirius_plan_release, sirius_plan_from_root, output.get());
  return sirius_plan_describe(plan.get());
}

// The output columns of a node, a `?` after one that admits nulls.
std::string columns_of(const sirius::PlanNode& node)
{
  auto schema = node.schema();
  std::string text;
  for (std::size_t i = 0; i < schema.size(); ++i) {
    auto field = schema.field(i).value();
    text += (i ? " " : "") + field.name + (field.nullable ? "?" : "");
  }
  return text;
}
std::string columns_of(const sirius::Relation& relation) { return columns_of(relation.node()); }

// Exercise the current terminal-only Plan API while comparing the relation's own tree text.
std::string describe_relation(const sirius::Relation& relation)
{
  auto text = sirius::Plan::from_root(relation.output("result").value()).value().describe().value();
  const auto start   = text.find("Output(name=\"result\")\n");
  const auto body    = start + std::string("Output(name=\"result\")\n").size();
  std::string result = text.substr(0, start);
  std::size_t pos    = body;
  bool first         = true;
  while (pos < text.size()) {
    auto end = text.find('\n', pos);
    if (end == std::string::npos) end = text.size();
    auto line = text.substr(pos, end - pos);
    if (first && line.starts_with("└─ "))
      line.erase(0, std::string("└─ ").size());
    else if (line.starts_with("   "))
      line.erase(0, 3);
    result += line + '\n';
    first = false;
    pos   = end + 1;
  }
  return result;
}
}  // namespace

TEST_CASE("A C++ plan and its inspected handles own their inputs", "[cpp_plan]")
{
  using namespace sirius;
  auto description = build_plan().describe();
  REQUIRE(description.has_value());
  CHECK(*description == c_plan_description());
  auto terminal = build_plan().root();
  CHECK(terminal.kind() == PlanNodeKind::output);
  CHECK_FALSE(Relation::from_node(terminal));
  auto root  = terminal.input().value();
  auto input = root.input().value();
  REQUIRE(root.kind() == PlanNodeKind::filter);
  root = input;
  REQUIRE(root.kind() == PlanNodeKind::parquet_scan);
  CHECK_FALSE(root.input().has_value());
  auto schema = build_plan().root().schema();
  REQUIRE(schema.size() == 1);
  auto field = schema.field(0).value();
  CHECK(field.name == "id");
  CHECK(field.type == DataType::int64);
  CHECK(field.nullable);
}

TEST_CASE("C++ plan construction propagates invalid argument diagnostics", "[cpp_plan]")
{
  using namespace sirius;
  auto scan  = Relation::from_node(*build_plan().root().input()->input()).value();
  auto other = Relation::scan_parquet("other.parquet", scan.schema()).value();
  const auto result =
    other.filter(scan.column(0)
                   .value()
                   .compare(Comparison::greater, Expression::literal_int64(10).value())
                   .value());
  REQUIRE_FALSE(result.has_value());
  CHECK(result.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(result.error().message.empty());
  CHECK_FALSE(scan.schema().field(1).has_value());
  CHECK(scan.filter(Expression::literal_boolean(true).value()).has_value());
}

TEST_CASE("C++ calls build a builtin function by name and refuse an unknown name", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[] = {{"type", DataType::string, true}, {"ordered", DataType::date32, false}};
  auto schema    = Schema::create(fields).value();
  auto scan      = Relation::scan_parquet("missing.parquet", schema).value();

  const Expression like[] = {scan.column(0).value(), Expression::literal_string("PROMO%").value()};
  auto promo              = Expression::call("like", like).value();
  CHECK(promo.type() == DataType::boolean);
  CHECK(promo.nullable());
  const Expression year[] = {scan.column(1).value()};
  auto order_year         = Expression::call("year", year).value();
  CHECK(order_year.type() == DataType::int64);
  CHECK_FALSE(order_year.nullable());
  const Expression substring[] = {scan.column(0).value(),
                                  Expression::literal_int32(1).value(),
                                  Expression::literal_int32(2).value()};
  auto prefix                  = Expression::call("substring", substring).value();
  CHECK(prefix.type() == DataType::string);
  CHECK(prefix.nullable());
  auto description =
    Plan::from_root(scan.filter(promo)->output("result").value()).value().describe().value();
  CHECK(description.starts_with(
    "e1 = $0\ne0 = e1 LIKE \"PROMO%\"\nOutput(name=\"result\")\n  Filter(e0)\n"));

  auto unknown = Expression::call("upper", year);
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().code == ErrorCode::invalid_argument);
  CHECK(unknown.error().message.contains("upper"));
  auto too_few = Expression::call("like", year);
  REQUIRE_FALSE(too_few.has_value());
  CHECK(too_few.error().code == ErrorCode::invalid_argument);
  CHECK(too_few.error().message.contains("Like"));
}

TEST_CASE("C++ expressions wrap the C constructors with their types and description", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[] = {{"count", DataType::int64, true},
                    {"width", DataType::float64, false},
                    {"units", DataType::int32, false},
                    {"open", DataType::boolean, false},
                    {"late", DataType::boolean, true}};
  auto schema    = Schema::create(fields).value();
  auto scan      = Relation::scan_parquet("missing.parquet", schema).value();
  auto count     = scan.column(0).value();
  auto width     = scan.column(1).value();
  auto units     = scan.column(2).value();
  auto open      = scan.column(3).value();
  auto late      = scan.column(4).value();
  auto typed     = [](const std::expected<Expression, Error>& expression) {
    REQUIRE(expression.has_value());
    return std::pair{expression->type(), expression->nullable()};
  };

  auto zero = Expression::literal_int64(0).value();
  auto one  = Expression::literal_int64(1).value();
  auto two  = Expression::literal_int64(2).value();
  auto half = Expression::literal_float64(0.5).value();
  CHECK(typed(Expression::literal_int32(5)) == std::pair{DataType::int32, false});
  CHECK(typed(half) == std::pair{DataType::float64, false});
  CHECK(typed(Expression::literal_float64(std::numeric_limits<double>::quiet_NaN())) ==
        std::pair{DataType::float64, false});
  CHECK(typed(Expression::literal_date32(8766)) == std::pair{DataType::date32, false});
  CHECK(typed(Expression::literal_string("MAIL")) == std::pair{DataType::string, false});
  auto none = Expression::literal_null(DataType::int64).value();
  CHECK(typed(none) == std::pair{DataType::int64, true});

  CHECK(typed(count.add(one)) == std::pair{DataType::int64, true});
  CHECK(typed(count.sub(one)) == std::pair{DataType::int64, true});
  CHECK(typed(width.mul(half)) == std::pair{DataType::float64, false});
  CHECK(typed(width.div(half)) == std::pair{DataType::float64, false});
  CHECK(typed(count.is_null()) == std::pair{DataType::boolean, false});
  CHECK(typed(count.is_not_null()) == std::pair{DataType::boolean, false});
  CHECK(typed(late.not_()) == std::pair{DataType::boolean, true});
  CHECK(typed(units.cast(DataType::float64)) == std::pair{DataType::float64, false});
  CHECK(typed(width.cast(DataType::int32)) == std::pair{DataType::int32, false});
  CHECK(typed(open.and_(late)) == std::pair{DataType::boolean, true});
  CHECK(typed(open.or_(open)) == std::pair{DataType::boolean, false});
  CHECK(typed(open.case_(one, none)) == std::pair{DataType::int64, true});

  const CaseBranch branches[]  = {{open, two}, {late, one}};
  auto chosen                  = Expression::case_(branches, zero).value();
  auto shifted                 = chosen.add(units.cast(DataType::int64).value()).value();
  auto positive                = shifted.compare(Comparison::greater, zero).value();
  const Expression conjuncts[] = {positive, open, count.is_not_null().value()};
  auto all                     = Expression::and_(conjuncts).value();
  const Expression disjuncts[] = {late, open, positive};
  CHECK(typed(Expression::or_(disjuncts)) == std::pair{DataType::boolean, true});
  auto description =
    Plan::from_root(scan.filter(all)->output("result").value()).value().describe().value();
  CHECK(
    description.starts_with("e4 = $3\n"
                            "e5 = 2\n"
                            "e6 = $4\n"
                            "e7 = 1\n"
                            "e8 = 0\n"
                            "e3 = CASE WHEN e4 THEN e5 WHEN e6 THEN e7 ELSE e8 END\n"
                            "e10 = $2\n"
                            "e9 = CAST(e10 AS Int64)\n"
                            "e2 = e3 + e9\n"
                            "e1 = e2 > e8\n"
                            "e12 = $0\n"
                            "e11 = e12 IS NOT NULL\n"
                            "e0 = e1 AND e4 AND e11\n"
                            "Output(name=\"result\")\n  Filter(e0)\n"));

  auto mixed = count.add(width);
  REQUIRE_FALSE(mixed.has_value());
  CHECK(mixed.error().code == ErrorCode::invalid_argument);
  CHECK(mixed.error().message == "Arithmetic operand types differ");
  auto alone = Expression::and_(std::span<const Expression>(conjuncts, 1));
  REQUIRE_FALSE(alone.has_value());
  CHECK(alone.error().code == ErrorCode::invalid_argument);
  CHECK(alone.error().message == "Logical operation takes at least 2 operands");
  auto no_branch = Expression::case_(std::span<const CaseBranch>(), zero);
  REQUIRE_FALSE(no_branch.has_value());
  CHECK(no_branch.error().code == ErrorCode::invalid_argument);
  CHECK(no_branch.error().message == "Case takes at least 1 branch");
  auto text_cast = count.cast(DataType::string);
  REQUIRE_FALSE(text_cast.has_value());
  CHECK(text_cast.error().message == "No cast from Int64 to String");
}

TEST_CASE("C++ Parquet scans accept S3 locations and reject unsupported URIs", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[]   = {{"id", DataType::int64, true}};
  auto schema      = Schema::create(fields).value();
  auto scan        = Relation::scan_parquet("S3://probe-bucket/data.parquet", schema).value();
  auto description = Plan::from_root(scan.output("result").value()).value().describe().value();
  CHECK(description.contains("s3://<redacted>"));
  CHECK_FALSE(description.contains("probe-bucket"));
  CHECK_FALSE(description.contains("data.parquet"));

  auto invalid = Relation::scan_parquet("https://probe-bucket/data.parquet", schema);
  REQUIRE_FALSE(invalid.has_value());
  CHECK(invalid.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(invalid.error().message.contains("probe-bucket"));
}

TEST_CASE("A sole owning C++ schema survives self-assignment", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[]     = {{"id", DataType::int64, true}};
  auto schema        = Schema::create(fields).value();
  const Schema& same = schema;
  schema             = same;
  CHECK(schema.field(0).value().name == "id");
}

TEST_CASE("C++ Float32 literals and the additional casts preserve result types", "[cpp_plan]")
{
  using namespace sirius;
  auto value = Expression::literal_float32(0.1f).value();
  CHECK(value.type() == DataType::float32);
  CHECK_FALSE(value.nullable());
  auto wide = value.cast(DataType::float64).value();
  CHECK(wide.type() == DataType::float64);
  CHECK(wide.cast(DataType::float32)->type() == DataType::float32);
  CHECK(Expression::literal_int64(1)->cast(DataType::int32)->type() == DataType::int32);
  CHECK(Expression::literal_boolean(true)->cast(DataType::float32)->type() == DataType::float32);
  CHECK(value.cast(DataType::boolean)->type() == DataType::boolean);
}

namespace {
std::string describe_literal(const sirius::Expression& literal)
{
  using namespace sirius;
  const Field fields[] = {{"id", DataType::int64, false}};
  auto schema          = Schema::create(fields).value();
  auto scan            = Relation::scan_parquet("unused.parquet", schema).value();
  auto predicate       = literal.compare(Comparison::equal, literal).value();
  return Plan::from_root(scan.filter(predicate)->output("result").value())
    .value()
    .describe()
    .value();
}
}  // namespace

TEST_CASE("C++ optional literals distinguish NULL from zero, false and empty text", "[cpp_plan]")
{
  using namespace sirius;
  auto check = [](std::expected<Expression, Error> expression,
                  DataType type,
                  bool nullable,
                  std::string_view text) {
    REQUIRE(expression.has_value());
    CHECK(expression->type() == type);
    CHECK(expression->nullable() == nullable);
    CHECK(describe_literal(*expression).starts_with("e1 = " + std::string(text) + "\n"));
  };

  check(Expression::literal_int64(std::optional<std::int64_t>{0}), DataType::int64, false, "0");
  check(
    Expression::literal_int64(std::optional<std::int64_t>{}), DataType::int64, true, "NULL Int64");
  check(Expression::literal_int64(std::nullopt), DataType::int64, true, "NULL Int64");
  check(
    Expression::literal_int32(std::optional<std::int32_t>{0}), DataType::int32, false, "int32 0");
  check(
    Expression::literal_int32(std::optional<std::int32_t>{}), DataType::int32, true, "NULL Int32");
  check(Expression::literal_int32(std::nullopt), DataType::int32, true, "NULL Int32");
  check(Expression::literal_boolean(std::optional<bool>{false}), DataType::boolean, false, "false");
  check(
    Expression::literal_boolean(std::optional<bool>{}), DataType::boolean, true, "NULL Boolean");
  check(Expression::literal_boolean(std::nullopt), DataType::boolean, true, "NULL Boolean");
  check(
    Expression::literal_float32(std::optional<float>{0.0f}), DataType::float32, false, "float32 0");
  check(
    Expression::literal_float32(std::optional<float>{}), DataType::float32, true, "NULL Float32");
  check(Expression::literal_float32(std::nullopt), DataType::float32, true, "NULL Float32");
  check(
    Expression::literal_float64(std::optional<double>{0.0}), DataType::float64, false, "float64 0");
  check(
    Expression::literal_float64(std::optional<double>{}), DataType::float64, true, "NULL Float64");
  check(Expression::literal_float64(std::nullopt), DataType::float64, true, "NULL Float64");
  check(Expression::literal_date32(std::optional<std::int32_t>{0}),
        DataType::date32,
        false,
        "date32 '1970-01-01'");
  check(Expression::literal_date32(std::optional<std::int32_t>{}),
        DataType::date32,
        true,
        "NULL Date32");
  check(Expression::literal_date32(std::nullopt), DataType::date32, true, "NULL Date32");
  check(
    Expression::literal_string(std::optional<std::string>{""}), DataType::string, false, "\"\"");
  check(Expression::literal_string(std::optional<std::string_view>{""}),
        DataType::string,
        false,
        "\"\"");
  check(Expression::literal_string(std::optional<std::string>{}),
        DataType::string,
        true,
        "NULL String");
  check(Expression::literal_string(std::optional<std::string_view>{}),
        DataType::string,
        true,
        "NULL String");
  check(Expression::literal_string(std::nullopt), DataType::string, true, "NULL String");
  // Runtime-selected NULL construction remains available for every type.
  for (auto type : {DataType::boolean,
                    DataType::int32,
                    DataType::int64,
                    DataType::float32,
                    DataType::float64,
                    DataType::date32,
                    DataType::string}) {
    auto expression = Expression::literal_null(type);
    REQUIRE(expression);
    CHECK(expression->type() == type);
    CHECK(expression->nullable());
  }
}

TEST_CASE("C++ optional strings own their text and retain native validation", "[cpp_plan]")
{
  using namespace sirius;
  auto owned       = Expression::literal_string(std::optional<std::string>{"MAIL"}).value();
  std::string text = "SHIP";
  const std::optional<std::string_view> view{text};
  auto copied = Expression::literal_string(view).value();
  text.assign("changed");
  CHECK(describe_literal(owned).starts_with("e1 = \"MAIL\"\n"));
  CHECK(describe_literal(copied).starts_with("e1 = \"SHIP\"\n"));

  // These existing call shapes must remain unambiguous after adding optional overloads.
  CHECK(Expression::literal_string("MAIL")->type() == DataType::string);
  CHECK(Expression::literal_string(std::string{"MAIL"})->type() == DataType::string);
  CHECK(Expression::literal_string(std::string_view{"MAIL"})->type() == DataType::string);
  for (const std::string bad : {std::string("a\0b", 3), std::string("\xff", 1)}) {
    const auto plain    = Expression::literal_string(bad);
    const auto owning   = Expression::literal_string(std::optional<std::string>{bad});
    const auto borrowed = Expression::literal_string(std::optional<std::string_view>{bad});
    REQUIRE_FALSE(plain);
    REQUIRE_FALSE(owning);
    REQUIRE_FALSE(borrowed);
    CHECK(owning.error().code == ErrorCode::invalid_argument);
    CHECK(owning.error().message == plain.error().message);
    CHECK(borrowed.error().message == plain.error().message);
  }
}

TEST_CASE("A C++ project node over a file scan names the columns its expressions compute",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}, {"price", DataType::float64, false}};
  auto scan  = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  auto price = scan.column(1).value();
  NamedExpression columns[] = {{"id", scan.column(0).value()},
                               {"doubled", price.add(price).value()},
                               {"one", Expression::literal_int32(1).value()}};
  auto projected            = scan.project(columns).value();
  CHECK(projected.node().kind() == PlanNodeKind::project);
  CHECK(Relation::from_node(projected.node()).has_value());
  CHECK(projected.node().input().value().kind() == PlanNodeKind::parquet_scan);
  // A column has its expression's type and nullability.
  CHECK(columns_of(projected) == "id? doubled one");
  CHECK(projected.node().schema().field(1).value().type == DataType::float64);
  CHECK(projected.node().schema().field(2).value().type == DataType::int32);
  CHECK(Plan::from_root(projected.output("result").value()).value().describe().value() ==
        "e0 = $0\n"
        "e2 = $1\n"
        "e1 = e2 + e2\n"
        "e3 = int32 1\n"
        "Output(name=\"result\")\n"
        "└─ Project [id := e0, doubled := e1, one := e3]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"doubled\": Float64, \"one\": Int32\n");

  // The expressions belong to the projected node, and a name is in the output one time.
  auto of_input = projected.project(columns);
  REQUIRE_FALSE(of_input.has_value());
  CHECK(of_input.error().code == ErrorCode::invalid_argument);
  CHECK(of_input.error().message == "Output expression belongs to another input scope");
  NamedExpression twice[] = {{"a", price}, {"a", price}};
  CHECK(scan.project(twice).error().message == "Duplicate output column name");
  NamedExpression unnamed[] = {{"", price}};
  CHECK_FALSE(scan.project(unnamed).has_value());
  CHECK_FALSE(scan.project({}).has_value());
}

TEST_CASE("A C++ aggregate over a file scan states its keys and measures as columns",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"flag", DataType::string, false},
                    {"price", DataType::float64, false},
                    {"units", DataType::int64, true}};
  auto scan = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::sum, 1, "total"},
                        {AggregateFunction::avg, 1, "mean"},
                        {AggregateFunction::count, 2, "sold"}};

  // The key as the scan declares it, a sum and an average that a group without a value leaves
  // NULL, and a count that is never NULL.
  auto grouped = scan.aggregate(AggregatePhase::single, keys, measures).value();
  CHECK(grouped.node().kind() == PlanNodeKind::aggregate);
  CHECK(Relation::from_node(grouped.node()).has_value());
  CHECK(grouped.node().input().value().kind() == PlanNodeKind::parquet_scan);
  CHECK(columns_of(grouped) == "flag total? mean? sold");
  CHECK(grouped.node().schema().field(2).value().type == DataType::float64);
  CHECK(grouped.node().schema().field(3).value().type == DataType::int64);
  CHECK(Plan::from_root(grouped.output("result").value()).value().describe().value() ==
        "Output(name=\"result\")\n"
        "└─ Aggregate single keys=[flag] measures=[total := sum(price), mean := avg(price), "
        "sold := count(units)]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String, \"total\": Float64?, \"mean\": Float64?, \"sold\": Int64\n");
  CHECK(columns_of(scan.aggregate(AggregatePhase::single, {}, measures).value()) ==
        "total? mean? sold");

  auto refused = [](const std::expected<Relation, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  Measure of_string[]   = {{AggregateFunction::sum, 0, "s"}};
  Measure of_int64[]    = {{AggregateFunction::avg, 2, "a"}};
  Measure like_a_key[]  = {{AggregateFunction::count_star, 0, "flag"}};
  std::size_t twice[]   = {0, 0};
  std::size_t outside[] = {3};
  refused(scan.aggregate(AggregatePhase::single, keys, of_string), "Sum column is not a number");
  // An average of an Int64 is a Float64.
  CHECK(scan.aggregate(AggregatePhase::single, keys, of_int64)
          .value()
          .node()
          .schema()
          .field(1)
          .value()
          .type == DataType::float64);
  refused(scan.aggregate(AggregatePhase::single, keys, like_a_key), "Duplicate output column name");
  refused(scan.aggregate(AggregatePhase::single, twice, measures), "Duplicate key column");
  refused(scan.aggregate(AggregatePhase::single, outside, measures), "Key column is out of range");
  refused(scan.aggregate(AggregatePhase::single, {}, {}), "Expected at least one key or measure");
  refused(scan.aggregate(static_cast<AggregatePhase>(0), keys, measures),
          "Unknown aggregate phase");
}

TEST_CASE("A C++ sort and a top-N over a file scan keep the schema and state their keys",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}, {"price", DataType::float64, false}};
  auto scan = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  SortKey order[] = {{1, SortDirection::descending},
                     {0, SortDirection::ascending, NullOrder::first}};
  auto sorted     = scan.sort(order).value();
  CHECK(sorted.node().kind() == PlanNodeKind::sort);
  CHECK(Relation::from_node(sorted.node()).has_value());
  CHECK(sorted.node().input().value().kind() == PlanNodeKind::parquet_scan);
  CHECK(columns_of(sorted) == "id? price");
  auto first = sorted.top_n(10, order).value();
  CHECK(first.node().kind() == PlanNodeKind::top_n);
  CHECK(Relation::from_node(first.node()).has_value());
  CHECK(first.node().input().value().kind() == PlanNodeKind::sort);
  CHECK(columns_of(first) == "id? price");
  CHECK(Plan::from_root(first.output("result").value()).value().describe().value() ==
        "Output(name=\"result\")\n"
        "└─ TopN 10 [price desc, id asc nulls first]\n"
        "   └─ Sort [price desc, id asc nulls first]\n"
        "      └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"price\": Float64\n");

  auto refused = [](const std::expected<Relation, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  SortKey twice[]   = {{0}, {0, SortDirection::descending}};
  SortKey outside[] = {{2}};
  refused(scan.sort({}), "Expected at least one sort key");
  refused(scan.sort(twice), "Duplicate sort key column");
  refused(scan.sort(outside), "Sort key column is out of range");
  refused(scan.top_n(0, order), "A top-N keeps at least one row");
  refused(scan.top_n(10, {}), "Expected at least one sort key");
  refused(scan.top_n(10, twice), "Duplicate sort key column");
  refused(scan.top_n(10, outside), "Sort key column is out of range");
}

TEST_CASE("C++ Float32 aggregates widen sums and means and preserve extrema types",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  for (bool nullable : {false, true}) {
    const Field fields[] = {{"sample", DataType::float32, nullable}};
    auto scan = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
    const Measure measures[] = {{AggregateFunction::sum, 0, "total"},
                                {AggregateFunction::avg, 0, "mean"},
                                {AggregateFunction::min, 0, "least"},
                                {AggregateFunction::max, 0, "greatest"},
                                {AggregateFunction::count, 0, "count"}};
    auto grouped             = scan.aggregate(AggregatePhase::single, {}, measures);
    REQUIRE(grouped.has_value());
    auto schema = grouped->node().schema();
    CHECK(schema.field(0)->type == DataType::float64);
    CHECK(schema.field(1)->type == DataType::float64);
    CHECK(schema.field(2)->type == DataType::float32);
    CHECK(schema.field(3)->type == DataType::float32);
    CHECK(schema.field(4)->type == DataType::int64);
    for (std::size_t i = 0; i < 4; ++i) {
      CHECK(schema.field(i)->nullable);
    }
    CHECK_FALSE(schema.field(4)->nullable);
    auto plan = Plan::from_root(grouped->output("result").value());
    REQUIRE(plan.has_value());
    CHECK(plan->describe()->ends_with(
      "Output: \"total\": Float64?, \"mean\": Float64?, \"least\": Float32?, "
      "\"greatest\": Float32?, \"count\": Int64\n"));
  }
}

TEST_CASE("C++ relations recover every new kind directly and through an output", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}};
  auto source = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  NamedExpression columns[] = {{"id", source.column(0).value()}};
  std::size_t keys[]        = {0};
  Measure measures[]        = {{AggregateFunction::count_star, 0, "rows"}};
  SortKey order[]           = {{0}};
  for (const auto& relation : {source.project(columns).value(),
                               source.aggregate(AggregatePhase::single, keys, measures).value(),
                               source.sort(order).value(),
                               source.top_n(1, order).value()}) {
    auto direct = Relation::from_node(relation.node());
    REQUIRE(direct.has_value());
    CHECK(direct->node().kind() == relation.node().kind());
    CHECK(direct->filter(Expression::literal_boolean(true).value()).has_value());

    auto inspected = [&] {
      auto plan = Plan::from_root(relation.output("inner").value()).value();
      CHECK_FALSE(Relation::from_node(plan.root()).has_value());
      return plan.root().input().value();
    }();
    auto recovered = Relation::from_node(inspected);
    REQUIRE(recovered.has_value());
    CHECK(recovered->node().kind() == relation.node().kind());
    auto extended = recovered->filter(Expression::literal_boolean(true).value());
    REQUIRE(extended.has_value());
    auto plan = Plan::from_root(extended->output("outer").value());
    REQUIRE(plan.has_value());
    CHECK(plan->root().input()->kind() == PlanNodeKind::filter);
    CHECK(plan->root().input()->input()->kind() == relation.node().kind());
  }
}

TEST_CASE("A C++ hash join over file scans states the columns of each join type",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[] = {{"o_key", DataType::int64, false}, {"o_status", DataType::string, false}};
  Field line_fields[]  = {{"l_key", DataType::int64, true}, {"l_price", DataType::float64, false}};
  auto orders =
    Relation::scan_parquet("orders.parquet", Schema::create(order_fields).value()).value();
  auto lines =
    Relation::scan_parquet("lineitem.parquet", Schema::create(line_fields).value()).value();
  std::size_t key[] = {0};

  // Left's columns, then right's: a semi or an anti join keeps one input, and an outer join
  // makes the other input's columns nullable. The build side changes neither a column nor
  // which input is the left and which the right.
  const JoinBuildSide sides[] = {JoinBuildSide::auto_, JoinBuildSide::left, JoinBuildSide::right};
  const std::pair<JoinType, std::string_view> expected[] = {
    {JoinType::inner, "o_key o_status l_key? l_price"},
    {JoinType::left_semi, "o_key o_status"},
    {JoinType::left, "o_key o_status l_key? l_price?"},
    {JoinType::right_semi, "l_key? l_price"},
    {JoinType::right_anti, "l_key? l_price"},
    {JoinType::null_aware_left_anti, "o_key o_status"},
    {JoinType::right, "o_key? o_status? l_key? l_price"}};
  for (auto const& [type, columns] : expected) {
    for (auto build_side : sides) {
      auto joined = orders.hash_join(lines, type, build_side, key, key).value();
      CHECK(joined.node().kind() == PlanNodeKind::hash_join);
      CHECK(Relation::from_node(joined.node()).has_value());
      CHECK(columns_of(joined) == columns);
      CHECK(columns_of(joined.node().input().value()) == "o_key o_status");
      CHECK(columns_of(joined.node().right_input().value()) == "l_key? l_price");
      CHECK(joined.node().join_build_side() == build_side);
    }
  }

  // A description shows the build side.
  auto built_left = orders.hash_join(lines, JoinType::inner, JoinBuildSide::left, key, key).value();
  auto built_right =
    orders.hash_join(lines, JoinType::inner, JoinBuildSide::right, key, key).value();
  auto unstated = orders.hash_join(lines, JoinType::inner, JoinBuildSide::auto_, key, key).value();
  CHECK(
    describe_relation(built_right) ==
    "HashJoin inner [o_key] = [l_key] build=right\n"
    "├─ ParquetScan(path=\"orders.parquet\")\n"
    "└─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");
  CHECK(describe_relation(built_left).starts_with("HashJoin inner [o_key] = [l_key] build=left\n"));
  CHECK(describe_relation(unstated).starts_with("HashJoin inner [o_key] = [l_key] build=auto\n"));

  auto refused = [](const std::expected<Relation, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  // A build side is one of the three, keys pair up by position and type, and a name is in the
  // output one time.
  std::size_t text_key[] = {1};
  std::size_t outside[]  = {2};
  auto const right       = JoinBuildSide::right;
  refused(orders.hash_join(lines, JoinType::inner, static_cast<JoinBuildSide>(3), key, key),
          "Unknown join build side");
  CHECK_FALSE(orders.hash_join(lines, JoinType::inner, right, key, {}).has_value());
  refused(orders.hash_join(lines, JoinType::inner, right, {}, {}),
          "Expected at least one pair of join keys");
  refused(orders.hash_join(lines, JoinType::inner, right, text_key, text_key),
          "Join key types differ");
  refused(orders.hash_join(lines, JoinType::inner, right, key, outside),
          "Join key column is out of range");
  refused(orders.hash_join(orders, JoinType::inner, right, key, key),
          "Duplicate output column name");
  CHECK(orders.hash_join(orders, JoinType::right_semi, right, key, key).has_value());
}

TEST_CASE("A C++ nested-loop join over file scans pairs its inputs", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[] = {{"o_key", DataType::int64, false}, {"o_status", DataType::string, false}};
  Field line_fields[]  = {{"l_key", DataType::int64, true}, {"l_price", DataType::float64, false}};
  auto orders =
    Relation::scan_parquet("orders.parquet", Schema::create(order_fields).value()).value();
  auto lines =
    Relation::scan_parquet("lineitem.parquet", Schema::create(line_fields).value()).value();

  // Each input's columns as that input declares them.
  auto pairs = orders.nested_loop_join(lines, JoinBuildSide::right).value();
  CHECK(pairs.node().kind() == PlanNodeKind::nested_loop_join);
  CHECK(Relation::from_node(pairs.node()).has_value());
  CHECK(columns_of(pairs) == "o_key o_status l_key? l_price");
  CHECK(columns_of(pairs.node().input().value()) == "o_key o_status");
  // The right input is the second whatever the build side, and the join gives the stated side.
  auto built_left = orders.nested_loop_join(lines, JoinBuildSide::left).value();
  auto unstated   = orders.nested_loop_join(lines, JoinBuildSide::auto_).value();
  for (auto const& joined : {pairs, built_left, unstated}) {
    CHECK(columns_of(joined.node().input().value()) == "o_key o_status");
    CHECK(columns_of(joined.node().right_input().value()) == "l_key? l_price");
  }
  CHECK(pairs.node().join_build_side() == JoinBuildSide::right);
  CHECK(built_left.node().join_build_side() == JoinBuildSide::left);
  CHECK(unstated.node().join_build_side() == JoinBuildSide::auto_);
  CHECK(columns_of(built_left) == columns_of(pairs));

  // The condition is a filter over the pairs. A filter has an input and no right input, and a
  // scan has neither. A node that is not a join states no build side.
  auto on_key = pairs.column(0).value().compare(Comparison::equal, pairs.column(2).value()).value();
  auto matched = pairs.filter(on_key).value();
  CHECK(matched.node().input().value().kind() == PlanNodeKind::nested_loop_join);
  CHECK_FALSE(matched.node().right_input().has_value());
  CHECK(matched.node().join_build_side() == JoinBuildSide::auto_);
  CHECK_FALSE(orders.node().input().has_value());
  CHECK_FALSE(orders.node().right_input().has_value());
  CHECK(orders.node().join_build_side() == JoinBuildSide::auto_);
  CHECK(
    describe_relation(matched) ==
    "e1 = $0\n"
    "e2 = $2\n"
    "e0 = e1 = e2\n"
    "Filter(e0)\n"
    "└─ NestedLoopJoin inner build=right\n"
    "   ├─ ParquetScan(path=\"orders.parquet\")\n"
    "   └─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");
  // A join is a right input as any other node.
  std::size_t key[] = {0};
  auto over = lines.hash_join(pairs, JoinType::left_semi, JoinBuildSide::right, key, key).value();
  CHECK(over.node().right_input().value().kind() == PlanNodeKind::nested_loop_join);

  auto unknown = orders.nested_loop_join(lines, static_cast<JoinBuildSide>(3));
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().code == ErrorCode::invalid_argument);
  CHECK(unknown.error().message == "Unknown join build side");
  auto twice = orders.nested_loop_join(orders, JoinBuildSide::right);
  REQUIRE_FALSE(twice.has_value());
  CHECK(twice.error().code == ErrorCode::invalid_argument);
  CHECK(twice.error().message == "Duplicate output column name");
}
