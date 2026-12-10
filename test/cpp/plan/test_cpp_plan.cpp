// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_test_macros.hpp>
#include <sirius-c/plan/plan.h>
#include <sirius/plan/plan.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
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

std::string describe(const sirius::Relation& root) { return describe_relation(root); }
std::string describe(const sirius::Terminal& root)
{
  return sirius::Plan::from_root(root).value().describe().value();
}
std::string columns_of(const sirius::Terminal& terminal) { return columns_of(terminal.node()); }

// A scan of one split of a local file, under the display name `table`.
sirius::Relation split_scan(std::string_view table, std::span<const sirius::Field> fields)
{
  sirius::ScanSplit splits[] = {{"part-0.parquet", 0, 100}};
  return sirius::Relation::scan_parquet_splits(
           table, splits, sirius::Schema::create(fields).value())
    .value();
}

std::expected<sirius::Expression, sirius::Error> call(
  std::string_view name, std::initializer_list<sirius::Expression> arguments)
{
  return sirius::Expression::call(name, std::span(arguments.begin(), arguments.size()));
}

sirius::Expression like(const sirius::Expression& input, std::string_view pattern)
{
  return call("like", {input, sirius::Expression::literal_string(pattern).value()}).value();
}

template <typename T>
void refused(const std::expected<T, sirius::Error>& node, std::string_view message)
{
  REQUIRE_FALSE(node.has_value());
  CHECK(node.error().code == sirius::ErrorCode::invalid_argument);
  CHECK(node.error().message == message);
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

TEST_CASE("A C++ split scan reads named string columns from byte ranges", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"RainToday", DataType::string, true}};
  auto schema        = Schema::create(fields).value();
  ScanSplit splits[] = {{"part-0.parquet", 0, 100}, {"part-1.parquet", 4096, 100}};
  auto scan          = Relation::scan_parquet_splits("FILES", splits, schema).value();
  CHECK(scan.node().kind() == PlanNodeKind::parquet_split_scan);
  CHECK_FALSE(scan.node().input().has_value());
  CHECK(scan.schema().field(0).value().type == DataType::string);
  CHECK(describe(scan) ==
        "Scan FILES [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?\n");

  ScanSplit overlapping[] = {{"part-0.parquet", 0, 100}, {"part-0.parquet", 50, 100}};
  refused(Relation::scan_parquet_splits("FILES", overlapping, schema),
          "Two splits of one file overlap");
  refused(Relation::scan_parquet_splits("FILES", {}, schema), "Expected a nonempty list of splits");
}

TEST_CASE("C++ exchange sinks and sources state the contract of their edge", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"RainToday", DataType::string, true}};
  auto leaf          = split_scan("weather", fields);
  std::size_t keys[] = {0};
  Measure count[]    = {{AggregateFunction::count_star, 0, "cnt"}};

  // The rows of the scan, sent by four sinks to the two partitions their key hashes to.
  const Port hashed{1, PartitionScheme::hash, HashFunction::murmur3, {0}, 2, 4};
  auto sent = leaf.exchange_sink(hashed).value();
  CHECK(sent.node().kind() == PlanNodeKind::exchange_sink);
  CHECK(sent.node().input().value().kind() == PlanNodeKind::parquet_split_scan);
  CHECK(columns_of(sent) == "RainToday?");

  // The second of those partitions, counted, and sent by two sinks to one partition.
  auto arrived = Relation::exchange_source(leaf.schema(), hashed, 1).value();
  CHECK(arrived.node().kind() == PlanNodeKind::exchange_source);
  CHECK_FALSE(arrived.node().input().has_value());
  CHECK(columns_of(arrived) == "RainToday?");
  auto counted = arrived.aggregate(AggregatePhase::single, keys, count).value();
  const Port single{2, PartitionScheme::single, {}, {}, 1, 2};
  auto merged = counted.exchange_sink(single).value();

  // That partition, given as the result.
  auto result =
    Relation::exchange_source(counted.schema(), single, 0).value().output("result").value();
  CHECK(result.node().kind() == PlanNodeKind::output);
  CHECK(result.node().input().value().kind() == PlanNodeKind::exchange_source);
  CHECK(columns_of(result) == "RainToday? cnt");
  CHECK(Plan::from_root(sent).value().root().kind() == PlanNodeKind::exchange_sink);

  CHECK(describe(sent) + describe(merged) + describe(result) ==
        "ExchangeSink edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4\n"
        "└─ Scan weather [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?\n"
        "ExchangeSink edge=2 single partitions=1 senders=2\n"
        "└─ Aggregate single keys=[RainToday] measures=[cnt := count(*)]\n"
        "   └─ ExchangeSource edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
        "partition=1\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n"
        "Output(name=\"result\")\n"
        "└─ ExchangeSource edge=2 single partitions=1 senders=2 partition=0\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");

  // A port by default is one partition with one sender, a broadcast gives each of its
  // partitions every row, and the keys of a hash are printed in their order.
  auto const arriving = counted.schema();
  CHECK(describe(Relation::exchange_source(arriving, Port{4}, 0).value()) ==
        "ExchangeSource edge=4 single partitions=1 senders=1 partition=0\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");
  const Port broadcast{7, PartitionScheme::broadcast, {}, {}, 3};
  CHECK(describe(Relation::exchange_source(arriving, broadcast, 2).value()) ==
        "ExchangeSource edge=7 broadcast partitions=3 senders=1 partition=2\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");
  const Port by_both{8, PartitionScheme::hash, HashFunction::murmur3, {1, 0}, 4, 4};
  CHECK(describe(Relation::exchange_source(arriving, by_both, 3).value()) ==
        "ExchangeSource edge=8 hash=murmur3 keys=[cnt, RainToday] partitions=4 senders=4 "
        "partition=3\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");

  // A sink and a source refuse the same ports, and a source receives a partition of its edge.
  auto const murmur3                              = HashFunction::murmur3;
  const std::pair<Port, std::string_view> ports[] = {
    {{3, static_cast<PartitionScheme>(0)}, "Unknown partition scheme"},
    {{3, PartitionScheme::hash, {}, {0}, 2}, "A hash port states its hash function"},
    {{3, PartitionScheme::hash, static_cast<HashFunction>(2), {0}, 2}, "Unknown hash function"},
    {{3, PartitionScheme::hash, murmur3, {}, 2}, "A hash port needs a key"},
    {{3, PartitionScheme::hash, murmur3, {2}, 2}, "Key column is out of range"},
    {{3, PartitionScheme::hash, murmur3, {0, 0}, 2}, "Duplicate key column"},
    {{3, PartitionScheme::single, {}, {0}}, "Only a hash port takes keys"},
    {{3, PartitionScheme::broadcast, murmur3, {}, 2}, "Only a hash port takes a hash function"},
    {{3, PartitionScheme::broadcast, {}, {}, 0}, "A port has at least one partition"},
    {{3, PartitionScheme::single, {}, {}, 2}, "A single port has one partition"},
    {{3, PartitionScheme::single, {}, {}, 1, 0}, "A port has at least one sender"}};
  for (auto const& [port, message] : ports) {
    refused(counted.exchange_sink(port), message);
    refused(Relation::exchange_source(arriving, port, 0), message);
  }
  refused(Relation::exchange_source(arriving, by_both, 4), "Partition is out of range");
  refused(Relation::exchange_source(arriving, single, 1), "Partition is out of range");

  // Terminal construction prevents using a sink or output as a relation.
  CHECK_FALSE(Relation::from_node(merged.node()).has_value());
  CHECK_FALSE(Relation::from_node(result.node()).has_value());
  refused(Relation::from_node(result.node().input().value())->output(""),
          "Expected nonempty bytes");
}

TEST_CASE("C++ expressions and a project node state the leaf of TPC-H query 6", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"l_extendedprice", DataType::float64, false},
                    {"l_discount", DataType::float64, true},
                    {"l_shipdate", DataType::date32, false},
                    {"l_shipmode", DataType::string, false}};
  auto scan      = split_scan("lineitem", fields);
  auto shipdate  = scan.column(2).value();
  auto in_1994 =
    shipdate.compare(Comparison::greater_equal, Expression::literal_date32(8766).value())
      .value()
      .and_(shipdate.compare(Comparison::less, Expression::literal_date32(9131).value()).value())
      .value();
  auto by_mail = scan.column(3)
                   .value()
                   .compare(Comparison::equal, Expression::literal_string("MAIL").value())
                   .value();
  auto rows = scan.filter(in_1994.or_(by_mail).value()).value();

  auto one = Expression::literal_float64(1).value();
  auto revenue =
    rows.column(0).value().mul(one.sub(rows.column(1).value()).value()).value().add(one).value();
  CHECK(revenue.type() == DataType::float64);
  CHECK(revenue.nullable());
  NamedExpression columns[] = {{"revenue", revenue}, {"l_shipmode", rows.column(3).value()}};
  auto projected            = rows.project(columns).value();
  CHECK(projected.node().kind() == PlanNodeKind::project);
  CHECK(projected.node().input().value().kind() == PlanNodeKind::filter);
  CHECK(columns_of(projected) == "revenue? l_shipmode");
  CHECK(projected.schema().field(0).value().type == DataType::float64);
  CHECK(projected.schema().field(1).value().type == DataType::string);

  // A sum of Float64 is Float64, and an aggregate needs no key.
  Measure sum[] = {{AggregateFunction::sum, 0, "revenue"}};
  auto total    = projected.aggregate(AggregatePhase::single, {}, sum).value();
  CHECK(total.schema().field(0).value().type == DataType::float64);
  CHECK(describe(total) ==
        "e2 = $0\n"
        "e4 = float64 1\n"
        "e5 = $1\n"
        "e3 = e4 - e5\n"
        "e1 = e2 * e3\n"
        "e0 = e1 + e4\n"
        "e6 = $3\n"
        "e10 = $2\n"
        "e11 = date32 '1994-01-01'\n"
        "e9 = e10 >= e11\n"
        "e13 = date32 '1995-01-01'\n"
        "e12 = e10 < e13\n"
        "e8 = e9 AND e12\n"
        "e15 = $3\n"
        "e16 = \"MAIL\"\n"
        "e14 = e15 = e16\n"
        "e7 = e8 OR e14\n"
        "Aggregate single keys=[] measures=[revenue := sum(revenue)]\n"
        "└─ Project [revenue := e0, l_shipmode := e6]\n"
        "   └─ Filter(e7)\n"
        "      └─ Scan lineitem [l_extendedprice, l_discount, l_shipdate, l_shipmode]  "
        "shards=explicit_splits\n"
        "Output: \"revenue\": Float64?\n");

  // Operands are not coerced, a connective takes Booleans, an expression belongs to one node,
  // and a Float64 literal takes every double.
  auto mixed = rows.column(0).value().mul(rows.column(2).value());
  REQUIRE_FALSE(mixed.has_value());
  CHECK(mixed.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(rows.column(0).value().add(Expression::literal_int64(1).value()).has_value());
  CHECK_FALSE(shipdate.and_(shipdate).has_value());
  CHECK_FALSE(scan.project(columns).has_value());
  CHECK_FALSE(rows.project({}).has_value());
  NamedExpression twice[] = {{"a", rows.column(0).value()}, {"a", rows.column(1).value()}};
  CHECK_FALSE(rows.project(twice).has_value());
  CHECK(Expression::literal_float64(std::numeric_limits<double>::infinity()).has_value());
  CHECK_FALSE(Expression::literal_string(std::string_view("a\0b", 3)).has_value());
}

TEST_CASE("A C++ count of a CASE without a value states the late lines of TPC-H query 21",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"l_orderkey", DataType::int64, true},
                    {"l_suppkey", DataType::int64, false},
                    {"l_commitdate", DataType::date32, true},
                    {"l_receiptdate", DataType::date32, true}};
  auto scan      = split_scan("lineitem", fields);
  auto none      = Expression::literal_null(DataType::int64).value();
  CHECK(none.type() == DataType::int64);
  CHECK(none.nullable());
  auto late = scan.column(3).value().compare(Comparison::greater, scan.column(2).value()).value();
  auto late_supplier = late.case_(scan.column(1).value(), none).value();
  CHECK(late_supplier.type() == DataType::int64);
  CHECK(late_supplier.nullable());
  NamedExpression columns[] = {{"l_orderkey", scan.column(0).value()},
                               {"late_supplier", late_supplier}};
  std::size_t keys[]        = {0};
  Measure measures[]        = {{AggregateFunction::count, 1, "late_lines"}};
  auto counted =
    scan.project(columns).value().aggregate(AggregatePhase::single, keys, measures).value();
  // A count is never NULL, whatever it counts.
  CHECK(columns_of(counted) == "l_orderkey? late_lines");
  CHECK(counted.schema().field(1).value().type == DataType::int64);
  CHECK(describe(counted) ==
        "e0 = $0\n"
        "e3 = $3\n"
        "e4 = $2\n"
        "e2 = e3 > e4\n"
        "e5 = $1\n"
        "e6 = NULL Int64\n"
        "e1 = CASE WHEN e2 THEN e5 ELSE e6 END\n"
        "Aggregate single keys=[l_orderkey] measures=[late_lines := count(late_supplier)]\n"
        "└─ Project [l_orderkey := e0, late_supplier := e1]\n"
        "   └─ Scan lineitem [l_orderkey, l_suppkey, l_commitdate, l_receiptdate]  "
        "shards=explicit_splits\n"
        "Output: \"l_orderkey\": Int64?, \"late_lines\": Int64\n");

  // A count takes a Date too. No NULL of an unknown type, and no CASE between two types.
  Measure of_date[] = {{AggregateFunction::count, 2, "dates"}};
  auto dated        = scan.aggregate(AggregatePhase::single, keys, of_date).value();
  CHECK(columns_of(dated) == "l_orderkey? dates");
  CHECK(dated.schema().field(1).value().type == DataType::int64);
  auto unknown = Expression::literal_null(static_cast<DataType>(0));
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(late.case_(scan.column(1).value(), Expression::literal_null(DataType::date32).value())
                .has_value());
}

TEST_CASE("A C++ one-phase aggregate gives final values, and an Int32 is a key and a join key",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"flag", DataType::string, true},
                        {"price", DataType::float64, true},
                        {"priority", DataType::int32, true}};
  auto scan          = split_scan("orders", fields);
  std::size_t keys[] = {2, 0};
  Measure measures[] = {{AggregateFunction::avg, 1, "avg_price"},
                        {AggregateFunction::count_star, 0, "rows"}};
  auto single        = scan.aggregate(AggregatePhase::single, keys, measures).value();
  // The average is one column.
  CHECK(columns_of(single) == "priority? flag? avg_price? rows");
  CHECK(single.schema().field(0).value().type == DataType::int32);
  CHECK(single.schema().field(2).value().type == DataType::float64);
  CHECK(single.schema().field(3).value().type == DataType::int64);

  auto zero     = Expression::literal_int32(0).value();
  auto priority = single.column(0).value();
  CHECK(zero.type() == DataType::int32);
  CHECK_FALSE(zero.nullable());
  auto kept = single.filter(priority.compare(Comparison::equal, zero).value()).value();
  CHECK(describe(kept) ==
        "e1 = $0\n"
        "e2 = int32 0\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Aggregate single keys=[priority, flag] measures=[avg_price := avg(price), "
        "rows := count(*)]\n"
        "   └─ Scan orders [flag, price, priority]  shards=explicit_splits\n"
        "Output: \"priority\": Int32?, \"flag\": String?, \"avg_price\": Float64?, "
        "\"rows\": Int64\n");
  CHECK_FALSE(
    priority.compare(Comparison::equal, Expression::literal_int64(0).value()).has_value());
  CHECK_FALSE(priority.add(zero).has_value());
  // The sum of an Int32 is an Int64, and its minimum and its maximum are Int32.
  Measure of_int32[] = {{AggregateFunction::sum, 2, "sum"},
                        {AggregateFunction::min, 2, "min"},
                        {AggregateFunction::max, 2, "max"}};
  auto measured      = scan.aggregate(AggregatePhase::single, {}, of_int32).value();
  CHECK(measured.schema().field(0).value().type == DataType::int64);
  CHECK(measured.schema().field(1).value().type == DataType::int32);
  CHECK(measured.schema().field(2).value().type == DataType::int32);

  // Join keys are of one type: an Int32 key joins an Int32 key.
  Field other_fields[]       = {{"level", DataType::int32, true}, {"count", DataType::int64, true}};
  auto other                 = split_scan("levels", other_fields);
  std::size_t priority_key[] = {2};
  std::size_t level_key[]    = {0};
  std::size_t count_key[]    = {1};
  auto const right           = JoinBuildSide::right;
  CHECK(scan.hash_join(other, JoinType::inner, right, priority_key, level_key).has_value());
  refused(scan.hash_join(other, JoinType::inner, right, priority_key, count_key),
          "Join key types differ");
  // An Int32 is a sort key and a key of a hash port.
  SortKey order[] = {{0, SortDirection::descending}};
  CHECK(single.sort(order).has_value());
  CHECK(
    single.exchange_sink({1, PartitionScheme::hash, HashFunction::murmur3, {0}, 2}).has_value());
}

TEST_CASE("A C++ top-N over a split scan keeps the schema and states its limit and keys",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]  = {{"flag", DataType::string, true}, {"price", DataType::float64, true}};
  auto scan       = split_scan("lineitem", fields);
  SortKey order[] = {{1, SortDirection::descending},
                     {0, SortDirection::ascending, NullOrder::first}};
  auto first      = scan.top_n(100, order).value();
  CHECK(first.node().kind() == PlanNodeKind::top_n);
  CHECK(columns_of(first) == "flag? price?");
  CHECK(first.node().input().value().kind() == PlanNodeKind::parquet_split_scan);
  CHECK(describe(first) ==
        "TopN 100 [price desc, flag asc nulls first]\n"
        "└─ Scan lineitem [flag, price]  shards=explicit_splits\n"
        "Output: \"flag\": String?, \"price\": Float64?\n");
  // A terminal is the input of no node.
}

TEST_CASE("A C++ hash join keeps its left and right inputs, and a choice picks by a condition",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[] = {{"o_orderkey", DataType::int64, false},
                          {"o_orderpriority", DataType::string, true}};
  Field line_fields[]  = {{"l_orderkey", DataType::int64, false},
                          {"l_shipmode", DataType::string, true}};
  auto orders          = split_scan("orders", order_fields);
  auto lines           = split_scan("lineitem", line_fields);
  std::size_t key[]    = {0};
  auto const right     = JoinBuildSide::right;
  auto joined          = orders.hash_join(lines, JoinType::inner, right, key, key).value();
  CHECK(joined.node().kind() == PlanNodeKind::hash_join);
  CHECK(columns_of(joined) == "o_orderkey o_orderpriority? l_orderkey l_shipmode?");
  CHECK(columns_of(joined.node().input().value()) == "o_orderkey o_orderpriority?");
  CHECK(columns_of(joined.node().right_input().value()) == "l_orderkey l_shipmode?");

  auto urgent = joined.column(1)
                  .value()
                  .compare(Comparison::equal, Expression::literal_string("1-URGENT").value())
                  .value();
  auto counted =
    urgent.case_(Expression::literal_int64(1).value(), Expression::literal_int64(0).value())
      .value();
  CHECK(counted.type() == DataType::int64);
  CHECK_FALSE(counted.nullable());
  NamedExpression columns[] = {{"l_shipmode", joined.column(3).value()}, {"high", counted}};
  CHECK(describe(joined.project(columns).value()) ==
        "e0 = $3\n"
        "e3 = $1\n"
        "e4 = \"1-URGENT\"\n"
        "e2 = e3 = e4\n"
        "e5 = 1\n"
        "e6 = 0\n"
        "e1 = CASE WHEN e2 THEN e5 ELSE e6 END\n"
        "Project [l_shipmode := e0, high := e1]\n"
        "└─ HashJoin inner [o_orderkey] = [l_orderkey] build=right\n"
        "   ├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "   └─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n"
        "Output: \"l_shipmode\": String?, \"high\": Int64\n");

  // A left semi join gives the orders that have a line: left's columns, so right's names may
  // be left's.
  auto with_lines = orders.hash_join(lines, JoinType::left_semi, right, key, key).value();
  CHECK(columns_of(with_lines) == "o_orderkey o_orderpriority?");
  CHECK(columns_of(with_lines.node().right_input().value()) == "l_orderkey l_shipmode?");
  CHECK(describe(with_lines) ==
        "HashJoin left_semi [o_orderkey] = [l_orderkey] build=right\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n"
        "Output: \"o_orderkey\": Int64, \"o_orderpriority\": String?\n");
  CHECK(orders.hash_join(orders, JoinType::left_semi, right, key, key).has_value());
  refused(orders.hash_join(lines, static_cast<JoinType>(0), right, key, key), "Unknown join type");
  // A CASE chooses between two expressions of one type, by a Boolean.
  CHECK_FALSE(
    urgent.case_(Expression::literal_int64(1).value(), Expression::literal_float64(0).value())
      .has_value());
  CHECK_FALSE(counted.case_(counted, counted).has_value());
}

TEST_CASE("A C++ left outer join, IS NULL and NOT state the customers of TPC-H query 13",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field customer_fields[] = {{"c_custkey", DataType::int64, false}};
  Field order_fields[]    = {{"o_custkey", DataType::int64, false},
                             {"o_orderkey", DataType::int64, false},
                             {"o_comment", DataType::string, true}};
  auto customer           = split_scan("customer", customer_fields);
  auto orders             = split_scan("orders", order_fields);
  // A NOT LIKE is the opposite of a LIKE: NULL where the comment is.
  auto plain = like(orders.column(2).value(), "%special%requests%").not_().value();
  CHECK(plain.type() == DataType::boolean);
  CHECK(plain.nullable());
  std::size_t key[] = {0};
  Measure count[]   = {{AggregateFunction::count, 1, "cnt"}};
  auto counts = orders.filter(plain).value().aggregate(AggregatePhase::single, key, count).value();
  CHECK(columns_of(counts) == "o_custkey cnt");

  // Every customer, with the count of its orders or a NULL: right's columns are nullable.
  auto const right = JoinBuildSide::right;
  auto joined      = customer.hash_join(counts, JoinType::left, right, key, key).value();
  CHECK(columns_of(joined) == "c_custkey o_custkey? cnt?");
  auto missing = joined.column(2).value().is_null().value();
  CHECK(missing.type() == DataType::boolean);
  CHECK_FALSE(missing.nullable());
  auto c_count =
    missing.case_(Expression::literal_int64(0).value(), joined.column(2).value()).value();
  NamedExpression columns[] = {{"c_custkey", joined.column(0).value()}, {"c_count", c_count}};
  CHECK(describe(joined.project(columns).value()) ==
        "e0 = $0\n"
        "e3 = $2\n"
        "e2 = e3 IS NULL\n"
        "e4 = 0\n"
        "e5 = $2\n"
        "e1 = CASE WHEN e2 THEN e4 ELSE e5 END\n"
        "e8 = $2\n"
        "e7 = e8 LIKE \"%special%requests%\"\n"
        "e6 = NOT e7\n"
        "Project [c_custkey := e0, c_count := e1]\n"
        "└─ HashJoin left [c_custkey] = [o_custkey] build=right\n"
        "   ├─ Scan customer [c_custkey]  shards=explicit_splits\n"
        "   └─ Aggregate single keys=[o_custkey] measures=[cnt := count(o_orderkey)]\n"
        "      └─ Filter(e6)\n"
        "         └─ Scan orders [o_custkey, o_orderkey, o_comment]  shards=explicit_splits\n"
        "Output: \"c_custkey\": Int64, \"c_count\": Int64?\n");

  // Only a Boolean has an opposite, and the names of both inputs are in a left join's output.
  auto opposite = orders.column(1).value().not_();
  REQUIRE_FALSE(opposite.has_value());
  CHECK(opposite.error().code == ErrorCode::invalid_argument);
  CHECK(opposite.error().message == "Not input is not Boolean");
  refused(customer.hash_join(customer, JoinType::left, right, key, key),
          "Duplicate output column name");
}

TEST_CASE("A C++ right semi join and a cast state the suppliers of TPC-H query 20",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field partsupp_fields[] = {{"ps_suppkey", DataType::int64, false},
                             {"ps_availqty", DataType::int32, true},
                             {"half_quantity", DataType::float64, true}};
  Field supplier_fields[] = {{"s_suppkey", DataType::int64, false},
                             {"s_name", DataType::string, true}};
  auto partsupp           = split_scan("partsupp", partsupp_fields);
  auto supplier           = split_scan("supplier", supplier_fields);
  // An Int32 compares with a Float64 as a Float64.
  auto available = partsupp.column(1).value().cast(DataType::float64).value();
  CHECK(available.type() == DataType::float64);
  CHECK(available.nullable());
  auto enough =
    partsupp.filter(available.compare(Comparison::greater, partsupp.column(2).value()).value())
      .value();

  // The suppliers that have such a part, one time each: right's columns only.
  std::size_t key[] = {0};
  auto joined =
    enough.hash_join(supplier, JoinType::right_semi, JoinBuildSide::left, key, key).value();
  CHECK(columns_of(joined) == "s_suppkey s_name?");
  CHECK(joined.node().join_build_side() == JoinBuildSide::left);
  CHECK(describe(joined) ==
        "e2 = $1\n"
        "e1 = CAST(e2 AS Float64)\n"
        "e3 = $2\n"
        "e0 = e1 > e3\n"
        "HashJoin right_semi [ps_suppkey] = [s_suppkey] build=left\n"
        "├─ Filter(e0)\n"
        "│  └─ Scan partsupp [ps_suppkey, ps_availqty, half_quantity]  shards=explicit_splits\n"
        "└─ Scan supplier [s_suppkey, s_name]  shards=explicit_splits\n"
        "Output: \"s_suppkey\": Int64, \"s_name\": String?\n");

  // Identity casts are refused; checked integer narrowing is supported.
  auto of_float = partsupp.column(2).value().cast(DataType::float64);
  REQUIRE_FALSE(of_float.has_value());
  CHECK(of_float.error().code == ErrorCode::invalid_argument);
  CHECK(of_float.error().message == "No cast from Float64 to Float64");
  auto narrowed = partsupp.column(0).value().cast(DataType::int32);
  REQUIRE(narrowed.has_value());
  CHECK(narrowed->type() == DataType::int32);
}

TEST_CASE("A C++ null-aware left anti join states the NOT IN of TPC-H query 16", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field partsupp_fields[] = {{"ps_suppkey", DataType::int64, true},
                             {"p_brand", DataType::string, true}};
  Field supplier_fields[] = {{"s_suppkey", DataType::int64, true},
                             {"s_comment", DataType::string, true}};
  auto partsupp           = split_scan("partsupp", partsupp_fields);
  auto supplier           = split_scan("supplier", supplier_fields);
  auto complaints =
    supplier.filter(like(supplier.column(1).value(), "%Customer%Complaints%")).value();

  // The rows whose supplier is NOT IN the complaints: left's columns only.
  std::size_t key[] = {0};
  auto const type   = JoinType::null_aware_left_anti;
  auto kept         = partsupp.hash_join(complaints, type, JoinBuildSide::right, key, key).value();
  CHECK(columns_of(kept) == "ps_suppkey? p_brand?");
  CHECK(describe(kept) ==
        "e1 = $1\n"
        "e0 = e1 LIKE \"%Customer%Complaints%\"\n"
        "HashJoin null_aware_left_anti [ps_suppkey] = [s_suppkey] build=right\n"
        "├─ Scan partsupp [ps_suppkey, p_brand]  shards=explicit_splits\n"
        "└─ Filter(e0)\n"
        "   └─ Scan supplier [s_suppkey, s_comment]  shards=explicit_splits\n"
        "Output: \"ps_suppkey\": Int64?, \"p_brand\": String?\n");

  // It has one key.
  std::size_t both[] = {0, 1};
  refused(partsupp.hash_join(complaints, type, JoinBuildSide::right, both, both),
          "A null-aware left anti join has one key");
}

TEST_CASE("A C++ right anti join and a substring state the customers of TPC-H query 22",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[]    = {{"o_custkey", DataType::int64, true}};
  Field customer_fields[] = {{"c_custkey", DataType::int64, false},
                             {"c_phone", DataType::string, true},
                             {"c_acctbal", DataType::float64, true}};
  auto orders             = split_scan("orders", order_fields);
  auto customer           = split_scan("customer", customer_fields);
  // The first two characters of the phone number.
  auto substring = [&](std::size_t column, std::int32_t start, std::int32_t length) {
    return call("substring",
                {customer.column(column).value(),
                 Expression::literal_int32(start).value(),
                 Expression::literal_int32(length).value()});
  };
  auto country_code = substring(1, 1, 2).value();
  CHECK(country_code.type() == DataType::string);
  CHECK(country_code.nullable());
  auto in_country =
    customer
      .filter(
        country_code.compare(Comparison::equal, Expression::literal_string("13").value()).value())
      .value();

  // The customers that have no order: right's columns only.
  std::size_t key[] = {0};
  auto joined =
    orders.hash_join(in_country, JoinType::right_anti, JoinBuildSide::right, key, key).value();
  CHECK(columns_of(joined) == "c_custkey c_phone? c_acctbal?");
  CHECK(describe(joined) ==
        "e2 = $1\n"
        "e1 = substring(e2, 1, 2)\n"
        "e3 = \"13\"\n"
        "e0 = e1 = e3\n"
        "HashJoin right_anti [o_custkey] = [c_custkey] build=right\n"
        "├─ Scan orders [o_custkey]  shards=explicit_splits\n"
        "└─ Filter(e0)\n"
        "   └─ Scan customer [c_custkey, c_phone, c_acctbal]  shards=explicit_splits\n"
        "Output: \"c_custkey\": Int64, \"c_phone\": String?, \"c_acctbal\": Float64?\n");

  // Only a String has a substring, from its first character on.
  auto of_key = substring(0, 1, 2);
  REQUIRE_FALSE(of_key.has_value());
  CHECK(of_key.error().code == ErrorCode::invalid_argument);
  CHECK(of_key.error().message == "Substring input is not String");
  auto before = substring(1, 0, 2);
  REQUIRE_FALSE(before.has_value());
  CHECK(before.error().message == "Substring start is less than 1");
  auto shorter = substring(1, 1, -1);
  REQUIRE_FALSE(shorter.has_value());
  CHECK(shorter.error().message == "Substring length is less than 0");
}

TEST_CASE("A C++ right outer join states the customers of TPC-H query 13 with orders on the left",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[]    = {{"o_custkey", DataType::int64, false},
                             {"o_orderkey", DataType::int64, false}};
  Field customer_fields[] = {{"c_custkey", DataType::int64, false}};
  auto orders             = split_scan("orders", order_fields);
  auto customer           = split_scan("customer", customer_fields);

  // Every customer, with each of its orders or NULLs: left's columns are nullable, and the
  // count of the order keys, which skips the NULLs, is 0 for a customer without an order.
  std::size_t key[] = {0};
  auto const right  = JoinBuildSide::right;
  auto joined       = orders.hash_join(customer, JoinType::right, right, key, key).value();
  CHECK(columns_of(joined) == "o_custkey? o_orderkey? c_custkey");
  std::size_t customer_key[] = {2};
  Measure count[]            = {{AggregateFunction::count, 1, "c_count"}};
  auto counts = joined.aggregate(AggregatePhase::single, customer_key, count).value();
  CHECK(describe(counts) ==
        "Aggregate single keys=[c_custkey] measures=[c_count := count(o_orderkey)]\n"
        "└─ HashJoin right [o_custkey] = [c_custkey] build=right\n"
        "   ├─ Scan orders [o_custkey, o_orderkey]  shards=explicit_splits\n"
        "   └─ Scan customer [c_custkey]  shards=explicit_splits\n"
        "Output: \"c_custkey\": Int64, \"c_count\": Int64\n");

  // The names of both inputs are in its output.
  refused(orders.hash_join(orders, JoinType::right, right, key, key),
          "Duplicate output column name");
}

TEST_CASE("A C++ nested-loop join and a filter over it state the HAVING of TPC-H query 11",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field sum_fields[] = {{"ps_partkey", DataType::int64, true}, {"value", DataType::float64, true}};
  Field total_fields[] = {{"total", DataType::float64, true}};
  auto sums            = split_scan("sums", sum_fields);
  auto total           = split_scan("total", total_fields);

  // Each sum with the total: left's columns, then right's.
  auto pairs = sums.nested_loop_join(total, JoinBuildSide::right).value();
  CHECK(pairs.node().kind() == PlanNodeKind::nested_loop_join);
  CHECK(columns_of(pairs.node().input().value()) == "ps_partkey? value?");
  CHECK(columns_of(pairs.node().right_input().value()) == "total?");
  CHECK(columns_of(pairs) == "ps_partkey? value? total?");

  // The sums above a part of the total: the condition is a filter over the pairs.
  auto part = Expression::literal_float64(0.0001).value();
  auto above =
    pairs.column(1).value().compare(Comparison::greater, pairs.column(2).value().mul(part).value());
  auto kept = pairs.filter(above.value()).value();
  CHECK(describe(kept) ==
        "e1 = $1\n"
        "e3 = $2\n"
        "e4 = float64 1e-04\n"
        "e2 = e3 * e4\n"
        "e0 = e1 > e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner build=right\n"
        "   ├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "   └─ Scan total [total]  shards=explicit_splits\n"
        "Output: \"ps_partkey\": Int64?, \"value\": Float64?, \"total\": Float64?\n");

  // A terminal as an input.
  auto const result = total.output("result").value();
  CHECK_FALSE(Relation::from_node(result.node()).has_value());
}

TEST_CASE("C++ division, LIKE and IS NOT NULL state the expressions of TPC-H query 14",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"p_partkey", DataType::int64, true},
                    {"p_type", DataType::string, true},
                    {"promo", DataType::float64, true},
                    {"revenue", DataType::float64, true}};
  auto scan      = split_scan("part", fields);
  auto present   = scan.column(0).value().is_not_null().value();
  CHECK(present.type() == DataType::boolean);
  CHECK_FALSE(present.nullable());
  auto rows     = scan.filter(present).value();
  auto is_promo = like(rows.column(1).value(), "PROMO%");
  CHECK(is_promo.type() == DataType::boolean);
  CHECK(is_promo.nullable());
  auto share = Expression::literal_float64(100)
                 .value()
                 .mul(rows.column(2).value())
                 .value()
                 .div(rows.column(3).value())
                 .value();
  CHECK(share.type() == DataType::float64);
  CHECK(share.nullable());
  NamedExpression columns[] = {{"is_promo", is_promo}, {"share", share}};
  CHECK(describe(rows.project(columns).value()) ==
        "e1 = $1\n"
        "e0 = e1 LIKE \"PROMO%\"\n"
        "e4 = float64 100\n"
        "e5 = $2\n"
        "e3 = e4 * e5\n"
        "e6 = $3\n"
        "e2 = e3 / e6\n"
        "e8 = $0\n"
        "e7 = e8 IS NOT NULL\n"
        "Project [is_promo := e0, share := e2]\n"
        "└─ Filter(e7)\n"
        "   └─ Scan part [p_partkey, p_type, promo, revenue]  shards=explicit_splits\n"
        "Output: \"is_promo\": Boolean?, \"share\": Float64?\n");

  // Only Float64 divides, and only a String is matched, by a literal.
  auto of_keys = rows.column(0).value().div(rows.column(0).value());
  REQUIRE_FALSE(of_keys.has_value());
  CHECK(of_keys.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(rows.column(2).value().div(Expression::literal_int64(2).value()).has_value());
  auto pattern = Expression::literal_string("1%").value();
  CHECK_FALSE(call("like", {rows.column(0).value(), pattern}).has_value());
  CHECK_FALSE(call("like", {rows.column(1).value(), rows.column(1).value()}).has_value());
}

TEST_CASE("C++ year states the grouping key of TPC-H query 8", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"o_orderdate", DataType::date32, true},
                    {"volume", DataType::float64, true},
                    {"o_orderkey", DataType::int64, false}};
  auto scan      = split_scan("orders", fields);
  auto o_year    = call("year", {scan.column(0).value()}).value();
  CHECK(o_year.type() == DataType::int64);
  CHECK(o_year.nullable());
  NamedExpression columns[] = {{"o_year", o_year}, {"volume", scan.column(1).value()}};
  auto projected            = scan.project(columns).value();
  CHECK(projected.schema().field(0).value().type == DataType::int64);
  std::size_t keys[] = {0};
  Measure sum[]      = {{AggregateFunction::sum, 1, "volume"}};
  CHECK(describe(projected.aggregate(AggregatePhase::single, keys, sum).value()) ==
        "e1 = $0\n"
        "e0 = year(e1)\n"
        "e2 = $1\n"
        "Aggregate single keys=[o_year] measures=[volume := sum(volume)]\n"
        "└─ Project [o_year := e0, volume := e2]\n"
        "   └─ Scan orders [o_orderdate, volume, o_orderkey]  shards=explicit_splits\n"
        "Output: \"o_year\": Int64?, \"volume\": Float64?\n");

  // Only a Date has a year.
  auto of_key = call("year", {scan.column(2).value()});
  REQUIRE_FALSE(of_key.has_value());
  CHECK(of_key.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(call("year", {scan.column(1).value()}).has_value());
  CHECK_FALSE(call("year", {o_year}).has_value());
}

TEST_CASE("A C++ partial and a final aggregate over a file scan state the columns of each phase",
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

  // The state of an average is its sum and its count, and any other state is one column.
  auto partial = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  CHECK(partial.node().kind() == PlanNodeKind::aggregate);
  CHECK(partial.node().input().value().kind() == PlanNodeKind::parquet_scan);
  CHECK(columns_of(partial) == "flag total? mean? mean[count] sold");
  CHECK(partial.schema().field(3).value().type == DataType::int64);
  // The final phase reads each state at its first column and gives the columns of one phase.
  Measure merged[] = {{AggregateFunction::sum, 1, "total"},
                      {AggregateFunction::avg, 2, "mean"},
                      {AggregateFunction::count, 4, "sold"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  auto single      = scan.aggregate(AggregatePhase::single, keys, measures).value();
  CHECK(columns_of(final_rows) == "flag total? mean? sold");
  CHECK(columns_of(single) == columns_of(final_rows));
  CHECK(final_rows.schema().field(2).value().type == DataType::float64);
  CHECK(describe(final_rows) ==
        "Aggregate final keys=[flag] measures=[total := sum(total), mean := avg(mean), "
        "sold := count(sold)]\n"
        "└─ Aggregate partial keys=[flag] measures=[total := sum(price), mean := avg(price), "
        "sold := count(units)]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String, \"total\": Float64?, \"mean\": Float64?, \"sold\": Int64\n");

  // A final aggregate reads the states of its input, and a scan has none.
  refused(scan.aggregate(AggregatePhase::final, keys, measures),
          "Final aggregate input has no states");
  refused(partial.aggregate(AggregatePhase::final, keys, measures),
          "A final measure reads the first column of its state");
  refused(scan.aggregate(static_cast<AggregatePhase>(4), keys, measures),
          "Unknown aggregate phase");
}

TEST_CASE("A C++ final aggregate reads the state of a partial one", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]       = {{"RainToday", DataType::string, true}};
  auto scan            = split_scan("FILES", fields);
  std::size_t keys[]   = {0};
  Measure count[]      = {{AggregateFunction::count_star, 0, "cnt"}};
  auto partial         = scan.aggregate(AggregatePhase::partial, keys, count).value();
  Measure merged[]     = {{AggregateFunction::count_star, 1, "cnt"}};
  auto final_aggregate = partial.aggregate(AggregatePhase::final, keys, merged).value();
  CHECK(final_aggregate.node().kind() == PlanNodeKind::aggregate);
  CHECK(final_aggregate.node().input().value().kind() == PlanNodeKind::aggregate);
  CHECK(columns_of(final_aggregate) == "RainToday? cnt");
  CHECK(final_aggregate.schema().field(1).value().type == DataType::int64);
  CHECK(describe(final_aggregate) ==
        "Aggregate final keys=[RainToday] measures=[cnt := count(*)]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[cnt := count(*)]\n"
        "   └─ Scan FILES [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");

  // The key column is not the state a final count merges, and a sum is not a count.
  refused(partial.aggregate(AggregatePhase::final, keys, count),
          "A final measure reads the first column of its state");
  Measure sum[] = {{AggregateFunction::sum, 1, "cnt"}};
  refused(partial.aggregate(AggregatePhase::final, keys, sum),
          "A final measure differs from the state of its input");

  // Keys and no measure: the distinct keys, which are also the state between the phases.
  auto distinct = scan.aggregate(AggregatePhase::partial, keys, {})
                    .value()
                    .aggregate(AggregatePhase::final, keys, {})
                    .value();
  CHECK(columns_of(distinct) == "RainToday?");
  CHECK(describe(distinct) ==
        "Aggregate final keys=[RainToday] measures=[]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[]\n"
        "   └─ Scan FILES [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?\n");
  CHECK(scan.aggregate(AggregatePhase::single, keys, {}).has_value());
  CHECK_FALSE(scan.aggregate(AggregatePhase::partial, {}, {}).has_value());
}

TEST_CASE("A C++ average keeps a sum and a count between its phases, and a sort keeps the schema",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"flag", DataType::string, true}, {"price", DataType::float64, true}};
  auto scan          = split_scan("lineitem", fields);
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::avg, 1, "avg_price"},
                        {AggregateFunction::count_star, 0, "rows"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  CHECK(columns_of(partial) == "flag? avg_price? avg_price[count] rows");
  CHECK(partial.schema().field(1).value().type == DataType::float64);
  CHECK(partial.schema().field(2).value().type == DataType::int64);

  // The final phase reads the sum at its column and the count after it, and gives one column.
  Measure merged[] = {{AggregateFunction::avg, 1, "avg_price"},
                      {AggregateFunction::count_star, 3, "rows"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  CHECK(columns_of(final_rows) == "flag? avg_price? rows");
  CHECK(final_rows.schema().field(1).value().type == DataType::float64);
  Measure at_count[] = {{AggregateFunction::avg, 2, "avg_price"},
                        {AggregateFunction::count_star, 3, "rows"}};
  refused(partial.aggregate(AggregatePhase::final, keys, at_count),
          "A final measure reads the first column of its state");
  Measure of_string[] = {{AggregateFunction::avg, 0, "avg_flag"}};
  refused(scan.aggregate(AggregatePhase::partial, {}, of_string), "Average column is not a number");

  SortKey order[] = {{0}, {1, SortDirection::descending, NullOrder::first}};
  auto sorted     = final_rows.sort(order).value();
  CHECK(sorted.node().kind() == PlanNodeKind::sort);
  CHECK(columns_of(sorted) == "flag? avg_price? rows");
  CHECK(describe(sorted) ==
        "Sort [flag asc, avg_price desc nulls first]\n"
        "└─ Aggregate final keys=[flag] measures=[avg_price := avg(avg_price), "
        "rows := count(*)]\n"
        "   └─ Aggregate partial keys=[flag] measures=[avg_price := avg(price), "
        "rows := count(*)]\n"
        "      └─ Scan lineitem [flag, price]  shards=explicit_splits\n"
        "Output: \"flag\": String?, \"avg_price\": Float64?, \"rows\": Int64\n");
  SortKey outside[] = {{3}};
  refused(final_rows.sort(outside), "Sort key column is out of range");
}

TEST_CASE("A C++ min and max have their column's type in every phase", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"part", DataType::int64, true},
                        {"cost", DataType::float64, true},
                        {"size", DataType::int32, true}};
  auto scan          = split_scan("partsupp", fields);
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::min, 1, "least"}, {AggregateFunction::max, 1, "most"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  CHECK(columns_of(partial) == "part? least? most?");
  CHECK(partial.schema().field(1).value().type == DataType::float64);
  CHECK(partial.schema().field(2).value().type == DataType::float64);

  // Each state is one column, which the final phase reads at its position.
  Measure merged[] = {{AggregateFunction::min, 1, "least"}, {AggregateFunction::max, 2, "most"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  auto single      = scan.aggregate(AggregatePhase::single, keys, measures).value();
  CHECK(columns_of(final_rows) == columns_of(single));
  CHECK(final_rows.schema().field(2).value().type == DataType::float64);
  CHECK(describe(final_rows) ==
        "Aggregate final keys=[part] measures=[least := min(least), most := max(most)]\n"
        "└─ Aggregate partial keys=[part] measures=[least := min(cost), most := max(cost)]\n"
        "   └─ Scan partsupp [part, cost, size]  shards=explicit_splits\n"
        "Output: \"part\": Int64?, \"least\": Float64?, \"most\": Float64?\n");
  // The state of a maximum of an Int32 is an Int32.
  Measure of_int32[] = {{AggregateFunction::max, 2, "largest"}};
  auto largest       = scan.aggregate(AggregatePhase::partial, keys, of_int32).value();
  CHECK(columns_of(largest) == "part? largest?");
  CHECK(largest.schema().field(1).value().type == DataType::int32);
}

TEST_CASE("C++ exchange ports carry the states of a partial aggregate to a final one",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"RainToday", DataType::string, true}, {"Rainfall", DataType::float64, true}};
  auto leaf      = split_scan("weather", fields);
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::count_star, 0, "cnt"},
                        {AggregateFunction::avg, 1, "rain"}};
  auto partial       = leaf.aggregate(AggregatePhase::partial, keys, measures).value();

  // A sink over a partial aggregate sends its states, whether its port names none or the same.
  const Port unstated{1, PartitionScheme::hash, HashFunction::murmur3, {0}, 2, 4};
  auto stated   = unstated;
  stated.states = {{AggregateFunction::count_star}, {AggregateFunction::avg, DataType::float64}};
  auto sent     = partial.exchange_sink(unstated).value();
  CHECK(describe(sent) == describe(partial.exchange_sink(stated).value()));

  // A source declares the states that arrive in its last columns, and a final aggregate over
  // it merges them: the columns of one phase over the scan.
  auto arrived = Relation::exchange_source(partial.schema(), stated, 1).value();
  CHECK(columns_of(arrived) == "RainToday? cnt rain? rain[count]");
  Measure merged[] = {{AggregateFunction::count_star, 1, "cnt"},
                      {AggregateFunction::avg, 2, "rain"}};
  auto final_rows  = arrived.aggregate(AggregatePhase::final, keys, merged).value();
  CHECK(columns_of(final_rows) == "RainToday? cnt rain?");
  CHECK(columns_of(final_rows) ==
        columns_of(leaf.aggregate(AggregatePhase::single, keys, measures).value()));
  const Port single{2, PartitionScheme::single, {}, {}, 1, 2};
  auto result =
    Relation::exchange_source(final_rows.schema(), single, 0).value().output("result").value();

  CHECK(describe(sent) + describe(final_rows.exchange_sink(single).value()) + describe(result) ==
        "ExchangeSink edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
        "states=[count(*), avg(Float64)]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[cnt := count(*), "
        "rain := avg(Rainfall)]\n"
        "   └─ Scan weather [RainToday, Rainfall]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64, \"rain\": Float64?, "
        "\"rain[count]\": Int64\n"
        "ExchangeSink edge=2 single partitions=1 senders=2\n"
        "└─ Aggregate final keys=[RainToday] measures=[cnt := count(*), rain := avg(rain)]\n"
        "   └─ ExchangeSource edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
        "states=[count(*), avg(Float64)] partition=1\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64, \"rain\": Float64?\n"
        "Output(name=\"result\")\n"
        "└─ ExchangeSource edge=2 single partitions=1 senders=2 partition=0\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64, \"rain\": Float64?\n");

  // A sink states the states of its input and no other, and none over a node without states.
  auto other   = unstated;
  other.states = {{AggregateFunction::count_star}, {AggregateFunction::sum, DataType::float64}};
  refused(partial.exchange_sink(other), "The states of a sink's port are those of its input");
  refused(leaf.exchange_sink(stated), "The states of a sink's port are those of its input");
  refused(final_rows.exchange_sink(stated), "The states of a sink's port are those of its input");
  // The states of a source fit its schema, and each names an input type its function reads.
  refused(Relation::exchange_source(leaf.schema(), stated, 0), "Port states do not fit the schema");
  refused(Relation::exchange_source(final_rows.schema(), stated, 0),
          "Port states do not fit the schema");
  auto unread   = unstated;
  unread.states = {{AggregateFunction::sum}};
  refused(Relation::exchange_source(partial.schema(), unread, 0),
          "State input type does not fit its function");
  unread.states = {{static_cast<AggregateFunction>(0), DataType::int64}};
  refused(Relation::exchange_source(partial.schema(), unread, 0), "Unknown aggregate function");
  // A source whose port names no states has none.
  refused(Relation::exchange_source(partial.schema(), unstated, 0)
            .value()
            .aggregate(AggregatePhase::final, keys, merged),
          "Final aggregate input has no states");
}

TEST_CASE("Float32 states widen sums and averages and preserve extrema through FINAL",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"value", DataType::float32, true}};
  auto scan = Relation::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  Measure measures[] = {{AggregateFunction::sum, 0, "total"},
                        {AggregateFunction::avg, 0, "mean"},
                        {AggregateFunction::min, 0, "least"},
                        {AggregateFunction::max, 0, "most"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, {}, measures).value();
  CHECK(partial.schema().field(0)->type == DataType::float64);
  CHECK(partial.schema().field(1)->type == DataType::float64);
  CHECK(partial.schema().field(2)->type == DataType::int64);
  CHECK(partial.schema().field(3)->type == DataType::float32);
  CHECK(partial.schema().field(4)->type == DataType::float32);
  Measure merged[] = {{AggregateFunction::sum, 0, "total"},
                      {AggregateFunction::avg, 1, "mean"},
                      {AggregateFunction::min, 3, "least"},
                      {AggregateFunction::max, 4, "most"}};
  auto final       = partial.aggregate(AggregatePhase::final, {}, merged).value();
  auto single      = scan.aggregate(AggregatePhase::single, {}, measures).value();
  for (std::size_t i = 0; i < 4; ++i) {
    CHECK(final.schema().field(i)->type == single.schema().field(i)->type);
    CHECK(final.schema().field(i)->nullable == single.schema().field(i)->nullable);
  }
}

TEST_CASE("C++ runtime filter sinks and sources name a filter and a column of their input",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field line_fields[]  = {{"l_orderkey", DataType::int64, true},
                          {"l_suppkey", DataType::int64, true}};
  Field order_fields[] = {{"o_orderkey", DataType::int64, true},
                          {"o_custkey", DataType::int64, true}};
  auto lines           = split_scan("lineitem", line_fields);
  auto orders          = split_scan("orders", order_fields);

  // Two sources over one scan, each of another filter. A source keeps the columns of its input.
  auto waited = lines.runtime_filter_source(2, 1, FilterWait::build).value();
  CHECK(waited.node().kind() == PlanNodeKind::runtime_filter_source);
  CHECK(waited.node().input().value().kind() == PlanNodeKind::parquet_split_scan);
  auto nested = waited.runtime_filter_source(5, 0, FilterWait::never).value();
  CHECK(nested.node().input().value().kind() == PlanNodeKind::runtime_filter_source);
  CHECK(columns_of(nested) == "l_orderkey? l_suppkey?");

  // The sink of filter 5 lets its rows pass, with their columns, to the join that reads them.
  auto held = orders.runtime_filter_sink(5, 0).value();
  CHECK(held.node().kind() == PlanNodeKind::runtime_filter_sink);
  CHECK(held.node().input().value().kind() == PlanNodeKind::parquet_split_scan);
  CHECK(columns_of(held) == "o_orderkey? o_custkey?");
  std::size_t key[] = {0};
  auto joined = nested.hash_join(held, JoinType::inner, JoinBuildSide::right, key, key).value();
  CHECK(columns_of(joined) == "l_orderkey? l_suppkey? o_orderkey? o_custkey?");
  CHECK(describe(joined) ==
        "HashJoin inner [l_orderkey] = [o_orderkey] build=right\n"
        "├─ RuntimeFilterSource filter=5 column=l_orderkey wait=never\n"
        "│  └─ RuntimeFilterSource filter=2 column=l_suppkey wait=build\n"
        "│     └─ Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits\n"
        "└─ RuntimeFilterSink filter=5 column=o_orderkey\n"
        "   └─ Scan orders [o_orderkey, o_custkey]  shards=explicit_splits\n"
        "Output: \"l_orderkey\": Int64?, \"l_suppkey\": Int64?, \"o_orderkey\": Int64?, "
        "\"o_custkey\": Int64?\n");
  // A plan can hold a source and no sink of its filter.
  CHECK(describe(waited) ==
        "RuntimeFilterSource filter=2 column=l_suppkey wait=build\n"
        "└─ Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits\n"
        "Output: \"l_orderkey\": Int64?, \"l_suppkey\": Int64?\n");

  // A column the input has not, a wait that is neither of the two, and a terminal as the input.
  refused(orders.runtime_filter_sink(5, 2), "Runtime filter column is out of range");
  refused(lines.runtime_filter_source(5, 2, FilterWait::never),
          "Runtime filter column is out of range");
  refused(lines.runtime_filter_source(5, 0, static_cast<FilterWait>(2)),
          "Unknown runtime filter wait");
  auto const result = joined.output("result").value();
  CHECK_FALSE(Relation::from_node(result.node()).has_value());
}
