// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_test_macros.hpp>
#include <sirius-c/plan/plan.h>
#include <sirius/plan/plan.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace {
sirius::Plan build_plan()
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}};
  auto schema    = Schema::create(fields).value();
  auto scan      = PlanNode::scan_parquet("missing.parquet", schema).value();
  auto id        = scan.column(0).value();
  auto ten       = Expression::literal_int64(10).value();
  auto predicate = id.compare(Comparison::greater, ten).value();
  REQUIRE(predicate.type() == DataType::boolean);
  REQUIRE(predicate.nullable());
  return Plan::from_root(scan.filter(predicate).value()).value();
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
  auto plan = c_handle(sirius_plan_release, sirius_plan_from_root, filtered.get());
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
}  // namespace

TEST_CASE("A C++ plan and its inspected handles own their inputs", "[cpp_plan]")
{
  using namespace sirius;
  auto description = Plan::from_root(build_plan().root())->describe();
  REQUIRE(description.has_value());
  CHECK(*description == c_plan_description());
  auto root  = build_plan().root();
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
  auto scan  = build_plan().root().input().value();
  auto other = PlanNode::scan_parquet("other.parquet", scan.schema()).value();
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

TEST_CASE("C++ Parquet scans accept S3 locations and reject unsupported URIs", "[cpp_plan]")
{
  using namespace sirius;
  Field fields[]   = {{"id", DataType::int64, true}};
  auto schema      = Schema::create(fields).value();
  auto scan        = PlanNode::scan_parquet("S3://probe-bucket/data.parquet", schema).value();
  auto description = Plan::from_root(scan).value().describe().value();
  CHECK(description.contains("s3://<redacted>"));
  CHECK_FALSE(description.contains("probe-bucket"));
  CHECK_FALSE(description.contains("data.parquet"));

  auto invalid = PlanNode::scan_parquet("https://probe-bucket/data.parquet", schema);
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

TEST_CASE("A C++ project node over a file scan names the columns its expressions compute",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, true}, {"price", DataType::float64, false}};
  auto scan  = PlanNode::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  auto price = scan.column(1).value();
  NamedExpression columns[] = {{"id", scan.column(0).value()},
                               {"doubled", price.add(price).value()},
                               {"one", Expression::literal_int32(1).value()}};
  auto projected            = scan.project(columns).value();
  CHECK(projected.kind() == PlanNodeKind::project);
  CHECK(projected.input().value().kind() == PlanNodeKind::parquet_scan);
  // A column has its expression's type and nullability.
  CHECK(columns_of(projected) == "id? doubled one");
  CHECK(projected.schema().field(1).value().type == DataType::float64);
  CHECK(projected.schema().field(2).value().type == DataType::int32);
  CHECK(Plan::from_root(projected).value().describe().value() ==
        "e0 = $0\n"
        "e2 = $1\n"
        "e1 = e2 + e2\n"
        "e3 = 1\n"
        "Project [id := e0, doubled := e1, one := e3]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n");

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

TEST_CASE("A C++ aggregate over a file scan states the columns of each phase", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[] = {{"flag", DataType::string, false},
                    {"price", DataType::float64, false},
                    {"units", DataType::int64, true}};
  auto scan = PlanNode::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::sum, 1, "total"},
                        {AggregateFunction::avg, 1, "mean"},
                        {AggregateFunction::count, 2, "sold"}};

  // The key as the scan declares it, a sum and an average that a group without a value leaves
  // NULL, and a count that is never NULL. A partial average is its sum and its count.
  auto partial = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  CHECK(partial.kind() == PlanNodeKind::aggregate);
  CHECK(partial.input().value().kind() == PlanNodeKind::parquet_scan);
  CHECK(columns_of(partial) == "flag total? mean? mean.count sold");
  CHECK(partial.schema().field(3).value().type == DataType::int64);
  // The final phase reads each state at its column and gives the columns of a single phase.
  Measure merged[] = {{AggregateFunction::sum, 1, "total"},
                      {AggregateFunction::avg, 2, "mean"},
                      {AggregateFunction::count, 4, "sold"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  auto single      = scan.aggregate(AggregatePhase::single, keys, measures).value();
  CHECK(columns_of(final_rows) == "flag total? mean? sold");
  CHECK(columns_of(single) == columns_of(final_rows));
  CHECK(final_rows.schema().field(2).value().type == DataType::float64);
  CHECK(Plan::from_root(final_rows).value().describe().value() ==
        "Aggregate final keys=[flag] measures=[sum(total), avg(mean), count(sold)]\n"
        "└─ Aggregate partial keys=[flag] measures=[sum(price), avg(price), count(units)]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n");
  CHECK(columns_of(scan.aggregate(AggregatePhase::single, {}, measures).value()) ==
        "total? mean? sold");

  auto refused = [](const std::expected<PlanNode, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  Measure of_string[]   = {{AggregateFunction::sum, 0, "s"}};
  Measure of_int64[]    = {{AggregateFunction::avg, 2, "a"}};
  Measure of_float64[]  = {{AggregateFunction::count_star, 1, "c"}};
  Measure like_a_key[]  = {{AggregateFunction::count_star, 0, "flag"}};
  std::size_t twice[]   = {0, 0};
  std::size_t outside[] = {3};
  refused(scan.aggregate(AggregatePhase::partial, keys, of_string),
          "Measure column is not Int64 or Float64");
  refused(scan.aggregate(AggregatePhase::partial, keys, of_int64), "Average column is not Float64");
  refused(scan.aggregate(AggregatePhase::final, keys, of_float64), "Measure column is not Int64");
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
  auto scan = PlanNode::scan_parquet("missing.parquet", Schema::create(fields).value()).value();
  SortKey order[] = {{1, true}, {0, false, true}};
  auto sorted     = scan.sort(order).value();
  CHECK(sorted.kind() == PlanNodeKind::sort);
  CHECK(sorted.input().value().kind() == PlanNodeKind::parquet_scan);
  CHECK(columns_of(sorted) == "id? price");
  auto first = sorted.top_n(10, order).value();
  CHECK(first.kind() == PlanNodeKind::top_n);
  CHECK(first.input().value().kind() == PlanNodeKind::sort);
  CHECK(columns_of(first) == "id? price");
  CHECK(Plan::from_root(first).value().describe().value() ==
        "TopN 10 [price desc, id asc nulls first]\n"
        "└─ Sort [price desc, id asc nulls first]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n");

  auto refused = [](const std::expected<PlanNode, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  SortKey twice[]   = {{0}, {0, true}};
  SortKey outside[] = {{2}};
  refused(scan.sort({}), "Expected at least one sort key");
  refused(scan.sort(twice), "Duplicate sort key column");
  refused(scan.sort(outside), "Sort key column is out of range");
  refused(scan.top_n(0, order), "A top-N keeps at least one row");
  refused(scan.top_n(10, {}), "Expected at least one sort key");
  refused(scan.top_n(10, twice), "Duplicate sort key column");
  refused(scan.top_n(10, outside), "Sort key column is out of range");
}

TEST_CASE("A C++ hash join over file scans states the columns of each join type",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[] = {{"o_key", DataType::int64, false}, {"o_status", DataType::string, false}};
  Field line_fields[]  = {{"l_key", DataType::int64, true}, {"l_price", DataType::float64, false}};
  auto orders =
    PlanNode::scan_parquet("orders.parquet", Schema::create(order_fields).value()).value();
  auto lines =
    PlanNode::scan_parquet("lineitem.parquet", Schema::create(line_fields).value()).value();
  std::size_t key[] = {0};

  // The probe's columns, then the build's: a semi or an anti join keeps one side, and an outer
  // join makes the other side nullable.
  const std::pair<JoinType, std::string_view> expected[] = {
    {JoinType::inner, "o_key o_status l_key? l_price"},
    {JoinType::left_semi, "o_key o_status"},
    {JoinType::left, "o_key o_status l_key? l_price?"},
    {JoinType::right_semi, "l_key? l_price"},
    {JoinType::right_anti, "l_key? l_price"},
    {JoinType::null_aware_left_anti, "o_key o_status"},
    {JoinType::right, "o_key? o_status? l_key? l_price"}};
  for (auto const& [type, columns] : expected) {
    auto joined = orders.hash_join(lines, type, key, key).value();
    CHECK(joined.kind() == PlanNodeKind::hash_join);
    CHECK(columns_of(joined) == columns);
    CHECK(columns_of(joined.input().value()) == "o_key o_status");
    CHECK(columns_of(joined.build_input().value()) == "l_key? l_price");
  }

  auto refused = [](const std::expected<PlanNode, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  // Keys pair up by position and type, and a name is in the output one time.
  std::size_t text_key[] = {1};
  std::size_t outside[]  = {2};
  CHECK_FALSE(orders.hash_join(lines, JoinType::inner, key, {}).has_value());
  refused(orders.hash_join(lines, JoinType::inner, {}, {}),
          "Expected at least one pair of join keys");
  refused(orders.hash_join(lines, JoinType::inner, text_key, text_key), "Join key types differ");
  refused(orders.hash_join(lines, JoinType::inner, key, outside),
          "Join key column is out of range");
  refused(orders.hash_join(orders, JoinType::inner, key, key), "Duplicate output column name");
  CHECK(orders.hash_join(orders, JoinType::right_semi, key, key).has_value());

  // Without options the join builds no filter. A filter names a position in the key lists.
  auto const plain = orders.hash_join(lines, JoinType::inner, key, key).value();
  CHECK(Plan::from_root(plain).value().describe().value() ==
        "HashJoin inner [o_key] = build [l_key]\n"
        "├─ ParquetScan(path=\"orders.parquet\")\n"
        "└─ ParquetScan(path=\"lineitem.parquet\")\n");
  CHECK(Plan::from_root(orders.hash_join(lines, JoinType::inner, key, key, {}).value())
          .value()
          .describe()
          .value() == Plan::from_root(plain).value().describe().value());
  RuntimeFilter built[] = {{7, 0}};
  auto const filtering =
    orders.hash_join(lines, JoinType::left_semi, key, key, {.filters = built}).value();
  CHECK(Plan::from_root(filtering).value().describe().value().starts_with(
    "HashJoin left_semi [o_key] = build [l_key] builds=[rf7:l_key]\n"));
  // The wait is the scan's to state, a filter names a key, and an outer join builds none.
  RuntimeFilter waiting[]   = {{7, 0, FilterWait::build}};
  RuntimeFilter not_a_key[] = {{7, 1}};
  refused(orders.hash_join(lines, JoinType::inner, key, key, {.filters = waiting}),
          "A runtime filter states its wait on the scan that applies it");
  refused(orders.hash_join(lines, JoinType::inner, key, key, {.filters = not_a_key}),
          "Runtime filter column is out of range");
  refused(orders.hash_join(lines, JoinType::left, key, key, {.filters = built}),
          "A left join builds no runtime filter");
}

TEST_CASE("A C++ nested-loop join over file scans pairs its inputs", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[] = {{"o_key", DataType::int64, false}, {"o_status", DataType::string, false}};
  Field line_fields[]  = {{"l_key", DataType::int64, true}, {"l_price", DataType::float64, false}};
  auto orders =
    PlanNode::scan_parquet("orders.parquet", Schema::create(order_fields).value()).value();
  auto lines =
    PlanNode::scan_parquet("lineitem.parquet", Schema::create(line_fields).value()).value();

  // Each side's columns as that side declares them.
  auto pairs = orders.nested_loop_join(lines).value();
  CHECK(pairs.kind() == PlanNodeKind::nested_loop_join);
  CHECK(columns_of(pairs) == "o_key o_status l_key? l_price");
  CHECK(columns_of(pairs.input().value()) == "o_key o_status");
  CHECK(columns_of(pairs.build_input().value()) == "l_key? l_price");

  // The condition is a filter over the pairs. A filter has an input and no build input, and a
  // scan has neither.
  auto on_key = pairs.column(0).value().compare(Comparison::equal, pairs.column(2).value()).value();
  auto matched = pairs.filter(on_key).value();
  CHECK(matched.input().value().kind() == PlanNodeKind::nested_loop_join);
  CHECK_FALSE(matched.build_input().has_value());
  CHECK_FALSE(orders.input().has_value());
  CHECK_FALSE(orders.build_input().has_value());
  CHECK(Plan::from_root(matched).value().describe().value() ==
        "e1 = $0\n"
        "e2 = $2\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner\n"
        "   ├─ ParquetScan(path=\"orders.parquet\")\n"
        "   └─ ParquetScan(path=\"lineitem.parquet\")\n");
  // A join is a build input as any other node.
  std::size_t key[] = {0};
  auto over         = lines.hash_join(pairs, JoinType::left_semi, key, key).value();
  CHECK(over.build_input().value().kind() == PlanNodeKind::nested_loop_join);

  auto twice = orders.nested_loop_join(orders);
  REQUIRE_FALSE(twice.has_value());
  CHECK(twice.error().code == ErrorCode::invalid_argument);
  CHECK(twice.error().message == "Duplicate output column name");
}
