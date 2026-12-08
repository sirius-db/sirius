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

TEST_CASE("A C++ split scan reads named string columns from byte ranges", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"RainToday", DataType::string, true}};
  auto schema        = Schema::create(fields).value();
  ScanSplit splits[] = {{"part-0.parquet", 0, 100}, {"part-1.parquet", 4096, 100}};
  auto scan          = PlanNode::scan_parquet_splits("FILES", splits, schema).value();
  CHECK(scan.kind() == PlanNodeKind::parquet_split_scan);
  CHECK(scan.schema().field(0).value().type == DataType::string);
  CHECK(Plan::from_root(scan).value().describe().value() ==
        "Scan FILES [RainToday]  shards=explicit_splits\n");

  ScanSplit overlapping[] = {{"part-0.parquet", 0, 100}, {"part-0.parquet", 50, 100}};
  auto refused            = PlanNode::scan_parquet_splits("FILES", overlapping, schema);
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(PlanNode::scan_parquet_splits("FILES", {}, schema).has_value());
}

TEST_CASE("A C++ final aggregate reads the state of a partial one", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]       = {{"RainToday", DataType::string, true}};
  auto schema          = Schema::create(fields).value();
  ScanSplit splits[]   = {{"part-0.parquet", 0, 100}};
  auto scan            = PlanNode::scan_parquet_splits("FILES", splits, schema).value();
  std::size_t keys[]   = {0};
  Measure count[]      = {{AggregateFunction::count_star, 0, "cnt"}};
  auto partial         = scan.aggregate(AggregatePhase::partial, keys, count).value();
  Measure merged[]     = {{AggregateFunction::count_star, 1, "cnt"}};
  auto final_aggregate = partial.aggregate(AggregatePhase::final, keys, merged).value();
  CHECK(final_aggregate.kind() == PlanNodeKind::aggregate);
  CHECK(final_aggregate.input().value().kind() == PlanNodeKind::aggregate);
  CHECK(final_aggregate.schema().size() == 2);
  CHECK(final_aggregate.schema().field(1).value().type == DataType::int64);
  CHECK(Plan::from_root(final_aggregate).value().describe().value() ==
        "Aggregate final keys=[RainToday] measures=[count(*)]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[count(*)]\n"
        "   └─ Scan FILES [RainToday]  shards=explicit_splits\n");

  // The key column holds strings, so it is not a state a final count can merge.
  Measure wrong[] = {{AggregateFunction::count_star, 0, "cnt"}};
  auto refused    = partial.aggregate(AggregatePhase::final, keys, wrong);
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);

  // Keys and no measure: the distinct keys, which are also the state between the phases.
  auto distinct = scan.aggregate(AggregatePhase::partial, keys, {})
                    .value()
                    .aggregate(AggregatePhase::final, keys, {})
                    .value();
  REQUIRE(distinct.schema().size() == 1);
  CHECK(distinct.schema().field(0).value().name == "RainToday");
  CHECK(Plan::from_root(distinct).value().describe().value() ==
        "Aggregate final keys=[RainToday] measures=[]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[]\n"
        "   └─ Scan FILES [RainToday]  shards=explicit_splits\n");
  CHECK(scan.aggregate(AggregatePhase::single, keys, {}).has_value());
  CHECK_FALSE(scan.aggregate(AggregatePhase::single, {}, {}).has_value());
}

TEST_CASE("C++ instance plans print the stages of the target plan", "[cpp_plan][plan]")
{
  using namespace sirius;
  auto frag2 = WorkerSet::create("frag2", 4).value();
  auto frag1 = WorkerSet::create("frag1", 2).value();
  auto frag0 = WorkerSet::create("frag0", 1).value();
  CHECK(frag2.size() == 4);

  Field fields[]     = {{"RainToday", DataType::string, true}};
  auto schema        = Schema::create(fields).value();
  ScanSplit splits[] = {{"part-0.parquet", 0, 100}};
  std::size_t keys[] = {0};

  Measure count[] = {{AggregateFunction::count_star, 0, "cnt"}};
  auto partial    = PlanNode::scan_parquet_splits("weather", splits, schema)
                   .value()
                   .aggregate(AggregatePhase::partial, keys, count)
                   .value();
  auto s1 =
    Plan::create_instance(frag2.at(2), partial.exchange_sink(1, Exchange::hash({0}, frag1)).value())
      .value();
  CHECK(s1.worker() == 2);
  CHECK(s1.root().kind() == PlanNodeKind::exchange_sink);

  Measure merged[] = {{AggregateFunction::count_star, 1, "cnt"}};
  auto final_aggregate =
    PlanNode::exchange_source(1, partial.schema(), Exchange::hash({0}, frag1), frag2)
      .value()
      .aggregate(AggregatePhase::final, keys, merged)
      .value();
  auto s2 = Plan::create_instance(frag1.at(1),
                                  final_aggregate.exchange_sink(2, Exchange::gather(frag0)).value())
              .value();

  auto source =
    PlanNode::exchange_source(2, final_aggregate.schema(), Exchange::gather(frag0), frag1).value();
  CHECK(source.kind() == PlanNodeKind::exchange_source);
  CHECK_FALSE(source.input().has_value());
  auto s3 = Plan::create_instance(frag0.at(0), source.output("result").value()).value();
  CHECK(s3.root().kind() == PlanNodeKind::output);

  // The stage lines of the target plan, in the notation of the joined view.
  CHECK(s1.describe().value() + s2.describe().value() + s3.describe().value() ==
        "Stage S1 instance frag2#2\n"
        "ExchangeSink x1 hash(RainToday) -> frag1[2]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[count(*)]\n"
        "   └─ Scan weather [RainToday]  shards=explicit_splits\n"
        "Stage S2 instance frag1#1\n"
        "ExchangeSink x2 gather -> frag0[1]\n"
        "└─ Aggregate final keys=[RainToday] measures=[count(*)]\n"
        "   └─ ExchangeSource x1 hash(RainToday) <- S1 senders=frag2[4]\n"
        "Stage S:result instance frag0#0\n"
        "Output \"result\"\n"
        "└─ ExchangeSource x2 gather <- S2 senders=frag1[2]\n");

  CHECK_FALSE(Plan::from_root(source).value().worker().has_value());
  auto outside = Plan::create_instance(frag0.at(1), source.output("result").value());
  REQUIRE_FALSE(outside.has_value());
  CHECK(outside.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(Plan::create_instance(frag0.at(0), source).has_value());
  CHECK_FALSE(final_aggregate.exchange_sink(2, Exchange::gather(frag1)).has_value());
  // An exchange source states the exchange as its sink does and is refused as its sink is: a
  // gather to one worker, and a hash on a column of the schema that arrives.
  auto const arriving = final_aggregate.schema();
  auto wide           = PlanNode::exchange_source(2, arriving, Exchange::gather(frag1), frag1);
  REQUIRE_FALSE(wide.has_value());
  CHECK(wide.error().code == ErrorCode::invalid_argument);
  CHECK(wide.error().message == "A gather exchange has one target worker");
  CHECK_FALSE(PlanNode::exchange_source(2, arriving, Exchange::hash({}, frag1), frag1).has_value());
  CHECK_FALSE(
    PlanNode::exchange_source(2, arriving, Exchange::hash({2}, frag1), frag1).has_value());
  CHECK_FALSE(
    PlanNode::exchange_source(2, arriving, Exchange::hash({0, 0}, frag1), frag1).has_value());
  // It prints the mode of its exchange.
  auto const copies =
    PlanNode::exchange_source(7, arriving, Exchange::broadcast(frag1), frag0).value();
  CHECK(Plan::from_root(copies).value().describe().value() ==
        "ExchangeSource x7 broadcast <- S7 senders=frag0[1]\n");
  auto const hashed =
    PlanNode::exchange_source(8, arriving, Exchange::hash({1, 0}, frag1), frag2).value();
  CHECK(Plan::from_root(hashed).value().describe().value() ==
        "ExchangeSource x8 hash(cnt, RainToday) <- S8 senders=frag2[4]\n");
  CHECK_FALSE(WorkerSet::create("frag9", 0).has_value());
}

TEST_CASE("C++ expressions and a project node state the leaf of TPC-H query 6", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"l_extendedprice", DataType::float64, false},
                        {"l_discount", DataType::float64, true},
                        {"l_shipdate", DataType::date32, false},
                        {"l_shipmode", DataType::string, false}};
  ScanSplit splits[] = {{"lineitem.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(fields).value()).value();
  auto shipdate = scan.column(2).value();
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
  CHECK(projected.kind() == PlanNodeKind::project);
  CHECK(projected.input().value().kind() == PlanNodeKind::filter);
  CHECK(projected.schema().size() == 2);
  CHECK(projected.schema().field(0).value().name == "revenue");
  CHECK(projected.schema().field(0).value().type == DataType::float64);
  CHECK(projected.schema().field(0).value().nullable);
  CHECK(projected.schema().field(1).value().type == DataType::string);

  // A sum of Float64 is Float64, and an aggregate needs no key.
  Measure sum[] = {{AggregateFunction::sum, 0, "revenue"}};
  auto partial  = projected.aggregate(AggregatePhase::partial, {}, sum).value();
  CHECK(partial.schema().field(0).value().type == DataType::float64);
  CHECK(Plan::from_root(partial).value().describe().value() ==
        "e2 = $0\n"
        "e4 = 1\n"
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
        "Aggregate partial keys=[] measures=[sum(revenue)]\n"
        "└─ Project [revenue := e0, l_shipmode := e6]\n"
        "   └─ Filter(e7)\n"
        "      └─ Scan lineitem [l_extendedprice, l_discount, l_shipdate, l_shipmode]  "
        "shards=explicit_splits\n");

  // Operands are not coerced, a connective takes Booleans, and an expression belongs to one node.
  auto refused = rows.column(0).value().mul(rows.column(2).value());
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(rows.column(0).value().add(Expression::literal_int64(1).value()).has_value());
  CHECK_FALSE(shipdate.and_(shipdate).has_value());
  CHECK_FALSE(scan.project(columns).has_value());
  CHECK_FALSE(rows.project({}).has_value());
  NamedExpression twice[] = {{"a", rows.column(0).value()}, {"a", rows.column(1).value()}};
  CHECK_FALSE(rows.project(twice).has_value());
  CHECK_FALSE(Expression::literal_float64(std::numeric_limits<double>::infinity()).has_value());
  CHECK_FALSE(Expression::literal_string(std::string_view("a\0b", 3)).has_value());
  Measure count[] = {{AggregateFunction::count_star, 0, "cnt"}};
  CHECK_FALSE(projected.aggregate(AggregatePhase::final, {}, count).has_value());
}

TEST_CASE("A C++ average keeps a sum and a count between its phases, and a sort keeps the schema",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"flag", DataType::string, true}, {"price", DataType::float64, true}};
  ScanSplit splits[] = {{"lineitem.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(fields).value()).value();
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::avg, 1, "avg_price"},
                        {AggregateFunction::count_star, 0, "rows"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  REQUIRE(partial.schema().size() == 4);
  CHECK(partial.schema().field(1).value().name == "avg_price");
  CHECK(partial.schema().field(1).value().type == DataType::float64);
  CHECK(partial.schema().field(2).value().name == "avg_price.count");
  CHECK(partial.schema().field(2).value().type == DataType::int64);
  CHECK(partial.schema().field(3).value().name == "rows");

  // The final phase reads the sum at its column and the count after it, and gives one column.
  Measure merged[] = {{AggregateFunction::avg, 1, "avg_price"},
                      {AggregateFunction::count_star, 3, "rows"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  REQUIRE(final_rows.schema().size() == 3);
  CHECK(final_rows.schema().field(1).value().type == DataType::float64);
  Measure no_count[] = {{AggregateFunction::avg, 3, "avg_price"}};
  CHECK_FALSE(partial.aggregate(AggregatePhase::final, keys, no_count).has_value());
  Measure of_string[] = {{AggregateFunction::avg, 0, "avg_flag"}};
  CHECK_FALSE(scan.aggregate(AggregatePhase::partial, {}, of_string).has_value());

  SortKey order[] = {{0}, {1, true, true}};
  auto sorted     = final_rows.sort(order).value();
  CHECK(sorted.kind() == PlanNodeKind::sort);
  CHECK(sorted.schema().size() == 3);
  CHECK(Plan::from_root(sorted).value().describe().value() ==
        "Sort [flag asc, avg_price desc nulls first]\n"
        "└─ Aggregate final keys=[flag] measures=[avg(avg_price), count(*)]\n"
        "   └─ Aggregate partial keys=[flag] measures=[avg(price), count(*)]\n"
        "      └─ Scan lineitem [flag, price]  shards=explicit_splits\n");
  CHECK_FALSE(final_rows.sort({}).has_value());
  SortKey twice[] = {{0}, {0, true}};
  CHECK_FALSE(final_rows.sort(twice).has_value());
  SortKey outside[] = {{3}};
  CHECK_FALSE(final_rows.sort(outside).has_value());
}

TEST_CASE("A C++ min and max have their column's type in every phase", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"part", DataType::int64, true},
                        {"cost", DataType::float64, true},
                        {"size", DataType::int32, true}};
  ScanSplit splits[] = {{"partsupp.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("partsupp", splits, Schema::create(fields).value()).value();
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::min, 1, "least"}, {AggregateFunction::max, 1, "most"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, keys, measures).value();
  REQUIRE(partial.schema().size() == 3);
  CHECK(partial.schema().field(1).value().name == "least");
  CHECK(partial.schema().field(1).value().type == DataType::float64);
  CHECK(partial.schema().field(2).value().type == DataType::float64);

  // Each state is one column, which the final phase reads at its position.
  Measure merged[] = {{AggregateFunction::min, 1, "least"}, {AggregateFunction::max, 2, "most"}};
  auto final_rows  = partial.aggregate(AggregatePhase::final, keys, merged).value();
  CHECK(final_rows.schema().size() == 3);
  auto single = scan.aggregate(AggregatePhase::single, keys, measures).value();
  CHECK(single.schema().field(2).value().name == "most");
  CHECK(Plan::from_root(final_rows).value().describe().value() ==
        "Aggregate final keys=[part] measures=[min(least), max(most)]\n"
        "└─ Aggregate partial keys=[part] measures=[min(cost), max(cost)]\n"
        "   └─ Scan partsupp [part, cost, size]  shards=explicit_splits\n");
  Measure of_int32[] = {{AggregateFunction::max, 2, "largest"}};
  CHECK_FALSE(scan.aggregate(AggregatePhase::partial, keys, of_int32).has_value());
}

TEST_CASE("A C++ count of a CASE without a value states the late lines of TPC-H query 21",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"l_orderkey", DataType::int64, true},
                        {"l_suppkey", DataType::int64, false},
                        {"l_commitdate", DataType::date32, true},
                        {"l_receiptdate", DataType::date32, true}};
  ScanSplit splits[] = {{"lineitem.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(fields).value()).value();
  auto none = Expression::literal_null(DataType::int64).value();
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
  auto partial =
    scan.project(columns).value().aggregate(AggregatePhase::partial, keys, measures).value();
  CHECK(partial.schema().field(1).value().type == DataType::int64);
  CHECK_FALSE(partial.schema().field(1).value().nullable);
  // The state is the count, which the final phase reads at its position.
  auto final_rows = partial.aggregate(AggregatePhase::final, keys, measures).value();
  CHECK_FALSE(final_rows.schema().field(1).value().nullable);
  CHECK(Plan::from_root(final_rows).value().describe().value() ==
        "e0 = $0\n"
        "e3 = $3\n"
        "e4 = $2\n"
        "e2 = e3 > e4\n"
        "e5 = $1\n"
        "e6 = NULL\n"
        "e1 = CASE WHEN e2 THEN e5 ELSE e6 END\n"
        "Aggregate final keys=[l_orderkey] measures=[count(late_lines)]\n"
        "└─ Aggregate partial keys=[l_orderkey] measures=[count(late_supplier)]\n"
        "   └─ Project [l_orderkey := e0, late_supplier := e1]\n"
        "      └─ Scan lineitem [l_orderkey, l_suppkey, l_commitdate, l_receiptdate]  "
        "shards=explicit_splits\n");

  // No count of a Date, no NULL of an unknown type, and no CASE between two types.
  Measure of_date[] = {{AggregateFunction::count, 2, "dates"}};
  CHECK_FALSE(scan.aggregate(AggregatePhase::partial, keys, of_date).has_value());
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
  ScanSplit splits[] = {{"orders.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(fields).value()).value();
  std::size_t keys[] = {2, 0};
  Measure measures[] = {{AggregateFunction::avg, 1, "avg_price"},
                        {AggregateFunction::count_star, 0, "rows"}};
  auto single        = scan.aggregate(AggregatePhase::single, keys, measures).value();
  // The average is one column, as a final aggregate gives it.
  REQUIRE(single.schema().size() == 4);
  CHECK(single.schema().field(0).value().type == DataType::int32);
  CHECK(single.schema().field(2).value().name == "avg_price");
  CHECK(single.schema().field(2).value().type == DataType::float64);
  CHECK(single.schema().field(3).value().type == DataType::int64);

  auto zero     = Expression::literal_int32(0).value();
  auto priority = single.column(0).value();
  CHECK(zero.type() == DataType::int32);
  CHECK_FALSE(zero.nullable());
  auto kept = single.filter(priority.compare(Comparison::equal, zero).value()).value();
  CHECK(Plan::from_root(kept).value().describe().value() ==
        "e1 = $0\n"
        "e2 = 0\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Aggregate single keys=[priority, flag] measures=[avg(price), count(*)]\n"
        "   └─ Scan orders [flag, price, priority]  shards=explicit_splits\n");
  CHECK_FALSE(
    priority.compare(Comparison::equal, Expression::literal_int64(0).value()).has_value());
  CHECK_FALSE(priority.add(zero).has_value());
  Measure of_int32[] = {{AggregateFunction::sum, 2, "total"}};
  CHECK_FALSE(scan.aggregate(AggregatePhase::single, {}, of_int32).has_value());

  // Join keys are of one type: an Int32 key joins an Int32 key.
  Field other_fields[] = {{"level", DataType::int32, true}, {"count", DataType::int64, true}};
  auto other =
    PlanNode::scan_parquet_splits("levels", splits, Schema::create(other_fields).value()).value();
  std::size_t priority_key[] = {2};
  std::size_t level_key[]    = {0};
  std::size_t count_key[]    = {1};
  CHECK(scan.hash_join(other, JoinType::inner, priority_key, level_key).has_value());
  CHECK_FALSE(scan.hash_join(other, JoinType::inner, priority_key, count_key).has_value());
  SortKey order[] = {{0, true}};
  CHECK(single.sort(order).has_value());
  CHECK(
    single.exchange_sink(1, Exchange::hash({0}, WorkerSet::create("next", 2).value())).has_value());
}

TEST_CASE("A C++ top-N keeps the schema and states its limit and keys", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"flag", DataType::string, true}, {"price", DataType::float64, true}};
  ScanSplit splits[] = {{"lineitem.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(fields).value()).value();
  SortKey order[] = {{1, true}, {0, false, true}};
  auto first      = scan.top_n(100, order).value();
  CHECK(first.kind() == PlanNodeKind::top_n);
  CHECK(first.schema().size() == 2);
  CHECK(first.input().value().kind() == PlanNodeKind::parquet_split_scan);
  CHECK(Plan::from_root(first).value().describe().value() ==
        "TopN 100 [price desc, flag asc nulls first]\n"
        "└─ Scan lineitem [flag, price]  shards=explicit_splits\n");

  CHECK_FALSE(scan.top_n(0, order).has_value());
  CHECK_FALSE(scan.top_n(100, {}).has_value());
  SortKey twice[] = {{0}, {0, true}};
  CHECK_FALSE(scan.top_n(100, twice).has_value());
  SortKey outside[] = {{2}};
  CHECK_FALSE(scan.top_n(100, outside).has_value());
  CHECK_FALSE(first.output("result").value().top_n(100, order).has_value());
}

TEST_CASE("A C++ hash join keeps its probe and build sides, and a choice picks by a condition",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[]     = {{"o_orderkey", DataType::int64, false},
                              {"o_orderpriority", DataType::string, true}};
  Field line_fields[]      = {{"l_orderkey", DataType::int64, false},
                              {"l_shipmode", DataType::string, true}};
  ScanSplit order_splits[] = {{"orders.parquet", 0, 100}};
  ScanSplit line_splits[]  = {{"lineitem.parquet", 0, 100}};
  auto orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  auto lines =
    PlanNode::scan_parquet_splits("lineitem", line_splits, Schema::create(line_fields).value())
      .value();
  std::size_t key[] = {0};
  auto joined       = orders.hash_join(lines, JoinType::inner, key, key).value();
  CHECK(joined.kind() == PlanNodeKind::hash_join);
  REQUIRE(joined.schema().size() == 4);
  CHECK(joined.schema().field(1).value().name == "o_orderpriority");
  CHECK(joined.schema().field(2).value().name == "l_orderkey");
  CHECK(joined.input().value().schema().field(0).value().name == "o_orderkey");
  CHECK(joined.build_input().value().schema().field(0).value().name == "l_orderkey");
  CHECK_FALSE(orders.build_input().has_value());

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
  CHECK(Plan::from_root(joined.project(columns).value()).value().describe().value() ==
        "e0 = $3\n"
        "e3 = $1\n"
        "e4 = \"1-URGENT\"\n"
        "e2 = e3 = e4\n"
        "e5 = 1\n"
        "e6 = 0\n"
        "e1 = CASE WHEN e2 THEN e5 ELSE e6 END\n"
        "Project [l_shipmode := e0, high := e1]\n"
        "└─ HashJoin inner [o_orderkey] = build [l_orderkey]\n"
        "   ├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "   └─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n");

  // Keys pair up by position and type, and a column name belongs to one side.
  std::size_t text_key[] = {1};
  CHECK_FALSE(orders.hash_join(lines, JoinType::inner, key, {}).has_value());
  CHECK_FALSE(orders.hash_join(lines, JoinType::inner, {}, {}).has_value());
  CHECK_FALSE(orders.hash_join(lines, JoinType::inner, key, text_key).has_value());
  CHECK_FALSE(orders.hash_join(orders, JoinType::inner, key, key).has_value());

  // A left semi join gives the orders that have a line: the probe's columns, so the build's
  // names may be the probe's.
  auto with_lines = orders.hash_join(lines, JoinType::left_semi, key, key).value();
  CHECK(with_lines.kind() == PlanNodeKind::hash_join);
  REQUIRE(with_lines.schema().size() == 2);
  CHECK(with_lines.schema().field(1).value().name == "o_orderpriority");
  CHECK(with_lines.build_input().value().schema().field(0).value().name == "l_orderkey");
  CHECK(Plan::from_root(with_lines).value().describe().value() ==
        "HashJoin left_semi [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n");
  CHECK(orders.hash_join(orders, JoinType::left_semi, key, key).has_value());
  auto unknown = orders.hash_join(lines, static_cast<JoinType>(0), key, key);
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().code == ErrorCode::invalid_argument);
  CHECK(unknown.error().message == "Unknown join type");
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
  ScanSplit splits[]      = {{"part-0.parquet", 0, 100}};
  auto customer =
    PlanNode::scan_parquet_splits("customer", splits, Schema::create(customer_fields).value())
      .value();
  auto orders =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(order_fields).value()).value();
  // A NOT LIKE is the opposite of a LIKE: NULL where the comment is.
  auto plain = orders.column(2).value().like("%special%requests%").value().not_().value();
  CHECK(plain.type() == DataType::boolean);
  CHECK(plain.nullable());
  std::size_t key[] = {0};
  Measure count[]   = {{AggregateFunction::count, 1, "cnt"}};
  auto counts = orders.filter(plain).value().aggregate(AggregatePhase::single, key, count).value();
  CHECK_FALSE(counts.schema().field(1).value().nullable);

  // Every customer, with the count of its orders or a NULL: the build's columns are nullable.
  auto joined = customer.hash_join(counts, JoinType::left, key, key).value();
  REQUIRE(joined.schema().size() == 3);
  CHECK_FALSE(joined.schema().field(0).value().nullable);
  CHECK(joined.schema().field(1).value().nullable);
  CHECK(joined.schema().field(2).value().name == "cnt");
  CHECK(joined.schema().field(2).value().nullable);
  auto missing = joined.column(2).value().is_null().value();
  CHECK(missing.type() == DataType::boolean);
  CHECK_FALSE(missing.nullable());
  auto c_count =
    missing.case_(Expression::literal_int64(0).value(), joined.column(2).value()).value();
  NamedExpression columns[] = {{"c_custkey", joined.column(0).value()}, {"c_count", c_count}};
  CHECK(Plan::from_root(joined.project(columns).value()).value().describe().value() ==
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
        "└─ HashJoin left [c_custkey] = build [o_custkey]\n"
        "   ├─ Scan customer [c_custkey]  shards=explicit_splits\n"
        "   └─ Aggregate single keys=[o_custkey] measures=[count(o_orderkey)]\n"
        "      └─ Filter(e6)\n"
        "         └─ Scan orders [o_custkey, o_orderkey, o_comment]  shards=explicit_splits\n");

  // Only a Boolean has an opposite, a left outer join builds no runtime filter, and the names
  // of its build side are in its output.
  auto refused = orders.column(1).value().not_();
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK(refused.error().message == "Not input is not Boolean");
  RuntimeFilter built[] = {{5, 0}};
  auto filtering        = customer.hash_join(counts, JoinType::left, key, key, {.filters = built});
  REQUIRE_FALSE(filtering.has_value());
  CHECK(filtering.error().code == ErrorCode::invalid_argument);
  CHECK(filtering.error().message == "A left join builds no runtime filter");
  CHECK_FALSE(customer.hash_join(customer, JoinType::left, key, key).has_value());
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
  ScanSplit splits[]      = {{"part-0.parquet", 0, 100}};
  auto partsupp =
    PlanNode::scan_parquet_splits("partsupp", splits, Schema::create(partsupp_fields).value())
      .value();
  auto supplier =
    PlanNode::scan_parquet_splits("supplier", splits, Schema::create(supplier_fields).value())
      .value();
  // An Int32 compares with a Float64 as a Float64.
  auto available = partsupp.column(1).value().cast(DataType::float64).value();
  CHECK(available.type() == DataType::float64);
  CHECK(available.nullable());
  auto enough =
    partsupp.filter(available.compare(Comparison::greater, partsupp.column(2).value()).value())
      .value();

  // The suppliers that have such a part, one time each: the build's columns only.
  std::size_t key[] = {0};
  auto joined       = enough.hash_join(supplier, JoinType::right_semi, key, key).value();
  REQUIRE(joined.schema().size() == 2);
  CHECK(joined.schema().field(0).value().name == "s_suppkey");
  CHECK_FALSE(joined.schema().field(0).value().nullable);
  CHECK(joined.schema().field(1).value().name == "s_name");
  CHECK(Plan::from_root(joined).value().describe().value() ==
        "e2 = $1\n"
        "e1 = CAST(e2 AS Float64)\n"
        "e3 = $2\n"
        "e0 = e1 > e3\n"
        "HashJoin right_semi [ps_suppkey] = build [s_suppkey]\n"
        "├─ Filter(e0)\n"
        "│  └─ Scan partsupp [ps_suppkey, ps_availqty, half_quantity]  shards=explicit_splits\n"
        "└─ Scan supplier [s_suppkey, s_name]  shards=explicit_splits\n");

  // Only an Int32 or an Int64 is cast, and only to a Float64; a right semi join builds no
  // runtime filter.
  auto refused = partsupp.column(2).value().cast(DataType::float64);
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK(refused.error().message == "Cast input is not Int32 or Int64");
  auto narrowed = partsupp.column(0).value().cast(DataType::int32);
  REQUIRE_FALSE(narrowed.has_value());
  CHECK(narrowed.error().message == "Cast type is not Float64");
  RuntimeFilter built[] = {{5, 0}};
  auto filtering = enough.hash_join(supplier, JoinType::right_semi, key, key, {.filters = built});
  REQUIRE_FALSE(filtering.has_value());
  CHECK(filtering.error().code == ErrorCode::invalid_argument);
  CHECK(filtering.error().message == "A right semi join builds no runtime filter");
}

TEST_CASE("A C++ null-aware left anti join states the NOT IN of TPC-H query 16", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field partsupp_fields[] = {{"ps_suppkey", DataType::int64, true},
                             {"p_brand", DataType::string, true}};
  Field supplier_fields[] = {{"s_suppkey", DataType::int64, true},
                             {"s_comment", DataType::string, true}};
  ScanSplit splits[]      = {{"part-0.parquet", 0, 100}};
  auto partsupp =
    PlanNode::scan_parquet_splits("partsupp", splits, Schema::create(partsupp_fields).value())
      .value();
  auto supplier =
    PlanNode::scan_parquet_splits("supplier", splits, Schema::create(supplier_fields).value())
      .value();
  auto complaints =
    supplier.filter(supplier.column(1).value().like("%Customer%Complaints%").value()).value();

  // The rows whose supplier is NOT IN the complaints: the probe's columns only.
  std::size_t key[] = {0};
  auto kept = partsupp.hash_join(complaints, JoinType::null_aware_left_anti, key, key).value();
  REQUIRE(kept.schema().size() == 2);
  CHECK(kept.schema().field(0).value().name == "ps_suppkey");
  CHECK(kept.schema().field(1).value().name == "p_brand");
  CHECK(Plan::from_root(kept).value().describe().value() ==
        "e1 = $1\n"
        "e0 = e1 LIKE \"%Customer%Complaints%\"\n"
        "HashJoin null_aware_left_anti [ps_suppkey] = build [s_suppkey]\n"
        "├─ Scan partsupp [ps_suppkey, p_brand]  shards=explicit_splits\n"
        "└─ Filter(e0)\n"
        "   └─ Scan supplier [s_suppkey, s_comment]  shards=explicit_splits\n");

  // It has one key and builds no runtime filter.
  std::size_t both[] = {0, 1};
  auto paired        = partsupp.hash_join(complaints, JoinType::null_aware_left_anti, both, both);
  REQUIRE_FALSE(paired.has_value());
  CHECK(paired.error().code == ErrorCode::invalid_argument);
  CHECK(paired.error().message == "A null-aware left anti join has one key");
  RuntimeFilter built[] = {{5, 0}};
  auto filtering =
    partsupp.hash_join(complaints, JoinType::null_aware_left_anti, key, key, {.filters = built});
  REQUIRE_FALSE(filtering.has_value());
  CHECK(filtering.error().code == ErrorCode::invalid_argument);
  CHECK(filtering.error().message == "A null-aware left anti join builds no runtime filter");
}

TEST_CASE("A C++ right anti join and a substring state the customers of TPC-H query 22",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[]    = {{"o_custkey", DataType::int64, true}};
  Field customer_fields[] = {{"c_custkey", DataType::int64, false},
                             {"c_phone", DataType::string, true},
                             {"c_acctbal", DataType::float64, true}};
  ScanSplit splits[]      = {{"part-0.parquet", 0, 100}};
  auto orders =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(order_fields).value()).value();
  auto customer =
    PlanNode::scan_parquet_splits("customer", splits, Schema::create(customer_fields).value())
      .value();
  // The first two characters of the phone number.
  auto country_code = customer.column(1).value().substring(1, 2).value();
  CHECK(country_code.type() == DataType::string);
  CHECK(country_code.nullable());
  auto in_country =
    customer
      .filter(
        country_code.compare(Comparison::equal, Expression::literal_string("13").value()).value())
      .value();

  // The customers that have no order: the build's columns only.
  std::size_t key[] = {0};
  auto joined       = orders.hash_join(in_country, JoinType::right_anti, key, key).value();
  REQUIRE(joined.schema().size() == 3);
  CHECK(joined.schema().field(0).value().name == "c_custkey");
  CHECK_FALSE(joined.schema().field(0).value().nullable);
  CHECK(joined.schema().field(2).value().name == "c_acctbal");
  CHECK(Plan::from_root(joined).value().describe().value() ==
        "e2 = $1\n"
        "e1 = substring(e2, 1, 2)\n"
        "e3 = \"13\"\n"
        "e0 = e1 = e3\n"
        "HashJoin right_anti [o_custkey] = build [c_custkey]\n"
        "├─ Scan orders [o_custkey]  shards=explicit_splits\n"
        "└─ Filter(e0)\n"
        "   └─ Scan customer [c_custkey, c_phone, c_acctbal]  shards=explicit_splits\n");

  // Only a String has a substring, from its first character on; a right anti join builds no
  // runtime filter.
  auto refused = customer.column(0).value().substring(1, 2);
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK(refused.error().message == "Substring input is not String");
  auto before = customer.column(1).value().substring(0, 2);
  REQUIRE_FALSE(before.has_value());
  CHECK(before.error().message == "Substring start is less than 1");
  auto shorter = customer.column(1).value().substring(1, -1);
  REQUIRE_FALSE(shorter.has_value());
  CHECK(shorter.error().message == "Substring length is less than 0");
  RuntimeFilter built[] = {{5, 0}};
  auto filtering = orders.hash_join(in_country, JoinType::right_anti, key, key, {.filters = built});
  REQUIRE_FALSE(filtering.has_value());
  CHECK(filtering.error().code == ErrorCode::invalid_argument);
  CHECK(filtering.error().message == "A right anti join builds no runtime filter");
}

TEST_CASE("A C++ right outer join states the customers of TPC-H query 13 with orders probing",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field order_fields[]    = {{"o_custkey", DataType::int64, false},
                             {"o_orderkey", DataType::int64, false}};
  Field customer_fields[] = {{"c_custkey", DataType::int64, false}};
  ScanSplit splits[]      = {{"part-0.parquet", 0, 100}};
  auto orders =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(order_fields).value()).value();
  auto customer =
    PlanNode::scan_parquet_splits("customer", splits, Schema::create(customer_fields).value())
      .value();

  // Every customer, with each of its orders or NULLs: the probe's columns are nullable, and the
  // count of the order keys, which skips the NULLs, is 0 for a customer without an order.
  std::size_t key[] = {0};
  auto joined       = orders.hash_join(customer, JoinType::right, key, key).value();
  REQUIRE(joined.schema().size() == 3);
  CHECK(joined.schema().field(0).value().nullable);
  CHECK(joined.schema().field(1).value().name == "o_orderkey");
  CHECK(joined.schema().field(1).value().nullable);
  CHECK(joined.schema().field(2).value().name == "c_custkey");
  CHECK_FALSE(joined.schema().field(2).value().nullable);
  std::size_t customer_key[] = {2};
  Measure count[]            = {{AggregateFunction::count, 1, "c_count"}};
  auto counts = joined.aggregate(AggregatePhase::single, customer_key, count).value();
  CHECK(Plan::from_root(counts).value().describe().value() ==
        "Aggregate single keys=[c_custkey] measures=[count(o_orderkey)]\n"
        "└─ HashJoin right [o_custkey] = build [c_custkey]\n"
        "   ├─ Scan orders [o_custkey, o_orderkey]  shards=explicit_splits\n"
        "   └─ Scan customer [c_custkey]  shards=explicit_splits\n");

  // A right outer join builds no runtime filter, and the names of both sides are in its output.
  RuntimeFilter built[] = {{5, 0}};
  auto filtering        = orders.hash_join(customer, JoinType::right, key, key, {.filters = built});
  REQUIRE_FALSE(filtering.has_value());
  CHECK(filtering.error().code == ErrorCode::invalid_argument);
  CHECK(filtering.error().message == "A right join builds no runtime filter");
  CHECK_FALSE(orders.hash_join(orders, JoinType::right, key, key).has_value());
}

TEST_CASE("A C++ nested-loop join and a filter over it state the HAVING of TPC-H query 11",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field sum_fields[] = {{"ps_partkey", DataType::int64, true}, {"value", DataType::float64, true}};
  Field total_fields[] = {{"total", DataType::float64, true}};
  ScanSplit splits[]   = {{"part-0.parquet", 0, 100}};
  auto sums =
    PlanNode::scan_parquet_splits("sums", splits, Schema::create(sum_fields).value()).value();
  auto total =
    PlanNode::scan_parquet_splits("total", splits, Schema::create(total_fields).value()).value();

  // Each sum with the total: the probe's columns, then the build's.
  auto pairs = sums.nested_loop_join(total).value();
  CHECK(pairs.kind() == PlanNodeKind::nested_loop_join);
  CHECK(pairs.input().value().schema().size() == 2);
  CHECK(pairs.build_input().value().schema().size() == 1);
  REQUIRE(pairs.schema().size() == 3);
  CHECK(pairs.schema().field(1).value().name == "value");
  CHECK(pairs.schema().field(2).value().name == "total");

  // The sums above a part of the total: the condition is a filter over the pairs.
  auto part = Expression::literal_float64(0.0001).value();
  auto above =
    pairs.column(1).value().compare(Comparison::greater, pairs.column(2).value().mul(part).value());
  auto kept = pairs.filter(above.value()).value();
  CHECK(Plan::from_root(kept).value().describe().value() ==
        "e1 = $1\n"
        "e3 = $2\n"
        "e4 = 0.0001\n"
        "e2 = e3 * e4\n"
        "e0 = e1 > e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner\n"
        "   ├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "   └─ Scan total [total]  shards=explicit_splits\n");

  // A column name on both sides, and a terminal as an input.
  auto twice = sums.nested_loop_join(sums);
  REQUIRE_FALSE(twice.has_value());
  CHECK(twice.error().code == ErrorCode::invalid_argument);
  CHECK(twice.error().message == "Duplicate output column name");
  CHECK_FALSE(sums.nested_loop_join(total.output("result").value()).has_value());
}

TEST_CASE("C++ runtime filters name a scan's columns and a join's keys", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field line_fields[]  = {{"l_orderkey", DataType::int64, true},
                          {"l_suppkey", DataType::int64, true}};
  Field order_fields[] = {{"o_orderkey", DataType::int64, true},
                          {"o_custkey", DataType::int64, true}};
  ScanSplit splits[]   = {{"part-0.parquet", 0, 100}};
  auto const columns   = Schema::create(line_fields).value();
  auto const orders =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(order_fields).value()).value();

  RuntimeFilter applied[] = {{2, 1, FilterWait::build}, {5, 0}};
  auto const lines = PlanNode::scan_parquet_splits("lineitem", splits, columns, applied).value();
  // A filter leaves the scan's columns as they are.
  REQUIRE(lines.schema().size() == 2);
  CHECK(lines.schema().field(1).value().name == "l_suppkey");

  std::size_t key[]     = {0};
  RuntimeFilter built[] = {{5, 0}};
  auto const joined =
    lines.hash_join(orders, JoinType::inner, key, key, {.filters = built}).value();
  CHECK(joined.schema().size() == 4);
  CHECK(Plan::from_root(joined).value().describe().value() ==
        "HashJoin inner [l_orderkey] = build [o_orderkey] builds=[rf5:o_orderkey]\n"
        "├─ Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits "
        "filters=[rf2:l_suppkey, rf5:l_orderkey]\n"
        "└─ Scan orders [o_orderkey, o_custkey]  shards=explicit_splits\n");
  auto const semi =
    lines.hash_join(orders, JoinType::left_semi, key, key, {.filters = built}).value();
  CHECK(semi.schema().size() == 2);
  CHECK(Plan::from_root(semi).value().describe().value().starts_with(
    "HashJoin left_semi [l_orderkey] = build [o_orderkey] builds=[rf5:o_orderkey]\n"));

  auto refused = [](const std::expected<PlanNode, Error>& node, std::string_view message) {
    REQUIRE_FALSE(node.has_value());
    CHECK(node.error().code == ErrorCode::invalid_argument);
    CHECK(node.error().message == message);
  };
  RuntimeFilter out_of_range[] = {{2, 2, FilterWait::build}};
  RuntimeFilter repeated[]     = {{2, 0, FilterWait::build}, {2, 1, FilterWait::build}};
  refused(PlanNode::scan_parquet_splits("lineitem", splits, columns, out_of_range),
          "Runtime filter column is out of range");
  refused(PlanNode::scan_parquet_splits("lineitem", splits, columns, repeated),
          "Duplicate runtime filter id");
  // A join's filter names a position in its key lists, not a column.
  RuntimeFilter not_a_key[] = {{5, 1}};
  RuntimeFilter twice[]     = {{5, 0}, {5, 0}};
  refused(lines.hash_join(orders, JoinType::inner, key, key, {.filters = not_a_key}),
          "Runtime filter column is out of range");
  refused(lines.hash_join(orders, JoinType::inner, key, key, {.filters = twice}),
          "Duplicate runtime filter id");

  // The wait is the scan's to state, as never or build: a join's filter states none.
  RuntimeFilter unknown_wait[] = {{5, 0, static_cast<FilterWait>(2)}};
  RuntimeFilter waiting[]      = {{5, 0, FilterWait::build}};
  refused(PlanNode::scan_parquet_splits("lineitem", splits, columns, unknown_wait),
          "Unknown runtime filter wait");
  refused(lines.hash_join(orders, JoinType::inner, key, key, {.filters = waiting}),
          "A runtime filter states its wait on the scan that applies it");
}

TEST_CASE("C++ division, LIKE and IS NOT NULL state the expressions of TPC-H query 14",
          "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"p_partkey", DataType::int64, true},
                        {"p_type", DataType::string, true},
                        {"promo", DataType::float64, true},
                        {"revenue", DataType::float64, true}};
  ScanSplit splits[] = {{"part.parquet", 0, 100}};
  auto scan = PlanNode::scan_parquet_splits("part", splits, Schema::create(fields).value()).value();
  auto present = scan.column(0).value().is_not_null().value();
  CHECK(present.type() == DataType::boolean);
  CHECK_FALSE(present.nullable());
  auto rows     = scan.filter(present).value();
  auto is_promo = rows.column(1).value().like("PROMO%").value();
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
  CHECK(Plan::from_root(rows.project(columns).value()).value().describe().value() ==
        "e1 = $1\n"
        "e0 = e1 LIKE \"PROMO%\"\n"
        "e4 = 100\n"
        "e5 = $2\n"
        "e3 = e4 * e5\n"
        "e6 = $3\n"
        "e2 = e3 / e6\n"
        "e8 = $0\n"
        "e7 = e8 IS NOT NULL\n"
        "Project [is_promo := e0, share := e2]\n"
        "└─ Filter(e7)\n"
        "   └─ Scan part [p_partkey, p_type, promo, revenue]  shards=explicit_splits\n");

  // Only Float64 divides, only a String is matched, and a pattern is UTF-8 without NUL.
  auto refused = rows.column(0).value().div(rows.column(0).value());
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(rows.column(2).value().div(Expression::literal_int64(2).value()).has_value());
  CHECK_FALSE(rows.column(0).value().like("1%").has_value());
  CHECK_FALSE(rows.column(1).value().like(std::string_view("a\0b", 3)).has_value());
  CHECK_FALSE(rows.column(1).value().like("\xff").has_value());
}

TEST_CASE("C++ year states the grouping key of TPC-H query 8", "[cpp_plan][plan]")
{
  using namespace sirius;
  Field fields[]     = {{"o_orderdate", DataType::date32, true},
                        {"volume", DataType::float64, true},
                        {"o_orderkey", DataType::int64, false}};
  ScanSplit splits[] = {{"orders.parquet", 0, 100}};
  auto scan =
    PlanNode::scan_parquet_splits("orders", splits, Schema::create(fields).value()).value();
  auto o_year = scan.column(0).value().year().value();
  CHECK(o_year.type() == DataType::int64);
  CHECK(o_year.nullable());
  NamedExpression columns[] = {{"o_year", o_year}, {"volume", scan.column(1).value()}};
  auto projected            = scan.project(columns).value();
  CHECK(projected.schema().field(0).value().type == DataType::int64);
  std::size_t keys[] = {0};
  Measure sum[]      = {{AggregateFunction::sum, 1, "volume"}};
  CHECK(Plan::from_root(projected.aggregate(AggregatePhase::partial, keys, sum).value())
          .value()
          .describe()
          .value() ==
        "e1 = $0\n"
        "e0 = year(e1)\n"
        "e2 = $1\n"
        "Aggregate partial keys=[o_year] measures=[sum(volume)]\n"
        "└─ Project [o_year := e0, volume := e2]\n"
        "   └─ Scan orders [o_orderdate, volume, o_orderkey]  shards=explicit_splits\n");

  // Only a Date has a year.
  auto refused = scan.column(2).value().year();
  REQUIRE_FALSE(refused.has_value());
  CHECK(refused.error().code == ErrorCode::invalid_argument);
  CHECK_FALSE(scan.column(1).value().year().has_value());
  CHECK_FALSE(o_year.year().has_value());
}
