// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_test_macros.hpp>
#include <sirius-c/plan/plan.h>
#include <sirius/plan/plan.hpp>

#include <memory>
#include <string>
#include <string_view>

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
  auto scan      = PlanNode::scan_parquet("missing.parquet", schema).value();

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
  auto description = Plan::from_root(scan.filter(promo).value()).value().describe().value();
  CHECK(description.starts_with("e1 = $0\ne0 = e1 LIKE \"PROMO%\"\nFilter(e0)\n"));

  auto unknown = Expression::call("upper", year);
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().code == ErrorCode::invalid_argument);
  CHECK(unknown.error().message.contains("upper"));
  auto too_few = Expression::call("like", year);
  REQUIRE_FALSE(too_few.has_value());
  CHECK(too_few.error().code == ErrorCode::invalid_argument);
  CHECK(too_few.error().message.contains("Like"));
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
