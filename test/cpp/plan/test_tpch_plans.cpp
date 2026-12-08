// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// TPC-H queries stated with the public plan API, as a host that plans its own stages states
// them, and run as libsirius stages: on one worker as one stage, and on 4 workers with the
// stages a StarRocks frontend plans for the query, over the loopback exchange. The lowering
// builds each plan node's operator, so what runs is what the plan says; the rows are compared
// with DuckDB's on the CPU.
//
// The data is the repository's TPC-H tables, copied with DOUBLE in place of DECIMAL.

#include "exchange/fragment_edges.hpp"
#include "exchange/loopback_workers.hpp"
#include "exec/streaming_fragment.hpp"
#include "op/sirius_physical_operator.hpp"
#include "plan/lower_instance_plan.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <catch2/catch_approx.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using sirius::exchange::worker_t;
using sirius::exec::streaming_fragment;
using sirius::plan::instance_bindings;
using sirius::plan::lower_instance_plan;
using sirius::test::exchange_utils::loopback_workers;

namespace {

using T = sirius::op::SiriusPhysicalOperatorType;

duckdb::Connection engine_connection()
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  return sirius::test::g_integration_env->make_connection();
}

/// DuckDB on the CPU: the reference answers, and the writer of the test's data.
duckdb::Connection cpu_connection()
{
  auto con = engine_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution = false")->HasError());
  return con;
}

/// The repository's TPC-H tables with DOUBLE in place of DECIMAL, in several row groups, written
/// once per process and removed when it ends.
struct tpch_files {
  std::filesystem::path directory;

  tpch_files()
    : directory(std::filesystem::temp_directory_path() /
                ("sirius_tpch_plans_" + std::to_string(::getpid())))
  {
    std::filesystem::create_directories(directory);
    auto const source =
      (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
    auto con          = cpu_connection();
    auto const copied = con.Query(
      "COPY (SELECT l_orderkey, l_partkey, l_suppkey, l_quantity::DOUBLE AS l_quantity, "
      "l_extendedprice::DOUBLE AS l_extendedprice, l_discount::DOUBLE AS l_discount, "
      "l_tax::DOUBLE AS l_tax, l_returnflag, l_linestatus, l_shipdate, l_commitdate, "
      "l_receiptdate, l_shipmode, l_shipinstruct FROM read_parquet('" +
      source + "/lineitem.parquet')) TO '" + lineitem() +
      "' (FORMAT parquet, ROW_GROUP_SIZE 60000)");
    INFO(copied->GetError());
    REQUIRE_FALSE(copied->HasError());
    auto const orders_copied = con.Query(
      "COPY (SELECT o_orderkey, o_orderpriority, o_custkey, o_totalprice::DOUBLE AS o_totalprice, "
      "o_orderdate, o_shippriority::INTEGER AS o_shippriority, o_orderstatus, o_comment "
      "FROM read_parquet('" +
      source + "/orders.parquet')) TO '" + orders() + "' (FORMAT parquet, ROW_GROUP_SIZE 20000)");
    INFO(orders_copied->GetError());
    REQUIRE_FALSE(orders_copied->HasError());
    auto const part_copied = con.Query(
      "COPY (SELECT p_partkey, p_name, p_type, p_brand, p_container, p_size::INTEGER AS p_size, "
      "p_mfgr FROM read_parquet('" +
      source + "/part.parquet')) TO '" + part() + "' (FORMAT parquet, ROW_GROUP_SIZE 4000)");
    INFO(part_copied->GetError());
    REQUIRE_FALSE(part_copied->HasError());
  }
  ~tpch_files()
  {
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
  }
  tpch_files(const tpch_files&)            = delete;
  tpch_files& operator=(const tpch_files&) = delete;

  [[nodiscard]] std::string lineitem() const { return (directory / "lineitem.parquet").string(); }
  [[nodiscard]] std::string orders() const { return (directory / "orders.parquet").string(); }
  [[nodiscard]] std::string part() const { return (directory / "part.parquet").string(); }
};

const tpch_files& tpch()
{
  static const tpch_files files;
  return files;
}

/// Split @p share of @p shares of @p path: the row groups that start in that part of its bytes.
/// The shares of a file cover each row group once.
sirius::ScanSplit share_of(const std::string& path, std::uint64_t share, std::uint64_t shares)
{
  auto const size  = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  auto const begin = size * share / shares;
  return {path, begin, size * (share + 1) / shares - begin};
}

std::vector<std::vector<duckdb::Value>> rows_of(duckdb::QueryResult& result)
{
  INFO(result.GetError());
  REQUIRE_FALSE(result.HasError());
  std::vector<std::vector<duckdb::Value>> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      rows.emplace_back();
      for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
        rows.back().push_back(chunk.GetValue(column, row));
      }
    }
  }
  return rows;
}

/// One stage of a query as one worker runs it.
struct stage {
  sirius::Plan plan;
  worker_t rank;
  /// Whether it reads from the exchange.
  bool receives;
};

void run_receiver(streaming_fragment& fragment,
                  sirius::exchange::exchange_service& service,
                  std::uint64_t query)
{
  auto run = std::async(std::launch::async, [&] { fragment.run(); });
  if (run.wait_for(std::chrono::minutes{2}) != std::future_status::ready) {
    service.abort(query, "the test's fragment waited two minutes for its senders");
  }
  run.get();
}

/// Runs @p stages, which are in dependency order and end with the stage that has the query's
/// output, on @p world loopback workers, and returns the rows of that output. @p built, if
/// given, sees the operators of each stage as the lowering made them.
std::vector<std::vector<duckdb::Value>> run_stages(
  const std::vector<stage>& stages,
  worker_t world,
  const std::map<std::string, std::vector<worker_t>>& worker_ranks,
  std::uint64_t query,
  const std::function<void(sirius::op::sirius_physical_operator&)>& built = {})
{
  auto con        = engine_connection();
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto& gpu = *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  loopback_workers ranks(world, gpu);

  std::vector<std::vector<duckdb::Value>> rows;
  con.BeginTransaction();
  {
    std::vector<std::unique_ptr<streaming_fragment>> fragments;
    for (const auto& stage : stages) {
      instance_bindings bindings;
      bindings.worker_ranks = worker_ranks;
      bindings.service      = ranks.all[stage.rank].service;
      bindings.query        = query;
      auto spec             = lower_instance_plan(*stage.plan.c_plan(), bindings).spec;
      if (built) {
        spec.operators = [operators = std::move(spec.operators),
                          &built](duckdb::ClientContext& context) {
          auto body = operators(context);
          built(*body);
          return body;
        };
      }
      fragments.push_back(std::make_unique<streaming_fragment>(*con.context, std::move(spec)));
    }
    // A receiver is built before its senders, so its source is attached before their first
    // batch. They run in dependency order: each stage is admitted on its own.
    for (std::size_t i = fragments.size(); i-- > 0;) {
      fragments[i]->build();
    }
    for (std::size_t i = 0; i < fragments.size(); ++i) {
      if (stages[i].receives) {
        run_receiver(*fragments[i], *ranks.all[stages[i].rank].service, query);
      } else {
        fragments[i]->run();
      }
    }
    rows = rows_of(*fragments.back()->take_result());
    for (worker_t rank = 0; rank < world; ++rank) {
      sirius::exchange::end_query(*ranks.all[rank].service, query);
    }
  }
  con.Rollback();
  return rows;
}

/// The operator types of @p root and of its first inputs, root first.
std::vector<T> operator_types(const sirius::op::sirius_physical_operator& root)
{
  std::vector<T> types;
  for (auto* node = &root; node;
       node       = node->children.empty() ? nullptr : node->children[0].get()) {
    types.push_back(node->type);
  }
  return types;
}

// ---- Query 6: sum(l_extendedprice * l_discount) over a filtered lineitem.

constexpr std::int32_t k1994 = 8766;  // 1994-01-01
constexpr std::int32_t k1995 = 9131;  // 1995-01-01

/// The sum of query 6 over @p splits of lineitem, in @p phase. Its predicate is a filter above
/// the scan.
sirius::PlanNode q6_sum(std::vector<sirius::ScanSplit> splits, sirius::AggregatePhase phase)
{
  using namespace sirius;
  Field columns[] = {{"l_extendedprice", DataType::float64, true},
                     {"l_discount", DataType::float64, true},
                     {"l_quantity", DataType::float64, true},
                     {"l_shipdate", DataType::date32, true}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(columns).value()).value();
  auto date     = [](std::int32_t days) { return Expression::literal_date32(days).value(); };
  auto number   = [](double value) { return Expression::literal_float64(value).value(); };
  auto shipdate = scan.column(3).value();
  auto discount = scan.column(1).value();
  auto kept     = shipdate.compare(Comparison::greater_equal, date(k1994))
                .value()
                .and_(shipdate.compare(Comparison::less, date(k1995)).value())
                .value()
                .and_(discount.compare(Comparison::greater_equal, number(0.05)).value())
                .value()
                .and_(discount.compare(Comparison::less_equal, number(0.07)).value())
                .value()
                .and_(scan.column(2).value().compare(Comparison::less, number(24)).value())
                .value();
  auto rows                 = scan.filter(kept).value();
  NamedExpression revenue[] = {
    {"revenue", rows.column(0).value().mul(rows.column(1).value()).value()}};
  Measure sum[] = {{AggregateFunction::sum, 0, "revenue"}};
  return rows.project(revenue).value().aggregate(phase, {}, sum).value();
}

/// What every scan worker of query 6 computes: the partial sum of its share of lineitem.
sirius::PlanNode q6_partial(std::vector<sirius::ScanSplit> splits)
{
  return q6_sum(std::move(splits), sirius::AggregatePhase::partial);
}

sirius::PlanNode q6_final(const sirius::PlanNode& states)
{
  using namespace sirius;
  Measure sum[] = {{AggregateFunction::sum, 0, "revenue"}};
  return states.aggregate(AggregatePhase::final, {}, sum).value();
}

double q6_expected()
{
  auto con    = cpu_connection();
  auto result = con.Query(
    "SELECT sum(l_extendedprice * l_discount) FROM read_parquet('" + tpch().lineitem() +
    "') WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01' AND "
    "l_discount >= 0.05::DOUBLE AND l_discount <= 0.07::DOUBLE AND l_quantity < 24::DOUBLE");
  return rows_of(*result).at(0).at(0).GetValue<double>();
}

// ---- Query 1: eight aggregates over lineitem by (l_returnflag, l_linestatus), in key order.

constexpr std::int32_t kQ1LastShipdate = 10471;  // 1998-09-02

/// The aggregates of query 1 over @p splits of lineitem, in @p phase.
sirius::PlanNode q1_aggregates(std::vector<sirius::ScanSplit> splits, sirius::AggregatePhase phase)
{
  using namespace sirius;
  Field columns[] = {{"l_returnflag", DataType::string, true},
                     {"l_linestatus", DataType::string, true},
                     {"l_quantity", DataType::float64, true},
                     {"l_extendedprice", DataType::float64, true},
                     {"l_discount", DataType::float64, true},
                     {"l_tax", DataType::float64, true},
                     {"l_shipdate", DataType::date32, true}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(columns).value()).value();
  auto rows = scan
                .filter(scan.column(6)
                          .value()
                          .compare(Comparison::less_equal,
                                   Expression::literal_date32(kQ1LastShipdate).value())
                          .value())
                .value();
  auto column                 = [&](std::size_t index) { return rows.column(index).value(); };
  auto one                    = Expression::literal_float64(1).value();
  auto disc_price             = column(3).mul(one.sub(column(4)).value()).value();
  auto charge                 = disc_price.mul(one.add(column(5)).value()).value();
  NamedExpression projected[] = {{"l_returnflag", column(0)},
                                 {"l_linestatus", column(1)},
                                 {"l_quantity", column(2)},
                                 {"l_extendedprice", column(3)},
                                 {"disc_price", disc_price},
                                 {"charge", charge},
                                 {"l_discount", column(4)}};
  std::size_t keys[]          = {0, 1};
  Measure measures[]          = {{AggregateFunction::sum, 2, "sum_qty"},
                                 {AggregateFunction::sum, 3, "sum_base_price"},
                                 {AggregateFunction::sum, 4, "sum_disc_price"},
                                 {AggregateFunction::sum, 5, "sum_charge"},
                                 {AggregateFunction::avg, 2, "avg_qty"},
                                 {AggregateFunction::avg, 3, "avg_price"},
                                 {AggregateFunction::avg, 6, "avg_disc"},
                                 {AggregateFunction::count_star, 0, "count_order"}};
  return rows.project(projected).value().aggregate(phase, keys, measures).value();
}

/// What every scan worker of query 1 computes: the partial aggregates of its share of lineitem.
sirius::PlanNode q1_partial(std::vector<sirius::ScanSplit> splits)
{
  return q1_aggregates(std::move(splits), sirius::AggregatePhase::partial);
}

/// The final aggregates over the partial states: 2 keys, 4 sums, 3 averages of two columns
/// each, and the count.
sirius::PlanNode q1_final(const sirius::PlanNode& states)
{
  using namespace sirius;
  std::size_t keys[] = {0, 1};
  Measure measures[] = {{AggregateFunction::sum, 2, "sum_qty"},
                        {AggregateFunction::sum, 3, "sum_base_price"},
                        {AggregateFunction::sum, 4, "sum_disc_price"},
                        {AggregateFunction::sum, 5, "sum_charge"},
                        {AggregateFunction::avg, 6, "avg_qty"},
                        {AggregateFunction::avg, 8, "avg_price"},
                        {AggregateFunction::avg, 10, "avg_disc"},
                        {AggregateFunction::count_star, 12, "count_order"}};
  return states.aggregate(AggregatePhase::final, keys, measures).value();
}

sirius::PlanNode q1_sorted(const sirius::PlanNode& rows)
{
  sirius::SortKey keys[] = {{0}, {1}};
  return rows.sort(keys).value();
}

std::vector<std::vector<duckdb::Value>> q1_expected()
{
  auto con = cpu_connection();
  return rows_of(
    *con.Query("SELECT l_returnflag, l_linestatus, sum(l_quantity), sum(l_extendedprice), "
               "sum(l_extendedprice * (1 - l_discount)), "
               "sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)), avg(l_quantity), "
               "avg(l_extendedprice), avg(l_discount), count(*) FROM read_parquet('" +
               tpch().lineitem() +
               "') WHERE l_shipdate <= DATE '1998-09-02' GROUP BY l_returnflag, l_linestatus "
               "ORDER BY l_returnflag, l_linestatus"));
}

// ---- Query 12: lineitem joined to orders, two conditional counts by l_shipmode.

sirius::PlanNode q12_orders(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"o_orderkey", DataType::int64, true},
                     {"o_orderpriority", DataType::string, true}};
  return PlanNode::scan_parquet_splits("orders", splits, Schema::create(columns).value()).value();
}

/// The lineitem rows of query 12, as (l_orderkey, l_shipmode).
sirius::PlanNode q12_lineitem(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"l_orderkey", DataType::int64, true},
                     {"l_shipmode", DataType::string, true},
                     {"l_shipdate", DataType::date32, true},
                     {"l_commitdate", DataType::date32, true},
                     {"l_receiptdate", DataType::date32, true}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(columns).value()).value();
  auto column = [&](std::size_t index) { return scan.column(index).value(); };
  auto text   = [](std::string_view value) { return Expression::literal_string(value).value(); };
  auto date   = [](std::int32_t days) { return Expression::literal_date32(days).value(); };
  auto kept   = column(1)
                .compare(Comparison::equal, text("MAIL"))
                .value()
                .or_(column(1).compare(Comparison::equal, text("SHIP")).value())
                .value()
                .and_(column(3).compare(Comparison::less, column(4)).value())
                .value()
                .and_(column(2).compare(Comparison::less, column(3)).value())
                .value()
                .and_(column(4).compare(Comparison::greater_equal, date(k1994)).value())
                .value()
                .and_(column(4).compare(Comparison::less, date(k1995)).value())
                .value();
  auto rows                      = scan.filter(kept).value();
  NamedExpression kept_columns[] = {{"l_orderkey", rows.column(0).value()},
                                    {"l_shipmode", rows.column(1).value()}};
  return rows.project(kept_columns).value();
}

/// orders probes a hash table of the filtered lineitem, as the frontend planned it, and each
/// joined row adds to one of two counts of its ship mode.
sirius::PlanNode q12_partial(const sirius::PlanNode& orders, const sirius::PlanNode& lineitem)
{
  using namespace sirius;
  std::size_t order_key[] = {0};
  std::size_t line_key[]  = {0};
  auto joined   = orders.hash_join(lineitem, JoinType::inner, order_key, line_key).value();
  auto text     = [](std::string_view value) { return Expression::literal_string(value).value(); };
  auto priority = joined.column(1).value();
  auto high     = priority.compare(Comparison::equal, text("1-URGENT"))
                .value()
                .or_(priority.compare(Comparison::equal, text("2-HIGH")).value())
                .value();
  auto low = priority.compare(Comparison::not_equal, text("1-URGENT"))
               .value()
               .and_(priority.compare(Comparison::not_equal, text("2-HIGH")).value())
               .value();
  auto one                  = Expression::literal_int64(1).value();
  auto zero                 = Expression::literal_int64(0).value();
  NamedExpression columns[] = {{"l_shipmode", joined.column(3).value()},
                               {"high_line", high.case_(one, zero).value()},
                               {"low_line", low.case_(one, zero).value()}};
  std::size_t keys[]        = {0};
  Measure measures[]        = {{AggregateFunction::sum, 1, "high_line_count"},
                               {AggregateFunction::sum, 2, "low_line_count"}};
  return joined.project(columns).value().aggregate(AggregatePhase::partial, keys, measures).value();
}

sirius::PlanNode q12_final(const sirius::PlanNode& states)
{
  using namespace sirius;
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::sum, 1, "high_line_count"},
                        {AggregateFunction::sum, 2, "low_line_count"}};
  return states.aggregate(AggregatePhase::final, keys, measures).value();
}

sirius::PlanNode q12_sorted(const sirius::PlanNode& rows)
{
  sirius::SortKey keys[] = {{0}};
  return rows.sort(keys).value();
}

std::vector<std::vector<duckdb::Value>> q12_expected()
{
  auto con = cpu_connection();
  return rows_of(*con.Query(
    "SELECT l_shipmode, "
    "sum(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END), "
    "sum(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 "
    "END) FROM read_parquet('" +
    tpch().orders() + "'), read_parquet('" + tpch().lineitem() +
    "') WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP') AND "
    "l_commitdate < l_receiptdate AND l_shipdate < l_commitdate AND "
    "l_receiptdate >= DATE '1994-01-01' AND l_receiptdate < DATE '1995-01-01' "
    "GROUP BY l_shipmode ORDER BY l_shipmode"));
}

// ---- A runtime filter: lineitem probes a hash table of the few parts of one size, and the
// ---- join builds a filter of their keys for the scan of lineitem.

constexpr std::uint32_t kPartFilter = 1;

/// lineitem as (l_partkey, l_extendedprice): the rows whose part key the filter can match. The
/// scan waits for the build input of the filter's join, or with @p wait never starts at once.
sirius::PlanNode filtered_lineitem(std::vector<sirius::ScanSplit> splits,
                                   sirius::FilterWait wait = sirius::FilterWait::build)
{
  using namespace sirius;
  Field columns[]         = {{"l_partkey", DataType::int64, true},
                             {"l_extendedprice", DataType::float64, true}};
  RuntimeFilter filters[] = {{kPartFilter, 0, wait}};
  return PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(columns).value(), filters)
    .value();
}

/// The keys of the parts of size 1.
sirius::PlanNode small_parts(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"p_partkey", DataType::int64, true}, {"p_size", DataType::int32, true}};
  auto scan =
    PlanNode::scan_parquet_splits("part", splits, Schema::create(columns).value()).value();
  auto rows = scan
                .filter(scan.column(1)
                          .value()
                          .compare(Comparison::equal, Expression::literal_int32(1).value())
                          .value())
                .value();
  NamedExpression key[] = {{"p_partkey", rows.column(0).value()}};
  return rows.project(key).value();
}

/// @p lineitem probes @p parts, whose keys the join builds the filter from, and the joined rows
/// are counted and their prices added.
sirius::PlanNode filtered_partial(const sirius::PlanNode& lineitem, const sirius::PlanNode& parts)
{
  using namespace sirius;
  std::size_t key[]     = {0};
  RuntimeFilter built[] = {{kPartFilter, 0}};
  Measure measures[]    = {{AggregateFunction::count_star, 0, "lines"},
                           {AggregateFunction::sum, 1, "price"}};
  return lineitem.hash_join(parts, JoinType::inner, key, key, {.filters = built})
    .value()
    .aggregate(AggregatePhase::partial, {}, measures)
    .value();
}

sirius::PlanNode filtered_final(const sirius::PlanNode& states)
{
  using namespace sirius;
  Measure measures[] = {{AggregateFunction::count_star, 0, "lines"},
                        {AggregateFunction::sum, 1, "price"}};
  return states.aggregate(AggregatePhase::final, {}, measures).value();
}

std::vector<std::vector<duckdb::Value>> filtered_expected()
{
  auto con = cpu_connection();
  return rows_of(*con.Query("SELECT count(*), sum(l_extendedprice) FROM read_parquet('" +
                            tpch().lineitem() + "'), read_parquet('" + tpch().part() +
                            "') WHERE l_partkey = p_partkey AND p_size = 1"));
}

/// @p actual equals @p expected row by row: strings and integers exactly, doubles closely.
void check_rows(const std::vector<std::vector<duckdb::Value>>& actual,
                const std::vector<std::vector<duckdb::Value>>& expected)
{
  REQUIRE(actual.size() == expected.size());
  for (std::size_t row = 0; row < expected.size(); ++row) {
    REQUIRE(actual[row].size() == expected[row].size());
    for (std::size_t column = 0; column < expected[row].size(); ++column) {
      INFO("row " << row << " column " << column);
      if (expected[row][column].type().id() == duckdb::LogicalTypeId::DOUBLE &&
          !expected[row][column].IsNull()) {
        CHECK(actual[row][column].GetValue<double>() ==
              Catch::Approx(expected[row][column].GetValue<double>()).epsilon(1e-9));
      } else {
        CHECK(actual[row][column].ToString() == expected[row][column].ToString());
      }
    }
  }
}

}  // namespace

TEST_CASE("TPC-H query 6 as a plan on one worker returns DuckDB's row", "[plan][tpch_plan]")
{
  using namespace sirius;
  auto const one   = WorkerSet::create("all", 1).value();
  auto const whole = q6_final(q6_partial({share_of(tpch().lineitem(), 0, 1)}));
  std::vector<stage> stages;
  stages.push_back(
    {Plan::create_instance(one.at(0), whole.output("result").value()).value(), 0, false});

  auto const rows = run_stages(stages, 1, {}, 61);
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
}

TEST_CASE("TPC-H query 6 as stages on 4 workers returns DuckDB's row", "[plan][tpch_plan]")
{
  using namespace sirius;
  // The stages a StarRocks frontend plans for it: 4 scans with a partial sum, gathered to one
  // final sum.
  auto const scans = WorkerSet::create("scan", 4).value();
  auto const root  = WorkerSet::create("root", 1).value();
  std::vector<stage> stages;
  std::optional<Schema> states;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const partial = q6_partial({share_of(tpch().lineitem(), worker, 4)});
    states             = partial.schema();
    auto const sink    = partial.exchange_sink(1, Exchange::gather(root)).value();
    stages.push_back({Plan::create_instance(scans.at(worker), sink).value(), worker, false});
  }
  auto const merged =
    q6_final(PlanNode::exchange_source(1, *states, Exchange::gather(root), scans).value())
      .output("result")
      .value();
  stages.push_back({Plan::create_instance(root.at(0), merged).value(), 2, true});

  auto const text = stages[0].plan.describe().value();
  INFO(text);
  CHECK(
    text.contains("ExchangeSink x1 gather -> root[1]\n"
                  "└─ Aggregate partial keys=[] measures=[sum(revenue)]\n"
                  "   └─ Project [revenue := "));
  CHECK(
    text.contains("         └─ Scan lineitem [l_extendedprice, l_discount, l_quantity, "
                  "l_shipdate]  shards=explicit_splits\n"));

  auto const rows = run_stages(stages, 4, {{"scan", {0, 1, 2, 3}}, {"root", {2}}}, 62);
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
}

TEST_CASE("a lowered stage of TPC-H query 6 has the operators its plan names", "[plan][tpch_plan]")
{
  using namespace sirius;
  auto const scans   = WorkerSet::create("scan", 4).value();
  auto const root    = WorkerSet::create("root", 1).value();
  auto const partial = q6_partial({share_of(tpch().lineitem(), 0, 4)});
  auto const leaf =
    Plan::create_instance(scans.at(0), partial.exchange_sink(1, Exchange::gather(root)).value())
      .value();
  auto const merged =
    Plan::create_instance(
      root.at(0),
      q6_final(
        PlanNode::exchange_source(1, partial.schema(), Exchange::gather(root), scans).value())
        .output("result")
        .value())
      .value();

  auto con = engine_connection();
  loopback_workers ranks(4,
                         *con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state")
                            ->get_memory_manager()
                            .get_memory_space(cucascade::memory::Tier::GPU, 0));
  instance_bindings bindings;
  bindings.worker_ranks = {{"scan", {0, 1, 2, 3}}, {"root", {1}}};
  bindings.service      = ranks.all[0].service;
  bindings.query        = 63;
  con.BeginTransaction();
  {
    // No second aggregate and no reordering: the partial phase alone, over the project, the
    // filter and the scan, in the plan's order.
    auto const body = lower_instance_plan(*leaf.c_plan(), bindings).spec.operators(*con.context);
    CHECK(operator_types(*body) ==
          std::vector{T::UNGROUPED_AGGREGATE, T::PROJECTION, T::FILTER, T::GPU_SCAN});
    CHECK(lower_instance_plan(*merged.c_plan(), bindings).spec.inputs.contains(1));
  }
  con.Rollback();
}

TEST_CASE("TPC-H query 1 as a plan on one worker returns DuckDB's rows", "[plan][tpch_plan]")
{
  using namespace sirius;
  auto const one   = WorkerSet::create("all", 1).value();
  auto const whole = q1_sorted(q1_final(q1_partial({share_of(tpch().lineitem(), 0, 1)})));
  std::vector<stage> stages;
  stages.push_back(
    {Plan::create_instance(one.at(0), whole.output("result").value()).value(), 0, false});

  auto const expected = q1_expected();
  REQUIRE(expected.size() == 4);
  check_rows(run_stages(stages, 1, {}, 11), expected);
}

TEST_CASE("TPC-H query 1 as stages on 4 workers returns DuckDB's rows", "[plan][tpch_plan]")
{
  using namespace sirius;
  // 4 scans with the partial aggregates, hashed on the keys to 4 final aggregates, gathered to
  // one sort. A StarRocks frontend sorts in the final stage and merges the sorted streams at
  // the root; the plan API has no ordered exchange yet, so the root sorts.
  auto const scans  = WorkerSet::create("scan", 4).value();
  auto const finals = WorkerSet::create("final", 4).value();
  auto const root   = WorkerSet::create("root", 1).value();
  std::vector<stage> stages;
  std::optional<Schema> states;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const partial = q1_partial({share_of(tpch().lineitem(), worker, 4)});
    states             = partial.schema();
    auto const sink    = partial.exchange_sink(1, Exchange::hash({0, 1}, finals)).value();
    stages.push_back({Plan::create_instance(scans.at(worker), sink).value(), worker, false});
  }
  REQUIRE(states->size() == 13);
  std::optional<Schema> merged;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const final_rows = q1_final(
      PlanNode::exchange_source(1, *states, Exchange::hash({0, 1}, finals), scans).value());
    merged          = final_rows.schema();
    auto const sink = final_rows.exchange_sink(2, Exchange::gather(root)).value();
    stages.push_back({Plan::create_instance(finals.at(worker), sink).value(), worker, true});
  }
  auto const sorted =
    q1_sorted(PlanNode::exchange_source(2, *merged, Exchange::gather(root), finals).value());
  stages.push_back(
    {Plan::create_instance(root.at(0), sorted.output("result").value()).value(), 1, true});

  check_rows(
    run_stages(stages, 4, {{"scan", {0, 1, 2, 3}}, {"final", {0, 1, 2, 3}}, {"root", {1}}}, 12),
    q1_expected());
}

TEST_CASE("TPC-H query 12 as a plan on one worker returns DuckDB's rows", "[plan][tpch_plan]")
{
  using namespace sirius;
  auto const one = WorkerSet::create("all", 1).value();
  auto const whole =
    q12_sorted(q12_final(q12_partial(q12_orders({share_of(tpch().orders(), 0, 1)}),
                                     q12_lineitem({share_of(tpch().lineitem(), 0, 1)}))));
  auto const plan = Plan::create_instance(one.at(0), whole.output("result").value()).value();

  // The sides of the join are the plan's: orders, read as it is, probes; the filtered lineitem
  // builds. The lowering swaps nothing.
  {
    auto con = engine_connection();
    con.BeginTransaction();
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    auto const* join = body.get();
    while (join->type != T::HASH_JOIN) {
      REQUIRE(join->children.size() == 1);
      join = join->children[0].get();
    }
    REQUIRE(join->children.size() == 2);
    auto const probe = operator_types(*join->children[0]);
    auto const build = operator_types(*join->children[1]);
    CHECK(probe.back() == T::GPU_SCAN);
    CHECK(std::find(probe.begin(), probe.end(), T::FILTER) == probe.end());
    CHECK(build.back() == T::GPU_SCAN);
    CHECK(std::find(build.begin(), build.end(), T::FILTER) != build.end());
    con.Rollback();
  }

  std::vector<stage> stages;
  stages.push_back({plan, 0, false});
  auto const expected = q12_expected();
  REQUIRE(expected.size() == 2);
  check_rows(run_stages(stages, 1, {}, 121), expected);
}

TEST_CASE("TPC-H query 12 as stages on 4 workers returns DuckDB's rows", "[plan][tpch_plan]")
{
  using namespace sirius;
  // The stages a StarRocks frontend plans for it: 4 scans of orders and 4 of lineitem, each
  // hashed on the order key to 4 joins with the partial counts, hashed on the ship mode to 4
  // final counts, gathered to the root, which sorts (see query 1).
  auto const order_scans = WorkerSet::create("orders", 4).value();
  auto const line_scans  = WorkerSet::create("lineitem", 4).value();
  auto const joins       = WorkerSet::create("join", 4).value();
  auto const finals      = WorkerSet::create("final", 4).value();
  auto const root        = WorkerSet::create("root", 1).value();
  std::vector<stage> stages;
  std::optional<Schema> orders;
  std::optional<Schema> lines;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const scan = q12_orders({share_of(tpch().orders(), worker, 4)});
    orders          = scan.schema();
    stages.push_back(
      {Plan::create_instance(order_scans.at(worker),
                             scan.exchange_sink(1, Exchange::hash({0}, joins)).value())
         .value(),
       worker,
       false});
  }
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const rows = q12_lineitem({share_of(tpch().lineitem(), worker, 4)});
    lines           = rows.schema();
    stages.push_back(
      {Plan::create_instance(line_scans.at(worker),
                             rows.exchange_sink(2, Exchange::hash({0}, joins)).value())
         .value(),
       worker,
       false});
  }
  std::optional<Schema> states;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const partial = q12_partial(
      PlanNode::exchange_source(1, *orders, Exchange::hash({0}, joins), order_scans).value(),
      PlanNode::exchange_source(2, *lines, Exchange::hash({0}, joins), line_scans).value());
    states = partial.schema();
    stages.push_back(
      {Plan::create_instance(joins.at(worker),
                             partial.exchange_sink(3, Exchange::hash({0}, finals)).value())
         .value(),
       worker,
       true});
  }
  std::optional<Schema> merged;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const counts =
      q12_final(PlanNode::exchange_source(3, *states, Exchange::hash({0}, finals), joins).value());
    merged = counts.schema();
    stages.push_back({Plan::create_instance(finals.at(worker),
                                            counts.exchange_sink(4, Exchange::gather(root)).value())
                        .value(),
                      worker,
                      true});
  }
  auto const sorted =
    q12_sorted(PlanNode::exchange_source(4, *merged, Exchange::gather(root), finals).value());
  stages.push_back(
    {Plan::create_instance(root.at(0), sorted.output("result").value()).value(), 3, true});

  auto const text = stages[8].plan.describe().value();
  INFO(text);
  CHECK(
    text.contains("      └─ HashJoin inner [o_orderkey] = build [l_orderkey]\n"
                  "         ├─ ExchangeSource x1 hash(o_orderkey) <- S1 senders=orders[4]\n"
                  "         └─ ExchangeSource x2 hash(l_orderkey) <- S2 senders=lineitem[4]\n"));

  check_rows(run_stages(stages,
                        4,
                        {{"orders", {0, 1, 2, 3}},
                         {"lineitem", {0, 1, 2, 3}},
                         {"join", {0, 1, 2, 3}},
                         {"final", {0, 1, 2, 3}},
                         {"root", {3}}},
                        122),
             q12_expected());
}

TEST_CASE("TPC-H query 12 with a broadcast build side on 4 workers returns DuckDB's rows",
          "[plan][tpch_plan]")
{
  using namespace sirius;
  // The stages a StarRocks 4.1.8 frontend plans for it over Iceberg tables: 4 scans of lineitem,
  // each broadcast to 4 joins; each join probes with its own scan of orders.
  auto const line_scans = WorkerSet::create("lineitem", 4).value();
  auto const joins      = WorkerSet::create("join", 4).value();
  auto const finals     = WorkerSet::create("final", 4).value();
  auto const root       = WorkerSet::create("root", 1).value();
  std::vector<stage> stages;
  std::optional<Schema> lines;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const rows = q12_lineitem({share_of(tpch().lineitem(), worker, 4)});
    lines           = rows.schema();
    stages.push_back(
      {Plan::create_instance(line_scans.at(worker),
                             rows.exchange_sink(1, Exchange::broadcast(joins)).value())
         .value(),
       worker,
       false});
  }
  CHECK(stages[0].plan.describe().value().contains("ExchangeSink x1 broadcast -> join[4]"));
  std::optional<Schema> states;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const partial = q12_partial(
      q12_orders({share_of(tpch().orders(), worker, 4)}),
      PlanNode::exchange_source(1, *lines, Exchange::broadcast(joins), line_scans).value());
    states = partial.schema();
    stages.push_back(
      {Plan::create_instance(joins.at(worker),
                             partial.exchange_sink(2, Exchange::hash({0}, finals)).value())
         .value(),
       worker,
       true});
  }
  std::optional<Schema> merged;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const counts =
      q12_final(PlanNode::exchange_source(2, *states, Exchange::hash({0}, finals), joins).value());
    merged = counts.schema();
    stages.push_back({Plan::create_instance(finals.at(worker),
                                            counts.exchange_sink(3, Exchange::gather(root)).value())
                        .value(),
                      worker,
                      true});
  }
  auto const sorted =
    q12_sorted(PlanNode::exchange_source(3, *merged, Exchange::gather(root), finals).value());
  stages.push_back(
    {Plan::create_instance(root.at(0), sorted.output("result").value()).value(), 3, true});

  check_rows(
    run_stages(
      stages,
      4,
      {{"lineitem", {0, 1, 2, 3}}, {"join", {0, 1, 2, 3}}, {"final", {0, 1, 2, 3}}, {"root", {3}}},
      123),
    q12_expected());
}

TEST_CASE("a scan that never waits for its runtime filter returns DuckDB's rows on 4 workers",
          "[plan][tpch_plan]")
{
  using namespace sirius;
  // 4 scans of part, each broadcast to 4 joins; each join probes with its own scan of lineitem,
  // which states FilterWait::never: it starts at once and applies the filter to what it reads
  // after the filter arrives. The filter drops no row that the join matches, so the rows are the
  // same however early the scan reads.
  auto const part_scans = WorkerSet::create("part", 4).value();
  auto const joins      = WorkerSet::create("join", 4).value();
  auto const root       = WorkerSet::create("root", 1).value();
  std::vector<stage> stages;
  std::optional<Schema> parts;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const rows = small_parts({share_of(tpch().part(), worker, 4)});
    parts           = rows.schema();
    stages.push_back(
      {Plan::create_instance(part_scans.at(worker),
                             rows.exchange_sink(1, Exchange::broadcast(joins)).value())
         .value(),
       worker,
       false});
  }
  std::optional<Schema> states;
  for (worker_t worker = 0; worker < 4; ++worker) {
    auto const partial = filtered_partial(
      filtered_lineitem({share_of(tpch().lineitem(), worker, 4)}, FilterWait::never),
      PlanNode::exchange_source(1, *parts, Exchange::broadcast(joins), part_scans).value());
    states = partial.schema();
    stages.push_back({Plan::create_instance(
                        joins.at(worker), partial.exchange_sink(2, Exchange::gather(root)).value())
                        .value(),
                      worker,
                      true});
  }
  auto const totals =
    filtered_final(PlanNode::exchange_source(2, *states, Exchange::gather(root), joins).value());
  stages.push_back(
    {Plan::create_instance(root.at(0), totals.output("result").value()).value(), 3, true});

  // The scan is the engine's own under the filter's endpoint: it asks for no build input.
  std::size_t scans = 0;
  auto const rows =
    run_stages(stages,
               4,
               {{"part", {0, 1, 2, 3}}, {"join", {0, 1, 2, 3}}, {"root", {3}}},
               236,
               [&](sirius::op::sirius_physical_operator& body) {
                 auto types = operator_types(body);
                 if (types.empty() || types.back() != T::GPU_SCAN || types.size() < 2 ||
                     types[types.size() - 2] != T::DYNAMIC_FILTER) {
                   return;
                 }
                 auto* scan = &body;
                 while (!scan->children.empty()) {
                   scan = scan->children[0].get();
                 }
                 auto const hint = scan->get_next_task_hint();
                 REQUIRE(hint.has_value());
                 CHECK(hint->hint != sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
                 ++scans;
               });
  CHECK(scans == 4);
  check_rows(rows, filtered_expected());
}
