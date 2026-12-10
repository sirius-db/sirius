// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// TPC-H queries 6 and 1 stated with the public plan API, the data they run on and DuckDB's rows
// for them, for the tests that run them as plans on one rank and on several.
//
// The data is the repository's TPC-H tables, copied with DOUBLE in place of DECIMAL.
#pragma once

#include <catch.hpp>
#include <catch2/catch_approx.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace sirius::test::tpch_plans {

inline duckdb::Connection engine_connection()
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  return sirius::test::g_integration_env->make_connection();
}

/// DuckDB on the CPU: the reference answers, and the writer of the test's data.
inline duckdb::Connection cpu_connection()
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

inline const tpch_files& tpch()
{
  static const tpch_files files;
  return files;
}

/// Split @p share of @p shares of @p path: the row groups that start in that part of its bytes.
/// The shares of a file cover each row group once.
inline sirius::ScanSplit share_of(const std::string& path,
                                  std::uint64_t share,
                                  std::uint64_t shares)
{
  auto const size  = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  auto const begin = size * share / shares;
  return {path, begin, size * (share + 1) / shares - begin};
}

inline std::vector<std::vector<duckdb::Value>> rows_of(duckdb::QueryResult& result)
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

// ---- Query 6: sum(l_extendedprice * l_discount) over a filtered lineitem.

inline constexpr std::int32_t k1994 = 8766;  // 1994-01-01
inline constexpr std::int32_t k1995 = 9131;  // 1995-01-01

/// The sum of query 6 over @p splits of lineitem, in @p phase. Its predicate is a filter above
/// the scan.
inline sirius::PlanNode q6_sum(std::vector<sirius::ScanSplit> splits, sirius::AggregatePhase phase)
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

/// What each scan of query 6 computes: the partial sum of its share of lineitem.
inline sirius::PlanNode q6_partial(std::vector<sirius::ScanSplit> splits)
{
  return q6_sum(std::move(splits), sirius::AggregatePhase::partial);
}

/// The state that a partial sum of query 6 sends.
inline std::vector<sirius::AggregateState> q6_states()
{
  return {{sirius::AggregateFunction::sum, sirius::DataType::float64}};
}

inline sirius::PlanNode q6_final(const sirius::PlanNode& states)
{
  using namespace sirius;
  Measure sum[] = {{AggregateFunction::sum, 0, "revenue"}};
  return states.aggregate(AggregatePhase::final, {}, sum).value();
}

inline double q6_expected()
{
  auto con    = cpu_connection();
  auto result = con.Query(
    "SELECT sum(l_extendedprice * l_discount) FROM read_parquet('" + tpch().lineitem() +
    "') WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01' AND "
    "l_discount >= 0.05::DOUBLE AND l_discount <= 0.07::DOUBLE AND l_quantity < 24::DOUBLE");
  return rows_of(*result).at(0).at(0).GetValue<double>();
}

// ---- Query 1: eight aggregates over lineitem by (l_returnflag, l_linestatus), in key order.

inline constexpr std::int32_t kQ1LastShipdate = 10471;  // 1998-09-02

/// The aggregates of query 1 over @p splits of lineitem, in @p phase.
inline sirius::PlanNode q1_aggregates(std::vector<sirius::ScanSplit> splits,
                                      sirius::AggregatePhase phase)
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

/// What each scan of query 1 computes: the partial aggregates of its share of lineitem.
inline sirius::PlanNode q1_partial(std::vector<sirius::ScanSplit> splits)
{
  return q1_aggregates(std::move(splits), sirius::AggregatePhase::partial);
}

/// The states that the partial aggregates of query 1 send, one per measure.
inline std::vector<sirius::AggregateState> q1_states()
{
  using sirius::AggregateFunction;
  using sirius::DataType;
  return {{AggregateFunction::sum, DataType::float64},
          {AggregateFunction::sum, DataType::float64},
          {AggregateFunction::sum, DataType::float64},
          {AggregateFunction::sum, DataType::float64},
          {AggregateFunction::avg, DataType::float64},
          {AggregateFunction::avg, DataType::float64},
          {AggregateFunction::avg, DataType::float64},
          {AggregateFunction::count_star}};
}

/// The final aggregates over the partial states: 2 keys, 4 sums, 3 averages of two columns
/// each, and the count.
inline sirius::PlanNode q1_final(const sirius::PlanNode& states)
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

inline sirius::PlanNode q1_sorted(const sirius::PlanNode& rows)
{
  sirius::SortKey keys[] = {{0}, {1}};
  return rows.sort(keys).value();
}

inline std::vector<std::vector<duckdb::Value>> q1_expected()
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

/// @p actual equals @p expected row by row: strings and integers exactly, doubles closely.
inline void check_rows(const std::vector<std::vector<duckdb::Value>>& actual,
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

}  // namespace sirius::test::tpch_plans
