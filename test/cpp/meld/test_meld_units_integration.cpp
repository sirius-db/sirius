/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Aggregates, grouped and not, handed to Meld (SET meld_units = true), against DuckDB on the CPU,
// over a lineitem of doubles and a few integer and date keys. Every value is dyadic and small, so
// every sum is exact whatever order the batches are added in, and the answers compare exactly.

#include "meld/meld_unit.hpp"
#include "meld/meld_units_pass.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pinned_entry_census.hpp>
#include <utils/scoped_sirius_setting.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

class MeldUnitsFixture : public sirius::test::GpuExecutionFixture {
 public:
  MeldUnitsFixture()
  {
    run_ok(
      "CREATE TABLE lineitem AS SELECT "
      "(i % 50)::DOUBLE AS l_quantity, "
      "((i % 97) * 0.25)::DOUBLE AS l_extendedprice, "
      "((i % 11) * 0.0078125)::DOUBLE AS l_discount, "
      "(i % 7 + 1)::INTEGER AS l_linenumber, "
      "CASE WHEN i % 5 = 0 THEN NULL ELSE i % 1009 END::BIGINT AS l_suppkey, "
      "DATE '1994-01-01' + (i % 30)::INTEGER AS l_shipdate, "
      "(i % 50000)::BIGINT AS l_orderkey, "
      "CASE WHEN i % 7 = 0 THEN NULL ELSE (i % 13) * 0.5 END::DOUBLE AS l_tax, "
      "CASE WHEN i % 13 = 0 THEN NULL ELSE ['A', 'N', 'returned'][i % 3 + 1] END "
      "AS l_returnflag "
      "FROM range(200000) t(i);");
    run_ok("CHECKPOINT;");
    run_ok("SET meld_units = true;");
  }

  ~MeldUnitsFixture() { con->Query("SET meld_units = false;"); }

  /// Runs @p query on the GPU and on the CPU and compares them, and checks Meld ran batches of it.
  void compare_in_meld(std::string const& query)
  {
    auto const before = sirius::meld::meld_unit::batches_run();
    compare_gpu_vs_cpu(query);
    CHECK(sirius::meld::meld_unit::batches_run() > before);
  }

  /// Runs @p query as compare_in_meld does, and checks Meld read columns of it still encoded.
  void compare_in_meld_encoded(std::string const& query)
  {
    auto const before = sirius::meld::meld_unit::columns_read_encoded();
    compare_in_meld(query);
    CHECK(sirius::meld::meld_unit::columns_read_encoded() > before);
  }

  /// Pins c_lineitem, a Parquet copy of lineitem without l_suppkey and with l_price, the price as
  /// a decimal, compressed on the GPU: its doubles and l_price in a layout Meld reads where it
  /// lies, l_linenumber in one it does not.
  void pin_compressed_lineitem()
  {
    auto const parquet = dir.file("c_lineitem.parquet");
    run_ok(
      "COPY (SELECT l_quantity, l_extendedprice, l_discount, l_linenumber, l_shipdate, "
      "l_extendedprice::DECIMAL(15, 2) AS l_price FROM lineitem) TO '" +
      parquet + "' (FORMAT PARQUET);");
    run_ok("CREATE VIEW c_lineitem AS SELECT * FROM read_parquet('" + parquet + "');");
    // pin_table takes any file of the pinned name's stem in the plan directory for its plan.
    auto const plans = dir.path() / "plans";
    std::filesystem::create_directories(plans);
    std::string const for_bitpack = "input -> for -> deltas, references\nfor.deltas -> bitpack\n";
    std::ofstream(plans / "c_lineitem.txt") << for_bitpack << "---\n"
                                            << for_bitpack << "---\n"
                                            << for_bitpack << "---\n"
                                            << "input -> identity\n---\n"
                                            << "input -> bitpack\n---\n"
                                            << for_bitpack;
    run_ok("SET pin_table_compression = true;");
    run_ok("SET pin_table_compression_min_batch_size_bytes = 0;");
    run_ok("SET pin_table_compression_max_compressed_fraction = 1000;");
    run_ok("SET pin_table_input_compression_plan_dir = '" + plans.string() + "';");
    run_ok("CALL pin_table('" + parquet + "', tier='gpu', name='c_lineitem');");
    run_ok("SET pin_table_compression = false;");
    auto const census = sirius::test::census_entry(*con, "c_lineitem");
    REQUIRE(census.chunks > 0);
    REQUIRE(census.compressed_chunks == census.chunks);
  }

  /// The same, for a query Meld does not support.
  void compare_without_meld(std::string const& query)
  {
    auto const before = sirius::meld::meld_unit::batches_run();
    compare_gpu_vs_cpu(query);
    CHECK(sirius::meld::meld_unit::batches_run() == before);
  }

  sirius::test::scratch_dir dir{"meld_units"};
};

std::string const q6 =
  "SELECT sum(l_extendedprice * l_discount) AS revenue FROM {} "
  "WHERE l_quantity < 24 AND l_discount BETWEEN 0.0390625 AND 0.0625";

std::string over(std::string const& query, std::string const& table)
{
  auto text = query;
  text.replace(text.find("{}"), 2, table);
  return text;
}

/// Small scan batches while it lives, so that every key's rows are spread over several and the
/// partial answers Meld leaves for each batch are only merged into the groups by Sirius.
class small_batches {
 public:
  explicit small_batches(duckdb::Connection& con) : _con(con)
  {
    auto const previous = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
    REQUIRE_FALSE(previous->HasError());
    _previous = previous->Collection().GetValue(0, 0).GetValue<std::uint64_t>();
    REQUIRE_FALSE(con.Query("SET scan_task_batch_size = 1048576")->HasError());
  }
  small_batches(small_batches const&)            = delete;
  small_batches& operator=(small_batches const&) = delete;
  ~small_batches() { _con.Query("SET scan_task_batch_size = " + std::to_string(_previous)); }

 private:
  duckdb::Connection& _con;
  std::uint64_t _previous = 0;
};

}  // namespace

TEST_CASE_METHOD(MeldUnitsFixture, "Meld runs Q6 over doubles", "[meld_units][integration]")
{
  compare_in_meld(over(q6, "lineitem"));
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs the filter DuckDB leaves above the scan",
                 "[meld_units][integration]")
{
  sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
  compare_in_meld(over(q6, "lineitem"));
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs COUNT(*), AVG, MIN and MAX beside a SUM",
                 "[meld_units][integration]")
{
  compare_in_meld(
    "SELECT count(*), sum(l_extendedprice), avg(l_discount), min(l_quantity), "
    "max(l_extendedprice * l_discount) FROM lineitem WHERE l_quantity >= 10");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs Q6 over a Parquet table pinned on the GPU",
                 "[meld_units][integration]")
{
  auto const parquet = dir.file("lineitem.parquet");
  run_ok("COPY lineitem TO '" + parquet + "' (FORMAT PARQUET);");
  run_ok("CREATE VIEW p_lineitem AS SELECT * FROM read_parquet('" + parquet + "');");
  run_ok("CALL pin_table('" + parquet + "', tier='gpu', name='p_lineitem');");
  compare_in_meld(over(q6, "p_lineitem"));
  run_ok("CALL unpin_table('p_lineitem');");
}

namespace {

/// Doubles with NaN and NULL among them, and dates, with the filters left above the scan for Meld.
class MeldSpecialValuesFixture : public MeldUnitsFixture {
 public:
  MeldSpecialValuesFixture()
  {
    run_ok(
      "CREATE TABLE special AS SELECT "
      "CASE WHEN i % 7 = 0 THEN 'NaN'::DOUBLE WHEN i % 13 = 0 THEN NULL "
      "ELSE ((i % 41) - 20)::DOUBLE END AS p, "
      "CASE WHEN i % 5 = 0 THEN 'NaN'::DOUBLE ELSE (i % 3)::DOUBLE END AS q, "
      "DATE '1994-01-01' + (i % 730)::INTEGER AS d "
      "FROM range(100000) t(i);");
    run_ok("CHECKPOINT;");
  }

  sirius::test::disabled_optimizers_guard no_pushdown{*con, "filter_pushdown"};
};

}  // namespace

TEST_CASE_METHOD(MeldSpecialValuesFixture,
                 "Meld compares NaN as DuckDB does",
                 "[meld_units][integration]")
{
  auto const condition = GENERATE(as<std::string>{},
                                  "p > 20",
                                  "p >= 20",
                                  "p < 20",
                                  "p <= 20",
                                  "p = 'NaN'::DOUBLE",
                                  "p <> 1",
                                  "p < 'NaN'::DOUBLE",
                                  "p > q",
                                  "p >= q",
                                  "p < q",
                                  "p <= q",
                                  "p = q",
                                  "p <> q",
                                  "p BETWEEN -5 AND 5",
                                  "p BETWEEN q AND 10",
                                  "q BETWEEN p AND 'NaN'::DOUBLE");
  CAPTURE(condition);
  compare_in_meld("SELECT count(*), count(p), sum(q) FROM special WHERE " + condition);
}

TEST_CASE_METHOD(MeldSpecialValuesFixture,
                 "Meld orders NaN above every number in MIN and MAX",
                 "[meld_units][integration]")
{
  compare_in_meld("SELECT min(p), max(p), min(q), max(q) FROM special WHERE d > DATE '1994-03-01'");
  // Only NaN is above every number, so these see only NaNs.
  compare_in_meld("SELECT min(p), max(p), count(p) FROM special WHERE p > 1e300");
}

TEST_CASE_METHOD(MeldSpecialValuesFixture,
                 "Meld skips NULL in aggregates and filters",
                 "[meld_units][integration]")
{
  compare_in_meld("SELECT count(*), count(p), sum(p), avg(p) FROM special WHERE q < 2");
  compare_in_meld("SELECT count(*), sum(q) FROM special WHERE p < 5 OR p > 10");
}

TEST_CASE_METHOD(MeldSpecialValuesFixture, "Meld filters on dates", "[meld_units][integration]")
{
  compare_in_meld(
    "SELECT count(*), sum(q), min(p) FROM special "
    "WHERE d >= DATE '1994-06-01' AND d < DATE '1995-01-01'");
}

TEST_CASE_METHOD(MeldSpecialValuesFixture,
                 "Meld answers a filter no row passes",
                 "[meld_units][integration]")
{
  // Only a NaN is above 2, and it is not below 3; DuckDB's statistics do not see that.
  compare_in_meld(
    "SELECT count(*), count(p), sum(p), avg(q), min(p), max(q) FROM special "
    "WHERE q > 2 AND q < 3");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld reads a table pinned compressed on the GPU without decoding it first",
                 "[meld_units][integration]")
{
  pin_compressed_lineitem();
  SECTION("an aggregate of every row, l_linenumber decoded beside the encoded columns")
  {
    compare_in_meld_encoded(
      "SELECT count(*), sum(l_extendedprice), avg(l_discount), min(l_quantity), "
      "max(l_linenumber) FROM c_lineitem");
  }
  SECTION("the filter DuckDB leaves above the scan")
  {
    sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
    compare_in_meld_encoded(over(q6, "c_lineitem"));
  }
  SECTION("a decimal column")
  {
    compare_in_meld_encoded("SELECT sum(l_price), min(l_price), max(l_price) FROM c_lineitem");
  }
  run_ok("CALL unpin_table('c_lineitem');");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Sirius shuts down with a table Meld read encoded still pinned",
                 "[meld_units][integration]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  pin_compressed_lineitem();
  compare_in_meld_encoded(
    "SELECT count(*), sum(l_extendedprice), avg(l_discount), min(l_quantity) FROM c_lineitem");
  // The database shuts down, and the pin with it, before the next test case opens it again.
  con.reset();
  sirius::test::g_integration_env->pause();
  sirius::test::g_integration_env->resume();
  con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld decodes a pinned column that bitpack_gcd divided before reading it",
                 "[meld_units][integration]")
{
  auto const parquet = dir.file("g_values.parquet");
  run_ok(
    "COPY (SELECT (i % 4 + (1::BIGINT << 40)) AS k, (3 + (1::BIGINT << 40) + 1000 * (i % 97)) "
    "AS v FROM range(200000) t(i)) TO '" +
    parquet + "' (FORMAT PARQUET);");
  auto const plans = dir.path() / "plans";
  std::filesystem::create_directories(plans);
  std::ofstream(plans / "g_values.txt") << "input -> identity\n---\ninput -> bitpack_gcd\n";
  run_ok("SET pin_table_compression = true;");
  run_ok("SET pin_table_compression_min_batch_size_bytes = 0;");
  run_ok("SET pin_table_compression_max_compressed_fraction = 1000;");
  run_ok("SET pin_table_input_compression_plan_dir = '" + plans.string() + "';");
  run_ok("CALL pin_table('" + parquet + "', tier='gpu', name='g_values');");
  run_ok("SET pin_table_compression = false;");
  auto const census = sirius::test::census_entry(*con, "g_values");
  REQUIRE(census.chunks > 0);
  REQUIRE(census.compressed_chunks == census.chunks);

  auto const encoded = sirius::meld::meld_unit::columns_read_encoded();
  // Grouped, so that DuckDB does not answer MAX and MIN from the Parquet statistics.
  compare_in_meld("SELECT k, max(v), min(v) FROM read_parquet('" + parquet + "') GROUP BY k");
  CHECK(sirius::meld::meld_unit::columns_read_encoded() == encoded);
  run_ok("CALL unpin_table('g_values');");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs a grouped COUNT(*), SUM, AVG, MIN and MAX",
                 "[meld_units][integration]")
{
  compare_in_meld(
    "SELECT l_linenumber, count(*), sum(l_extendedprice), avg(l_discount), min(l_quantity), "
    "max(l_extendedprice * l_discount) FROM lineitem WHERE l_quantity >= 10 "
    "GROUP BY l_linenumber");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld groups the NULL keys together",
                 "[meld_units][integration]")
{
  compare_in_meld(
    "SELECT l_suppkey, count(*), count(l_suppkey), sum(l_quantity) FROM lineitem "
    "WHERE l_discount > 0.03 GROUP BY l_suppkey");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs a Q6 grouped by two keys, one a date",
                 "[meld_units][integration]")
{
  compare_in_meld(
    "SELECT l_linenumber, l_shipdate, sum(l_extendedprice * l_discount) AS revenue "
    "FROM lineitem WHERE l_quantity < 24 AND l_discount BETWEEN 0.0390625 AND 0.0625 "
    "GROUP BY l_linenumber, l_shipdate");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Sirius merges the groups Meld leaves on the GPU batch by batch",
                 "[meld_units][integration]")
{
  small_batches batches_of_a_few_keys{*con};

  auto const batches = sirius::meld::meld_unit::batches_run();
  auto const left    = sirius::meld::meld_unit::answers_left_on_device();
  auto const rows    = sirius::meld::meld_unit::rows_answered();
  compare_in_meld(
    "SELECT l_orderkey, count(*), sum(l_extendedprice), min(l_quantity), max(l_discount) "
    "FROM lineitem GROUP BY l_orderkey");
  auto const ran = sirius::meld::meld_unit::batches_run() - batches;
  CHECK(ran > 1);
  CHECK(sirius::meld::meld_unit::answers_left_on_device() - left == ran);
  // More rows than the 50000 groups there are: what Sirius merged.
  CHECK(sirius::meld::meld_unit::rows_answered() - rows > 50000);
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld answers the batches a grouped filter leaves no row of",
                 "[meld_units][integration]")
{
  small_batches batches_of_a_few_keys{*con};
  sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
  // The first leaves rows of the first thousand keys only, which are in some batches and not in
  // others. The second leaves no row: every quantity is whole, which DuckDB's statistics do not
  // see.
  auto const condition =
    GENERATE(as<std::string>{}, "l_orderkey < 1000", "l_quantity > 48.5 AND l_quantity < 49");
  CAPTURE(condition);
  compare_in_meld(
    "SELECT l_linenumber, count(*), sum(l_extendedprice), avg(l_discount), min(l_quantity) "
    "FROM lineitem WHERE " +
    condition + " GROUP BY l_linenumber");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld answers NULL for a group whose measure is NULL in every batch",
                 "[meld_units][integration]")
{
  small_batches batches_of_a_few_keys{*con};
  // l_tax is NULL wherever l_linenumber is 1.
  compare_in_meld(
    "SELECT l_linenumber, avg(l_tax), sum(l_tax), count(l_tax), min(l_tax), max(l_tax), count(*) "
    "FROM lineitem GROUP BY l_linenumber");
}

TEST_CASE_METHOD(MeldUnitsFixture, "Meld does not support FIRST", "[meld_units][integration]")
{
  // l_quantity is l_orderkey % 50, so any of a group's values is its value.
  compare_without_meld(
    "SELECT l_orderkey, first(l_quantity), count(*) FROM lineitem GROUP BY l_orderkey");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld answers the rows of filters and projections over a scan",
                 "[meld_units][integration]")
{
  // DuckDB keeps a filter on an expression above the scan.
  std::string const rows =
    "SELECT l_orderkey, l_returnflag, l_extendedprice * l_discount AS revenue FROM lineitem "
    "WHERE l_extendedprice * l_discount > 0.5";
  SECTION("into the result") { compare_in_meld(rows); }
  SECTION("into an ORDER BY")
  {
    auto const before = sirius::meld::meld_unit::batches_run();
    compare_gpu_vs_cpu_ordered(rows + " ORDER BY revenue, l_orderkey, l_returnflag");
    CHECK(sirius::meld::meld_unit::batches_run() > before);
  }
  SECTION("into a TOP_N")
  {
    auto const before = sirius::meld::meld_unit::batches_run();
    compare_gpu_vs_cpu_ordered(rows + " ORDER BY revenue DESC, l_orderkey, l_returnflag LIMIT 20");
    CHECK(sirius::meld::meld_unit::batches_run() > before);
  }
  SECTION("into a join")
  {
    run_ok("CREATE TABLE lines AS SELECT i::INTEGER AS k FROM range(1, 5) t(i);");
    run_ok("CHECKPOINT;");
    compare_in_meld(
      "SELECT l_linenumber, count(*), sum(l_extendedprice) FROM lineitem "
      "JOIN lines ON l_linenumber = lines.k "
      "WHERE l_extendedprice * l_discount > 0.5 GROUP BY l_linenumber");
  }
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld runs an inner hash join and what is above it",
                 "[meld_units][integration]")
{
  // Some orders have no lines and some lines no order; o_limit is NULL for every seventh order.
  run_ok(
    "CREATE TABLE orders AS SELECT (i * 3)::BIGINT AS o_orderkey, "
    "CASE WHEN i % 7 = 0 THEN NULL ELSE (i % 40)::DOUBLE END AS o_limit "
    "FROM range(20000) t(i);");
  run_ok("CHECKPOINT;");
  auto const joins_in_meld = [] {
    auto const placements = sirius::meld::latest_placements();
    return std::count_if(placements.begin(), placements.end(), [](auto const& placed) {
      return placed.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN && placed.in_meld();
    });
  };
  SECTION("into an ORDER BY, with a condition beside the key")
  {
    compare_gpu_vs_cpu_ordered(
      "SELECT l_orderkey, l_quantity, o_limit, l_extendedprice * 2 AS twice FROM lineitem "
      "JOIN orders ON l_orderkey = o_orderkey AND l_quantity < o_limit "
      "WHERE l_discount > 0.03 ORDER BY l_orderkey, l_quantity, twice");
    CHECK(joins_in_meld() == 1);
  }
  SECTION("into an aggregate")
  {
    compare_in_meld(
      "SELECT l_linenumber, count(*), sum(l_extendedprice) FROM lineitem "
      "JOIN orders ON l_orderkey = o_orderkey GROUP BY l_linenumber");
    CHECK(joins_in_meld() == 1);
  }
  SECTION("with the table built once for the probe batches")
  {
    // Lines in many batches against orders in few, which runs the join BUILD_PROBE.
    sirius::test::scoped_setting small_batches(*con, "scan_task_batch_size", 256 * 1024);
    sirius::test::scoped_setting small_concat(*con, "concat_batch_bytes", 256 * 1024);
    auto const tables  = sirius::meld::meld_unit::tables_built();
    auto const batches = sirius::meld::meld_unit::batches_run();
    compare_in_meld(
      "SELECT l_linenumber, count(*), sum(l_extendedprice) FROM lineitem "
      "JOIN orders ON l_orderkey = o_orderkey GROUP BY l_linenumber");
    CHECK(joins_in_meld() == 1);
    auto const built = sirius::meld::meld_unit::tables_built() - tables;
    INFO("tables built " << built << ", batches run "
                         << sirius::meld::meld_unit::batches_run() - batches);
    CHECK(built > 0);
    CHECK(sirius::meld::meld_unit::batches_run() - batches > 2 * built);
  }
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld answers the rows of a projection over the groups Sirius merged",
                 "[meld_units][integration]")
{
  // Meld does not support the floating point key, so what it runs is the projection. A quantity of
  // 1 divides by zero.
  auto const before = sirius::meld::meld_unit::batches_run();
  compare_gpu_vs_cpu_ordered(
    "SELECT l_quantity, sum(l_extendedprice) / (l_quantity - 1) AS share, "
    "sum(l_extendedprice) / count(*) AS price FROM lineitem GROUP BY l_quantity "
    "ORDER BY l_quantity");
  CHECK(sirius::meld::meld_unit::batches_run() > before);
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld does not support a floating point key",
                 "[meld_units][integration]")
{
  compare_without_meld("SELECT l_quantity, count(*) FROM lineitem GROUP BY l_quantity");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld does not support a COUNT(DISTINCT)",
                 "[meld_units][integration]")
{
  compare_without_meld(
    "SELECT l_linenumber, count(DISTINCT l_suppkey) FROM lineitem GROUP BY l_linenumber");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld does not support an integer sum",
                 "[meld_units][integration]")
{
  compare_without_meld("SELECT sum(l_quantity::INTEGER) FROM lineitem WHERE l_discount > 0.03");
  compare_without_meld(
    "SELECT l_linenumber, sum(l_quantity::INTEGER) FROM lineitem GROUP BY l_linenumber");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld does not cast where an earlier operand of AND or OR settles the filter",
                 "[meld_units][integration]")
{
  sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
  run_ok(
    "CREATE TABLE narrowed AS SELECT CASE WHEN i % 2 = 0 THEN 128 ELSE 1 END::INTEGER AS x "
    "FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  // 128 does not fit a TINYINT, and only the earlier operand keeps the cast from it.
  compare_in_meld("SELECT count(*) FROM narrowed WHERE x > 127 OR CAST(x AS TINYINT) = 1");
  compare_in_meld("SELECT count(*) FROM narrowed WHERE x <= 127 AND CAST(x AS TINYINT) = 1");

  // Nothing settles the filter before the cast here, so it is cast, and fails, as in DuckDB.
  auto result = con->Query("SELECT count(*) FROM narrowed WHERE x < 0 OR CAST(x AS TINYINT) = 1");
  REQUIRE(result->HasError());
  CHECK_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("out of range"));
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld is not used when meld_units is off",
                 "[meld_units][integration]")
{
  run_ok("SET meld_units = false;");
  compare_without_meld(over(q6, "lineitem"));
}

namespace {

/// Creates `edge`: decimals, dates and strings at the edges of what DuckDB computes on them, multi-
/// byte characters and infinite dates among them.
void create_edge_table(sirius::test::GpuExecutionFixture& fixture)
{
  fixture.run_ok(
    "CREATE TABLE edge AS SELECT v.* FROM (VALUES "
    "(1::INTEGER, 'a'::VARCHAR, 2.50::DECIMAL(15, 2), DATE '1994-01-01', 2.675::DOUBLE), "
    "(2, 'é', -2.50, 'infinity'::DATE, -2.5), "
    "(3, 'aé', 2.49, '-infinity'::DATE, 0.1), "
    "(4, '日本', 12.00, DATE '2000-02-29', 1.005), "
    "(5, 'x日z', -0.05, NULL, -0.125), "
    "(6, ' 12 ', NULL, DATE '1969-12-31', 12.5), "
    "(7, '2.675', 0.55, DATE '1994-03-01', 3.5), "
    "(8, '1994-03-01', 999.99, DATE '2024-12-31', -0.5), "
    "(-9, 'abc', -999.99, DATE '0001-01-01', 0.0), "
    "(10, NULL, 1.05, DATE '1994-06-15', NULL), "
    "(11, '', -1.05, DATE '1995-01-01', 7.0)) v(i, s, d, dt, x), range(50) r;");
  fixture.run_ok("CHECKPOINT;");
}

}  // namespace

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld casts to and from decimals as DuckDB does",
                 "[meld_units][integration]")
{
  create_edge_table(*this);
  compare_in_meld("SELECT CAST(d AS DECIMAL(18, 4)) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT CAST(i AS DECIMAL(5, 1)) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT sum(CAST(i AS DECIMAL(5, 1))) FROM edge");
  auto const before = sirius::meld::meld_unit::batches_run();
  compare_gpu_vs_cpu_approx("SELECT sum(CAST(d AS DOUBLE)) FROM edge", {0});
  CHECK(sirius::meld::meld_unit::batches_run() > before);
  // Meld refuses a cast to VARCHAR when it checks the plan.
  compare_without_meld("SELECT CAST(i AS VARCHAR) k, count(*) FROM edge GROUP BY k");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld reports overflow where DuckDB caps at 18 digits where it does not fit",
                 "[meld_units][integration]")
{
  // DuckDB types a product of two DECIMAL(10, 0) as DECIMAL(18, 0), not the DECIMAL(20, 0) that
  // holds every product, and checks it. 3000000000 * 3000000000 fits an int64 but not 18 digits;
  // 333333333 * 3000000000 fits both.
  run_ok(
    "CREATE TABLE capped AS SELECT "
    "CASE WHEN i = 0 THEN 3000000000 WHEN i = 1 THEN 333333333 ELSE i END::DECIMAL(10, 0) AS a, "
    "3000000000::DECIMAL(10, 0) AS b FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  auto const type = con->Query("SELECT typeof(a * b) FROM capped LIMIT 1");
  REQUIRE_FALSE(type->HasError());
  REQUIRE(type->Collection().GetValue(0, 0).ToString() == "DECIMAL(18,0)");

  compare_in_meld("SELECT sum(a * b) FROM capped WHERE a < 3000000000");

  // Meld takes the query, and the batch it fails in is not counted as run.
  auto const before = sirius::meld::meld_unit::plans_parsed();
  auto result       = con->Query("SELECT sum(a * b) FROM capped");
  REQUIRE(result->HasError());
  CHECK_THAT(result->GetError(),
             Catch::Matchers::ContainsSubstring("Overflow in multiplication of DECIMAL(18)"));
  CHECK(sirius::meld::meld_unit::plans_parsed() > before);
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld groups by the strings of a host pin, without CPU replay",
                 "[meld_units][integration]")
{
  // Sirius moves a host pin's strings to the GPU through 64-bit offsets, however few characters
  // they hold, and without CPU replay a run Meld failed would fail the query.
  sirius::test::scoped_sirius_setting no_replay(*con, "enable_duckdb_fallback", false);
  run_ok(
    "CREATE TABLE flags AS SELECT CASE WHEN i % 3 = 0 THEN 'A' ELSE 'NO' END AS f, "
    "(i % 64)::DOUBLE AS v FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("CALL pin_table(format='duckdb', name='flags', tier='host');");
  compare_in_meld("SELECT f, count(*), sum(v) FROM flags GROUP BY f");
  run_ok("CALL unpin_table('flags');");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld matches LIKE against multi-byte characters as DuckDB does",
                 "[meld_units][integration]")
{
  create_edge_table(*this);
  // So the patterns reach Meld, where a scan would take them in its own place.
  sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE 'a%é'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE 'x日%'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE '%本'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE '%日%'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE 'a_'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE '_日%'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s LIKE '%_本'");
  compare_in_meld("SELECT count(*) FROM edge WHERE s NOT LIKE '_%'");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld takes a substring from a start of zero or below, and of a negative length, "
                 "as DuckDB does",
                 "[meld_units][integration]")
{
  create_edge_table(*this);
  compare_in_meld("SELECT substring(s, 0, 2) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT substring(s, -2, 2) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT substring(s, -1, -2) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT substring(s, 1, 0) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT substring(s, 3, 2) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT count(*) FROM edge WHERE substring(s, 0, 2) = 'a'");
}

TEST_CASE_METHOD(MeldUnitsFixture,
                 "Meld answers NULL for the year of an infinite date, as DuckDB does",
                 "[meld_units][integration]")
{
  create_edge_table(*this);
  // So the filters reach Meld, where a scan would take them in its own place.
  sirius::test::disabled_optimizers_guard no_pushdown(*con, "filter_pushdown");
  compare_in_meld("SELECT year(dt) k, count(*) FROM edge GROUP BY k");
  compare_in_meld("SELECT count(*) FROM edge WHERE year(dt) > 1990");
  compare_in_meld("SELECT count(year(dt)), min(year(dt)), max(year(dt)) FROM edge");
  compare_in_meld("SELECT count(*) FROM edge WHERE dt < 'infinity'::DATE");
  compare_in_meld("SELECT count(*) FROM edge WHERE dt > '-infinity'::DATE");
}
