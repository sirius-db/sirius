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

// A deferral installed and executed by a real query, end to end. GPU required.
// SQL enable_late_materialization selects the query-local policy; it defaults to true.
//
// Everything else in the suite tests a half: the walk decides on hand-built
// plans, the port materializes against a hand-built pin. Only here does a plan
// the generator built carry a payload across the wrap chain it actually
// inserts, substituted by the scan that served it and restored by the operator
// that reads it.
//
// THE ASSERTION IS TWO-PART, and the second half is what makes the first mean
// anything: the answer must match the CPU's, AND a deferral must actually have
// installed. A query that deferred nothing also returns the right answer.
//
// Shape: three wide strings from a pinned table ride two INNER joins and the
// aggregate that GROUPS on them, materializing one row per group at the far end
// — q10's shape in miniature. Reading them as aggregate inputs instead puts the
// port above a join fan-out, which the plan pass now refuses: the gather would
// run over the joined rows rather than the ones the scan produced.
//
// The pinned table is FOUR parquet files, so that on two GPUs a small batch
// size spreads its chunks over both and the port has to gather some of them
// from the GPU it is not on. The [multi_gpu] case asserts that it did.
//
// The last case pins the same table COMPRESSED across two GPUs. A compressed
// chunk decodes only on the GPU that holds it, so the installer must decline
// the deferral, and the query must still come back right as an ordinary scan.

#include "sirius_context.hpp"

#include <catch.hpp>
#include <compression/decompression_pushdown_policy.hpp>
#include <late_mat/column_origin.hpp>
#include <late_mat/defer_directive.hpp>
#include <late_mat/materialize.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pinned_entry_census.hpp>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::int64_t kCustomerFiles    = 4;
constexpr std::int64_t kCustomersPerFile = 20'000;
constexpr std::int64_t kCustomers        = kCustomerFiles * kCustomersPerFile;
constexpr std::int64_t kOrders           = 60'000;
constexpr std::int64_t kLines            = 120'000;

/// The payload columns are wide enough to clear the policy's value floor
/// (3 x 24 B estimated, less the 8 B rowid) and are touched only by the
/// aggregate at the far end. TWO joins, because the floor is four port
/// crossings and one join's wrap chain is three: a join streams into the
/// group-by that consumes it, so there is no port between those two.
constexpr char const* kQuery =
  "SELECT c.c_custkey, c.c_name, c.c_address, c.c_comment, count(*) AS n "
  "FROM read_parquet('{C}') c "
  "JOIN read_parquet('{O}') o ON c.c_custkey = o.o_custkey "
  "JOIN read_parquet('{L}') l ON o.o_orderkey = l.l_orderkey "
  "GROUP BY c.c_custkey, c.c_name, c.c_address, c.c_comment "
  "ORDER BY c.c_custkey";

/// The same ride beside a SUM over DECIMAL(7,2), TPC-DS q68's shape. DuckDB declares the SUM
/// DECIMAL(38,2), so the port expects DECIMAL128 there, while the grouped aggregate emits
/// DECIMAL64. A port matching its batch by exact schema declines it and returns the rowids as the
/// names.
constexpr char const* kDecimalSumQuery =
  "SELECT c.c_custkey, c.c_name, c.c_address, c.c_comment, count(*) AS n, "
  "       sum(l.l_amount) AS amount "
  "FROM read_parquet('{C}') c "
  "JOIN read_parquet('{O}') o ON c.c_custkey = o.o_custkey "
  "JOIN read_parquet('{L}') l ON o.o_orderkey = l.l_orderkey "
  "GROUP BY c.c_custkey, c.c_name, c.c_address, c.c_comment "
  "ORDER BY c.c_custkey";

std::string query_for(std::string const& customer_glob,
                      fs::path const& orders,
                      fs::path const& lines,
                      char const* query = kQuery)
{
  std::string sql = query;
  sql.replace(sql.find("{C}"), 3, customer_glob);
  sql.replace(sql.find("{O}"), 3, orders.string());
  sql.replace(sql.find("{L}"), 3, lines.string());
  return sql;
}

/// The customer table as kCustomerFiles files of consecutive key ranges, so
/// c_custkey is distinct over the whole pin and each file can become its own
/// chunk.
void generate_parquet(fs::path const& customer_dir, fs::path const& orders, fs::path const& lines)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  fs::create_directories(customer_dir);
  for (std::int64_t file = 0; file < kCustomerFiles; ++file) {
    auto const path  = customer_dir / ("customer_" + std::to_string(file) + ".parquet");
    auto const first = file * kCustomersPerFile;
    auto r           = gen.Query(
      "COPY (SELECT range AS c_custkey, "
                "             'Customer#' || lpad(CAST(range AS VARCHAR), 12, '0') AS c_name, "
                "             'address-' || repeat(CAST(range % 97 AS VARCHAR), 6) AS c_address, "
                "             'comment for customer ' || CAST(range AS VARCHAR) AS c_comment "
                "      FROM range(" +
      std::to_string(first) + ", " + std::to_string(first + kCustomersPerFile) + ")) TO " +
      sirius::test::sql_literal(path.string()) + " (FORMAT PARQUET);");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
  }

  auto r = gen.Query(
    "COPY (SELECT range AS o_orderkey, "
    "             range % " +
    std::to_string(kCustomers) +
    " AS o_custkey, "
    "             CAST(range % 3 AS VARCHAR) AS o_status "
    "      FROM range(" +
    std::to_string(kOrders) + ")) TO " + sirius::test::sql_literal(orders.string()) +
    " (FORMAT PARQUET);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());

  r = gen.Query("COPY (SELECT range AS l_linekey, range % " + std::to_string(kOrders) +
                " AS l_orderkey, "
                "             CAST(range % 100000 AS DECIMAL(7,2)) AS l_amount "
                "      FROM range(" +
                std::to_string(kLines) + ")) TO " + sirius::test::sql_literal(lines.string()) +
                " (FORMAT PARQUET);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
}

std::vector<std::string> rows_of(duckdb::QueryResult& r)
{
  std::vector<std::string> rows;
  auto r_rows = r.Collection().GetRows();
  for (duckdb::idx_t i = 0; i < r_rows.size(); ++i) {
    std::string row;
    for (duckdb::idx_t c = 0; c < r.ColumnCount(); ++c) {
      row += r_rows.GetValue(c, i).ToString() + "|";
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

/// The ground truth: the same query on DuckDB with Sirius disabled.
std::vector<std::string> cpu_answer(std::string const& customer_glob,
                                    fs::path const& orders,
                                    fs::path const& lines,
                                    char const* query)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto r = con.Query(query_for(customer_glob, orders, lines, query));
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  return rows_of(*r);
}

/// The GPU limit is in bytes, not a fraction of the device: every case builds a context of its
/// own, and building one allocates and frees the whole limit to prime the pool. The pin's
/// exact-uniqueness cap and the dense-count-join budget are each 10% of the limit, about 215 MB
/// here against a 6.6 MB pin.
void write_config(fs::path const& yaml_path, int num_gpus, std::uint64_t scan_task_batch_size)
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: "
    << num_gpus
    << "\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_bytes: 2147483648\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: 32000000000\n"
       "      initial_number_pools: 10\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n"
       "  executor:\n";
  // Only the sirius scan backend serves more than one GPU.
  if (num_gpus > 1) {
    f << "    scan_manager:\n"
         "      backend: sirius\n";
  }
  f << "    pipeline:\n"
       "      num_threads: 4\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 10ms\n"
       "  operator_params:\n"
       "    scan_task_batch_size: "
    << scan_task_batch_size
    << "\n"
       "    max_sort_partition_bytes: 0\n"
       "    hash_partition_bytes: 100000000\n"
       "    concat_batch_bytes: 100000000\n"
       "    max_build_hash_table_bytes: 90000000\n";
}

/// Call @p visit on the pinned entry named @p pin_name. The walk's protocol is
/// "return true to keep going": a mismatch continues, the match stops it.
template <typename Visit>
void with_pin_entry(duckdb::Connection& con, std::string const& pin_name, Visit&& visit)
{
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  bool found = false;
  sirius_ctx->get_scan_manager().visit_pinned_entries(
    [&](std::string_view name, auto const& entry) {
      if (name != pin_name) { return true; }
      found = true;
      visit(entry);
      return false;
    });
  REQUIRE(found);
}

/// GPUs the pin's chunks landed on.
std::set<int> pin_devices(duckdb::Connection& con, std::string const& pin_name)
{
  std::set<int> devices;
  with_pin_entry(con, pin_name, [&](auto const& entry) {
    for (auto const* space : entry.chunk_memory_spaces) {
      if (space != nullptr) { devices.insert(space->get_device_id()); }
    }
    for (auto const& chunk : entry.device_chunks) {
      if (chunk.memory_space != nullptr) { devices.insert(chunk.memory_space->get_device_id()); }
    }
  });
  return devices;
}

/// How many of the pin's device chunks are stored compressed.
std::size_t compressed_chunks(duckdb::Connection& con, std::string const& pin_name)
{
  std::size_t count = 0;
  with_pin_entry(con, pin_name, [&](auto const& entry) {
    for (auto const& chunk : entry.device_chunks) {
      if (chunk.compressed) { ++count; }
    }
  });
  return count;
}

/// One plan block per customer column, in schema order: c_custkey, c_name,
/// c_address, c_comment. Bitpack on the key, the strings left as they are (the
/// GPU-tier shape the shipped plans take for wide text). Nothing here has to
/// shrink: the fraction gate is opened below so every chunk is STORED
/// compressed, which is the property under test.
constexpr char const* kCompressedPinPlan =
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> identity\n"
  "---\n"
  "input -> identity\n"
  "---\n"
  "input -> identity\n";

/// Stage compression for the pin_table that follows: a plan file for
/// @p pin_name in a directory of its own, and every chunk admitted whatever
/// its size or ratio.
void stage_compressed_pin(duckdb::Connection& con,
                          fs::path const& plan_dir,
                          std::string const& pin_name)
{
  fs::create_directories(plan_dir);
  {
    std::ofstream plan(plan_dir / (pin_name + ".txt"));
    plan << kCompressedPinPlan;
  }
  std::vector<std::string> const settings{
    "SET pin_table_compression = true;",
    "SET pin_table_compression_min_batch_size_bytes = 0;",
    "SET pin_table_compression_max_compressed_fraction = 2.0;",
    "SET pin_table_input_compression_plan_dir = " + sirius::test::sql_literal(plan_dir.string()) +
      ";"};
  for (auto const& sql : settings) {
    auto r = con.Query(sql);
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO(sql << ": " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
  }
}

/// What one run builds and must prove. Every run pins, queries, and compares
/// with the CPU; what else it has to show depends on the pin.
struct deferred_query_case {
  int num_gpus;
  std::uint64_t scan_task_batch_size;
  char const* tag;
  /// Pin the table compressed. Across GPUs the installer must then DECLINE the
  /// deferral, since a compressed chunk decodes only where it lives, and the
  /// query must still come back right as an ordinary scan.
  bool compressed_pin              = false;
  bool enable_late_materialization = true;
  char const* query                = kQuery;
};

/// Pin, run, compare with the CPU, and prove the deferral did what the case
/// says: installed (and, with more than one GPU, gathered from a GPU the port
/// was not on), or declined for the reason the installer gives.
void run_deferred_query(deferred_query_case const& c)
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{c.tag};
  auto const& tmp          = scratch.path();
  auto const customer_dir  = tmp / "customer";
  auto const customer_glob = (customer_dir / "*.parquet").string();
  auto const orders        = tmp / "orders.parquet";
  auto const lines         = tmp / "lineitem.parquet";
  generate_parquet(customer_dir, orders, lines);
  auto const expected = cpu_answer(customer_glob, orders, lines, c.query);
  REQUIRE_FALSE(expected.empty());

  auto yaml_path = tmp / "late_mat_query.yaml";
  write_config(yaml_path, c.num_gpus, c.scan_task_batch_size);

  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  auto fb  = con.Query("SET enable_duckdb_fallback = false;");
  REQUIRE(fb);
  REQUIRE_FALSE(fb->HasError());

  // c_custkey rides REAL — it is the join key and a group key — so proving it
  // distinct over the pin is what admits the ride past the aggregates. The
  // pin proves it, because late materialization is on.

  // The plan register is process-wide and keyed by pin name, so the compressed
  // pin gets a name of its own.
  std::string const pin_name =
    c.compressed_pin ? "late_mat_customer_compressed" : "late_mat_customer";
  if (c.compressed_pin) { stage_compressed_pin(con, tmp / "plans", pin_name); }

  // GPU tier: a deferral addresses rows by their position in device-resident
  // pinned storage, so nothing installs against a host pin.
  // Pin metadata must remain usable when a later query enables the optimization.
  REQUIRE_FALSE(con.Query("SET enable_late_materialization = false")->HasError());
  auto pin = con.Query("CALL pin_table(" + sirius::test::sql_literal(customer_glob) +
                       ", tier='gpu', name=" + sirius::test::sql_literal(pin_name) +
                       ", compression => " + (c.compressed_pin ? "true" : "false") + ");");
  REQUIRE(pin);
  if (pin->HasError()) { UNSCOPED_INFO("pin_table error: " << pin->GetError()); }
  REQUIRE_FALSE(pin->HasError());
  if (c.num_gpus > 1) {
    // Without chunks on both GPUs there is nothing remote for the port to gather.
    auto const devices = pin_devices(con, pin_name);
    INFO("pin landed on " << devices.size() << " GPU(s)");
    REQUIRE(devices.size() >= 2);
  }
  if (c.compressed_pin) {
    // A chunk that fell back to uncompressed storage would defer like any other
    // and prove nothing about the gate.
    auto const compressed = compressed_chunks(con, pin_name);
    INFO(compressed << " of the pin's chunks are stored compressed");
    REQUIRE(compressed > 0);
  }

  REQUIRE_FALSE(con
                  .Query(c.enable_late_materialization ? "SET enable_late_materialization = true"
                                                       : "SET enable_late_materialization = false")
                  ->HasError());
  auto const before        = sirius::late_mat::deferrals_installed();
  auto const remote_before = sirius::late_mat::remote_batches_materialized();
  // The installer says why it declined at INFO, and nowhere else.
  std::optional<sirius::test::scoped_recording_log_sink> logs;
  if (c.compressed_pin) { logs.emplace("info"); }
  auto res = con.Query(query_for(customer_glob, orders, lines, c.query));
  std::vector<sirius::test::recording_log_sink::record> records;
  if (logs) {
    records = logs->records();
    logs.reset();
  }
  REQUIRE(res);
  if (res->HasError()) { UNSCOPED_INFO("query error: " << res->GetError()); }
  REQUIRE_FALSE(res->HasError());
  REQUIRE(rows_of(*res) == expected);

  if (!c.enable_late_materialization) {
    REQUIRE(sirius::late_mat::deferrals_installed() == before);
  } else if (c.compressed_pin) {
    // The right answer alone proves nothing here: a deferral that installed
    // anyway could come back right by luck of placement. None may install, and
    // the installer must have given the multi-GPU reason.
    REQUIRE(sirius::late_mat::deferrals_installed() == before);
    REQUIRE(sirius::late_mat::remote_batches_materialized() == remote_before);
    bool declined = false;
    for (auto const& record : records) {
      if (record.message.find("not deferring") != std::string::npos &&
          record.message.find("spans more than one GPU and holds compressed chunks") !=
            std::string::npos) {
        declined = true;
        break;
      }
    }
    REQUIRE(declined);
  } else {
    // Without this the case above passes just as well on a query that deferred
    // nothing, which is the failure mode a correctness test is least able to see.
    REQUIRE(sirius::late_mat::deferrals_installed() > before);
    if (c.num_gpus > 1) {
      // And without this it passes just as well when every port task happened to
      // run on the GPU holding the rows it asked for.
      REQUIRE(sirius::late_mat::remote_batches_materialized() > remote_before);
    }
  }

  auto unpin = con.Query("CALL unpin_table(" + sirius::test::sql_literal(pin_name) + ");");
  REQUIRE(unpin);
  REQUIRE_FALSE(unpin->HasError());
}

}  // namespace

TEST_CASE("a deferred payload rides a real plan and comes back right", "[late_mat][deferred_query]")
{
  run_deferred_query({.num_gpus = 1, .scan_task_batch_size = 100'000'000, .tag = "late_mat_query"});
}

TEST_CASE("a deferred payload beside a decimal SUM comes back as values and not rowids",
          "[late_mat][deferred_query]")
{
  run_deferred_query({.num_gpus             = 1,
                      .scan_task_batch_size = 100'000'000,
                      .tag                  = "late_mat_query_decimal_sum",
                      .query                = kDecimalSumQuery});
}

TEST_CASE("a query can disable late materialization after pinning",
          "[late_mat][deferred_query][optimization_settings]")
{
  run_deferred_query({.num_gpus                    = 1,
                      .scan_task_batch_size        = 100'000'000,
                      .tag                         = "late_mat_query_disabled",
                      .enable_late_materialization = false});
}

TEST_CASE("a deferred payload pinned across two GPUs is gathered from both",
          "[late_mat][deferred_query][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  // 1 MB batches: each ~1.4 MB customer file becomes its own chunk, and the
  // pin's per-batch round-robin lands them on both GPUs.
  run_deferred_query(
    {.num_gpus = 2, .scan_task_batch_size = 1'000'000, .tag = "late_mat_query_2gpu"});
}

TEST_CASE("a compressed pin across two GPUs is declined and the query still comes back right",
          "[late_mat][deferred_query][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  run_deferred_query({.num_gpus             = 2,
                      .scan_task_batch_size = 1'000'000,
                      .tag                  = "late_mat_query_2gpu_compressed",
                      .compressed_pin       = true});
}

namespace {

// q10's DuckDB v2 shape in miniature: `nation` joins `customer` first, so its scan is listed
// before customer's. Both bundles can install on their own, at the same far consumer: nation's
// one wide name, and customer's three wide strings. The port carries one ride, so the bigger
// bundle has to own it and the smaller one ride along. The nation name is long enough to clear
// the value floor by itself, which is what used to let it claim the port first.
constexpr char const* kRiderQuery =
  "SELECT c.c_custkey, c.c_name, c.c_address, c.c_comment, n.n_name, count(*) AS n "
  "FROM read_parquet('{C}') c "
  "JOIN read_parquet('{N}') n ON c.c_nationkey = n.n_nationkey "
  "JOIN read_parquet('{O}') o ON c.c_custkey = o.o_custkey "
  "JOIN read_parquet('{L}') l ON o.o_orderkey = l.l_orderkey "
  "GROUP BY c.c_custkey, c.c_name, c.c_address, c.c_comment, n.n_name "
  "ORDER BY c.c_custkey";

struct rider_files {
  fs::path customer;
  fs::path nation;
  fs::path orders;
  fs::path lines;
};

std::string rider_query_for(rider_files const& files)
{
  std::string sql = kRiderQuery;
  sql.replace(sql.find("{C}"), 3, files.customer.string());
  sql.replace(sql.find("{N}"), 3, files.nation.string());
  sql.replace(sql.find("{O}"), 3, files.orders.string());
  sql.replace(sql.find("{L}"), 3, files.lines.string());
  return sql;
}

void generate_rider_parquet(rider_files const& files)
{
  // generate_parquet writes customer as a directory of files; this case writes its own single
  // customer file below, so point the generator's customer output somewhere unused.
  generate_parquet(files.customer.parent_path() / "unused_customer", files.orders, files.lines);
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  // Re-write customer with a nation key, and a nation table whose names are wide.
  auto r = gen.Query(
    "COPY (SELECT range AS c_custkey, range % 25 AS c_nationkey, "
    "             'Customer#' || lpad(CAST(range AS VARCHAR), 12, '0') AS c_name, "
    "             'address-' || repeat(CAST(range % 97 AS VARCHAR), 6) AS c_address, "
    "             'comment for customer ' || CAST(range AS VARCHAR) AS c_comment "
    "      FROM range(" +
    std::to_string(kCustomers) + ")) TO " + sirius::test::sql_literal(files.customer.string()) +
    " (FORMAT PARQUET);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  r = gen.Query(
    "COPY (SELECT range AS n_nationkey, "
    "             'NATION-' || lpad(CAST(range AS VARCHAR), 40, 'x') AS n_name "
    "      FROM range(25)) TO " +
    sirius::test::sql_literal(files.nation.string()) + " (FORMAT PARQUET);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
}

}  // namespace

TEST_CASE("the bigger bundle owns the port and the smaller one rides along",
          "[late_mat][deferred_query]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"late_mat_rider_query"};
  auto const& tmp = scratch.path();
  rider_files const files{tmp / "customer.parquet",
                          tmp / "nation.parquet",
                          tmp / "orders.parquet",
                          tmp / "lineitem.parquet"};
  generate_rider_parquet(files);

  std::vector<std::string> expected;
  {
    sirius::test::scoped_sirius_disable disable_sirius;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    auto r = con.Query(rider_query_for(files));
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    expected = rows_of(*r);
  }
  REQUIRE_FALSE(expected.empty());

  auto yaml_path = tmp / "late_mat_rider_query.yaml";
  write_config(yaml_path, /*num_gpus=*/1, /*scan_task_batch_size=*/100'000'000);
  sirius::test::shared_test_env local_env(yaml_path);
  auto con = local_env.make_connection();
  auto fb  = con.Query("SET enable_duckdb_fallback = false;");
  REQUIRE(fb);
  REQUIRE_FALSE(fb->HasError());

  for (auto const& [path, name] : {std::pair{files.customer, "late_mat_rider_customer"},
                                   std::pair{files.nation, "late_mat_rider_nation"}}) {
    auto pin = con.Query("CALL pin_table(" + sirius::test::sql_literal(path.string()) +
                         ", tier='gpu', name='" + name + "', compression => false);");
    REQUIRE(pin);
    if (pin->HasError()) { UNSCOPED_INFO("pin_table error: " << pin->GetError()); }
    REQUIRE_FALSE(pin->HasError());
  }

  auto const before = sirius::late_mat::deferrals_installed();
  auto res          = con.Query(rider_query_for(files));
  REQUIRE(res);
  if (res->HasError()) { UNSCOPED_INFO("query error: " << res->GetError()); }
  REQUIRE_FALSE(res->HasError());
  REQUIRE(rows_of(*res) == expected);

  // Both scans deferred: customer's bundle installed at the far consumer and nation's joined it as
  // a rider. If nation claimed the port first, customer's bundle could not install at all.
  CHECK(sirius::late_mat::deferrals_installed() >= before + 2);

  for (auto const* name : {"late_mat_rider_customer", "late_mat_rider_nation"}) {
    auto unpin = con.Query(std::string("CALL unpin_table('") + name + "');");
    REQUIRE(unpin);
    REQUIRE_FALSE(unpin->HasError());
  }
}

namespace {

/// The q10 shape over an integer customer table, so that a bitpack plan can compress every pinned
/// column, and a selective orders filter, so that the join publishes a filter into the customer
/// scan.
constexpr char const* kCompressedQuery =
  "SELECT c.c_custkey, c.c_a, c.c_b, c.c_c, count(*) AS n "
  "FROM read_parquet('{C}') c "
  "JOIN read_parquet('{O}') o ON c.c_custkey = o.o_custkey "
  "JOIN read_parquet('{L}') l ON o.o_orderkey = l.l_orderkey "
  "WHERE o.o_orderkey < 2000 "
  "GROUP BY c.c_custkey, c.c_a, c.c_b, c.c_c "
  "ORDER BY c.c_custkey";

std::string compressed_query_for(fs::path const& customer,
                                 fs::path const& orders,
                                 fs::path const& lines)
{
  std::string sql = kCompressedQuery;
  sql.replace(sql.find("{C}"), 3, customer.string());
  sql.replace(sql.find("{O}"), 3, orders.string());
  sql.replace(sql.find("{L}"), 3, lines.string());
  return sql;
}

}  // namespace

TEST_CASE("a compressed pin under filtered decode and late materialization answers correctly",
          "[late_mat][dynamic_filter][deferred_query][.late_mat_fused]")
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }

  sirius::test::scratch_dir scratch{"late_mat_compressed_query"};
  auto const& tmp   = scratch.path();
  auto const orders = tmp / "orders.parquet";
  auto const lines  = tmp / "lineitem.parquet";
  generate_parquet(tmp / "customer", orders, lines);
  auto const customer = tmp / "integer_customer.parquet";
  {
    sirius::test::scoped_sirius_disable disable_sirius;
    duckdb::DuckDB gen_db(nullptr);
    duckdb::Connection gen(gen_db);
    auto r = gen.Query(
      "COPY (SELECT range AS c_custkey, range * 7 AS c_a, range * 11 AS c_b, "
      "range * 13 AS c_c FROM range(" +
      std::to_string(kCustomers) + ")) TO " + sirius::test::sql_literal(customer.string()) +
      " (FORMAT PARQUET);");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
  }
  std::vector<std::string> expected;
  {
    sirius::test::scoped_sirius_disable disable_sirius;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    auto r = con.Query(compressed_query_for(customer, orders, lines));
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    expected = rows_of(*r);
  }
  REQUIRE_FALSE(expected.empty());

  auto yaml_path = tmp / "late_mat_compressed_query.yaml";
  write_config(yaml_path, /*num_gpus=*/1, /*scan_task_batch_size=*/100'000'000);
  {
    // One bitpack block per customer column, in schema order.
    std::ofstream plan(tmp / "late_mat_compressed_customer.txt");
    for (int column = 0; column < 4; ++column) {
      plan << (column == 0 ? "" : "---\n")
           << "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
    }
  }

  sirius::test::shared_test_env local_env(yaml_path);
  auto con    = local_env.make_connection();
  auto run_ok = [&con](std::string const& sql) {
    auto r = con.Query(sql);
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO(sql << ": " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
  };
  run_ok("SET enable_duckdb_fallback = false;");
  run_ok("SET pin_table_compression = true;");
  run_ok("SET pin_table_compression_min_batch_size_bytes = 0;");
  run_ok("SET pin_table_compression_max_compressed_fraction = 1000;");
  run_ok("SET pin_table_input_compression_plan_dir = " + sirius::test::sql_literal(tmp.string()) +
         ";");
  run_ok("CALL pin_table(" + sirius::test::sql_literal(customer.string()) +
         ", tier='gpu', name='late_mat_compressed_customer');");
  auto const census = sirius::test::census_entry(con, "late_mat_compressed_customer");
  REQUIRE(census.chunks > 0);
  REQUIRE(census.compressed_chunks == census.chunks);

  auto const before = sirius::late_mat::deferrals_installed();
  auto res          = con.Query(compressed_query_for(customer, orders, lines));
  REQUIRE(res);
  if (res->HasError()) { UNSCOPED_INFO("query error: " << res->GetError()); }
  REQUIRE_FALSE(res->HasError());
  REQUIRE(rows_of(*res) == expected);
  // A compressed origin cannot prove its deferred columns null-free, so no deferral installs over
  // it, and the decode keeps its dynamic membership probes. When compressed origins become
  // deferrable, this case must instead require an installed deferral, which then exercises
  // sirius_gpu_scan_operator::decode_consumer() withholding those probes.
  REQUIRE(sirius::late_mat::deferrals_installed() == before);

  run_ok("CALL unpin_table('late_mat_compressed_customer');");
  run_ok("SET pin_table_compression = false;");
}
