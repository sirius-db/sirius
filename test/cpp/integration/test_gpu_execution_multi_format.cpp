/*
 * Copyright 2025, Sirius Contributors.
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

/**
 * @file test_gpu_execution_multi_format.cpp
 * @brief Integration tests for multi-format scan support through gpu_execution.
 *
 * Each test runs the query through both GPU and CPU and compares results. The live
 * content covers hive-partitioned parquet scans; the CSV section (read_csv via the
 * generic duckdb_scan path) is currently disabled.
 */

#include "io/s3/duckdb_secret_config.hpp"
#include "op/scan/iceberg_dv_preparation.hpp"
#include "op/scan/puffin_reader.hpp"
#include "scan_manager/preparation_test_support.hpp"
#include "sirius/exception.hpp"
#include "yyjson.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/multi_file/multi_file_function.hpp>
#include <duckdb/common/multi_file/multi_file_reader.hpp>
#include <duckdb/common/multi_file/multi_file_states.hpp>
#include <duckdb/common/string_util.hpp>
#include <duckdb/common/types/blob.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <op/scan/iceberg_gpu_ingestible.hpp>
#include <op/scan/iceberg_metadata_connection.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/sirius_gpu_scan_operator.hpp>
#include <op/scan/table_scan/bound_read_view.hpp>
#include <op/sirius_physical_table_scan.hpp>
#include <op/sirius_physical_union.hpp>
#include <pipeline/sirius_pipeline.hpp>
#include <planner/connector_registry.hpp>
#include <planner/sirius_physical_plan_generator.hpp>
#include <signal.h>
#include <sirius_engine.hpp>
#include <spawn.h>
#include <sys/wait.h>
#include <transparent/read_view_registry.hpp>
#include <utils/child_process_environment.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>

namespace fs = std::filesystem;

namespace {
template <typename... Values>
struct scoped_test_reset {
  std::tuple<Values&...> values;
  ~scoped_test_reset()
  {
    std::apply([](auto&... value) { ((value = {}), ...); }, values);
  }
};
template <typename... Values>
auto reset_after_test(Values&... values)
{
  return scoped_test_reset<Values...>{{values...}};
}

struct preparation_test_state {
  using counters_type = sirius::op::scan::physical_check_counters;
  explicit preparation_test_state(std::shared_ptr<counters_type> counters,
                                  std::optional<bool> deferred = std::nullopt)
    : counters(std::move(counters))
  {
    if (deferred.has_value()) {
      provider->grant_bytes                            = 1024 * 1024;
      provider->return_null                            = !*deferred;
      this->counters->preparation_provider_for_testing = provider;
    }
    this->counters->iceberg_preparation_route_for_testing = [this](auto id, bool route) {
      routes.emplace_back(id, route);
    };
    this->counters->iceberg_statement_route_for_testing = [this](auto reason,
                                                                 auto const& decision) {
      admissions.push_back({std::string(reason), decision});
    };
    this->counters->iceberg_dv_phase_for_testing = [this](auto const& path, bool start) {
      if (!start) return;
      std::lock_guard lock(mutex);
      reads_started.push_back(path);
    };
    std::lock_guard lock(this->counters->units_mutex);
    for (auto const& [id, value] : this->counters->publications_by_query)
      previous_queries.insert(id);
  }
  ~preparation_test_state()
  {
    counters->preparation_provider_for_testing.reset();
    counters->iceberg_preparation_route_for_testing = {};
    counters->iceberg_statement_route_for_testing   = {};
    counters->iceberg_dv_phase_for_testing          = {};
  }
  std::vector<std::vector<std::string>> fetch(duckdb::QueryResult& result)
  {
    std::vector<std::vector<std::string>> rows;
    while (auto chunk = result.Fetch()) {
      for (duckdb::idx_t r = 0; r < chunk->size(); ++r) {
        std::vector<std::string> row;
        for (duckdb::idx_t c = 0; c < chunk->ColumnCount(); ++c)
          row.push_back(chunk->GetValue(c, r).ToString());
        rows.push_back(std::move(row));
      }
    }
    REQUIRE_FALSE(result.HasError());
    std::sort(rows.begin(), rows.end());
    return rows;
  }
  sirius::op::scan::scan_publication_observation publication()
  {
    std::lock_guard lock(counters->units_mutex);
    for (auto const& [id, value] : counters->publications_by_query)
      if (!previous_queries.contains(id)) return value;
    FAIL("no publication statistics for this query");
    return {};
  }
  std::shared_ptr<counters_type> counters;
  std::shared_ptr<sirius::scan_manager::test::test_reservation_provider> provider =
    std::make_shared<sirius::scan_manager::test::test_reservation_provider>();
  std::mutex mutex;
  std::vector<std::string> reads_started;
  std::vector<std::pair<uint64_t, bool>> routes;
  struct admission_record {
    std::string route_reason;
    sirius::scan_manager::admission_decision decision;
  };
  std::vector<admission_record> admissions;
  std::set<uint64_t> previous_queries;
};
}  // namespace

static fs::path get_project_root()
{
#ifdef SIRIUS_PROJECT_ROOT
  return fs::path(SIRIUS_PROJECT_ROOT);
#else
  return fs::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
#endif
}

/// Path of the equality-delete table @p name. generate_equality_delete_fixtures.py builds every
/// table once per process, into a scratch directory.
static std::string equality_fixture(std::string const& name)
{
  static sirius::test::scratch_dir generated("iceberg_equality");
  static bool ready = [] {
    auto const script =
      get_project_root() / "test/cpp/integration/data/generate_equality_delete_fixtures.py";
    auto const command = "python3 -B '" + script.string() + "' --no-verify --out '" +
                         generated.path().string() + "' > /dev/null";
    REQUIRE(std::system(command.c_str()) == 0);
    return true;
  }();
  (void)ready;
  auto const path = generated.path() / name;
  REQUIRE(fs::exists(path / "metadata/v1.metadata.json"));
  return path.string();
}

/// Writes a copy of the Avro file @p path whose last record is overwritten, with its block and
/// sync marker whole: the copy opens, and reading it fails when it gets to that record.
static std::string damaged_copy(std::string const& path)
{
  std::ifstream in(path, std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  REQUIRE(bytes.size() > 24);
  std::fill_n(bytes.end() - 24, 8, '\xff');
  auto const copy = path + ".damaged";
  std::ofstream(copy, std::ios::binary) << bytes;
  return copy;
}

struct sirius_config_env_guard {
  sirius_config_env_guard(const std::string& config_path)
  {
    setenv("SIRIUS_CONFIG_FILE", config_path.c_str(), 1);
  }
  ~sirius_config_env_guard() { unsetenv("SIRIUS_CONFIG_FILE"); }
};

/**
 * @brief How a query is expected to be routed by the transparent optimizer.
 *
 * Correctness alone cannot distinguish "the GPU computed the right answer" from "the GPU
 * declined and DuckDB computed the right answer" — both return the same rows. Every
 * comparison therefore asserts the route as well, so a silent regression to CPU shows up as a
 * test failure rather than a pass. This matters most for the iceberg cases below, where the
 * delete gate deliberately routes some tables to CPU: when a delete kind starts running on the
 * GPU, its expectation flips from `plan_fallback` to `gpu` and the assertion proves it.
 */
enum class gpu_route {
  gpu,              ///< Plan generated and executed on the GPU.
  plan_fallback,    ///< Declined at plan time (NotImplementedException) — DuckDB CPU ran it.
  runtime_fallback  ///< GPU plan installed, then failed at execute time — CPU fallback ran it.
};

/**
 * @brief Base fixture providing compare_gpu_vs_cpu for multi-format tests.
 */
class MultiFormatFixtureBase {
 public:
  MultiFormatFixtureBase()
  {
    if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
      con =
        std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
    } else {
      auto cfg_path = sirius::test::integration_config_path();
      REQUIRE(fs::exists(cfg_path));
      config_guard = std::make_unique<sirius_config_env_guard>(cfg_path.string());
      db           = sirius::test::open_sirius_db(nullptr, cfg_path);
      con          = std::make_unique<duckdb::Connection>(*db);
    }
  }

  static bool is_floating_point(duckdb::LogicalTypeId id)
  {
    return id == duckdb::LogicalTypeId::FLOAT || id == duckdb::LogicalTypeId::DOUBLE;
  }

  /// Collect all rows from a retained QueryResult as sorted vectors of stringified values.
  static std::vector<std::vector<std::string>> collect_rows(duckdb::QueryResult& result)
  {
    std::vector<std::vector<std::string>> rows;
    auto result_rows = result.Collection().GetRows();
    for (duckdb::idx_t r = 0; r < result_rows.size(); r++) {
      std::vector<std::string> row;
      row.reserve(result.ColumnCount());
      for (duckdb::idx_t c = 0; c < result.ColumnCount(); c++) {
        row.push_back(result_rows.GetValue(c, r).ToString());
      }
      rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  }

  /// Assert that `query` took `route`, in terms of the transparent-execution counters.
  static void require_route(const duckdb::SiriusContext::transparent_execution_stats& before,
                            const duckdb::SiriusContext::transparent_execution_stats& after,
                            gpu_route route)
  {
    switch (route) {
      case gpu_route::gpu:
        CHECK(after.read_view_mismatches == before.read_view_mismatches);
        sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1, 0);
        break;
      case gpu_route::plan_fallback:
        // create_plan threw NotImplementedException: no rebind, no GPU execution, one fallback.
        sirius::test::require_transparent_execution_delta(before, after, 0, 1, 0, 0);
        break;
      case gpu_route::runtime_fallback:
        // The rebind succeeded and the GPU operator ran, then bailed to the stashed CPU plan.
        sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1, 1);
        break;
    }
  }

  void compare_gpu_vs_cpu(const std::string& query,
                          std::optional<float> float_tolerance = std::nullopt,
                          gpu_route route                      = gpu_route::gpu)
  {
    // Enable transparent GPU execution
    con->Query("SET gpu_execution = true;");
    auto before_gpu_stats = sirius::test::get_transparent_execution_stats(*con);

    // Run on GPU (transparent — plain SQL goes through Sirius optimizer hook)
    auto gpu_result = con->Query(query);
    REQUIRE(gpu_result);
    if (gpu_result->HasError()) {
      UNSCOPED_INFO("transparent GPU execution error: " << gpu_result->GetError());
    }
    REQUIRE_FALSE(gpu_result->HasError());
    auto after_gpu_stats = sirius::test::get_transparent_execution_stats(*con);
    require_route(before_gpu_stats, after_gpu_stats, route);

    auto cpu_result = sirius::test::run_cpu_query(*con, query);

    REQUIRE(gpu_result->ColumnCount() == cpu_result->ColumnCount());
    REQUIRE(gpu_result->RowCount() == cpu_result->RowCount());
    REQUIRE(gpu_result->GetNames() == cpu_result->GetNames());
    REQUIRE(gpu_result->GetTypes().size() == cpu_result->GetTypes().size());
    for (duckdb::idx_t c = 0; c < gpu_result->GetTypes().size(); ++c) {
      CHECK(gpu_result->GetTypes()[c] == cpu_result->GetTypes()[c]);
    }

    // Build a per-column flag for which columns are floating-point.
    std::vector<bool> col_is_float(gpu_result->ColumnCount());
    for (duckdb::idx_t c = 0; c < gpu_result->ColumnCount(); c++) {
      col_is_float[c] = is_floating_point(gpu_result->GetTypes()[c].id());
    }

    // Collect and sort rows from already-materialized results for deterministic comparison.
    auto& gpu_mat = *gpu_result;
    auto& cpu_mat = *cpu_result;
    auto gpu_rows = collect_rows(gpu_mat);
    auto cpu_rows = collect_rows(cpu_mat);

    for (duckdb::idx_t r = 0; r < gpu_rows.size(); r++) {
      for (duckdb::idx_t c = 0; c < gpu_rows[r].size(); c++) {
        if (float_tolerance.has_value() && col_is_float[c]) {
          double gpu_d = std::stod(gpu_rows[r][c]);
          double cpu_d = std::stod(cpu_rows[r][c]);
          double diff  = std::fabs(gpu_d - cpu_d);
          if (diff > static_cast<double>(float_tolerance.value())) {
            UNSCOPED_INFO("Row " << r << " Col " << c << " float mismatch: GPU=[" << gpu_d
                                 << "] CPU=[" << cpu_d << "] diff=" << diff
                                 << " tolerance=" << float_tolerance.value());
            REQUIRE(diff <= static_cast<double>(float_tolerance.value()));
          }
        } else {
          if (gpu_rows[r][c] != cpu_rows[r][c]) {
            UNSCOPED_INFO("Row " << r << " Col " << c << " mismatch: GPU=[" << gpu_rows[r][c]
                                 << "] CPU=[" << cpu_rows[r][c] << "]");
          }
          REQUIRE(gpu_rows[r][c] == cpu_rows[r][c]);
        }
      }
    }
  }

  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;
  std::unique_ptr<sirius_config_env_guard> config_guard;
};

class ParquetCountCarrierFixture : public MultiFormatFixtureBase {
 public:
  ParquetCountCarrierFixture() : scratch{"parquet_count_carrier"}
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB writer_db(nullptr);
    duckdb::Connection writer(writer_db);
    std::string const rows =
      "SELECT i::BIGINT AS id, (i * 0.25)::DOUBLE AS amount, "
      "('label-' || i)::VARCHAR AS label, (i % 100)::SMALLINT AS small, "
      "DATE '2024-01-01' + i::INTEGER AS day, "
      "CASE WHEN i % 3 = 0 THEN NULL::BOOLEAN ELSE i % 2 = 0 END AS flag "
      "FROM range(257) t(i)";
    auto write = [&](std::string const& relative_path, std::string const& query) {
      fs::create_directories((scratch.path() / relative_path).parent_path());
      auto result = writer.Query("COPY (" + query + ") TO " + scratch.file_literal(relative_path) +
                                 " (FORMAT PARQUET)");
      INFO(relative_path);
      REQUIRE(result);
      if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
      REQUIRE_FALSE(result->HasError());
      REQUIRE(fs::file_size(scratch.path() / relative_path) > 0);
    };
    write("flat.parquet", rows);
    write("parts/a.parquet", rows + " WHERE i < 129");
    write("parts/b.parquet", rows + " WHERE i >= 129");
    write("hive/part=2024/a.parquet", rows + " WHERE i < 129");
    write("hive/part=2025/b.parquet", rows + " WHERE i >= 129");
    write("evolved/part=2024/a.parquet", rows + " WHERE i < 129");
    write("evolved/part=2025/b.parquet",
          "SELECT id, amount, label, small, day FROM (" + rows + ") WHERE id >= 129");
    write("strings.parquet", "SELECT 'a-' || i AS a, 'b-' || i AS b FROM range(257) t(i)");
    write("null_carrier.parquet",
          "SELECT CASE WHEN i % 4 = 0 THEN NULL::BIGINT ELSE i END AS id, "
          "NULL::BOOLEAN AS flag FROM range(257) t(i)");
    write("empty.parquet", rows + " WHERE false");
    // `v` is INTEGER in one file and BIGINT in the other, and equal to `k` in both.
    write("drift/a.parquet",
          "SELECT (i % 7)::INTEGER AS k, (i % 7)::INTEGER AS v FROM range(129) t(i)");
    write("drift/b.parquet",
          "SELECT (i % 7)::INTEGER AS k, (i % 7)::BIGINT AS v FROM range(128) t(i)");
    // Keep COUNT(*) in the scan instead of answering it from parquet statistics.
    optimizer_guard =
      std::make_unique<sirius::test::disabled_optimizers_guard>(*con, "statistics_propagation");
  }

  std::string scan(std::string const& relative_path, bool hive = false) const
  {
    return "read_parquet(" + scratch.file_literal(relative_path) +
           (hive ? ", hive_partitioning=true)" : ", hive_partitioning=false)");
  }

  sirius::test::scratch_dir scratch;
  std::unique_ptr<sirius::test::disabled_optimizers_guard> optimizer_guard;
};

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet flat count star and filtered counts match the CPU oracle",
                 "[integration][scan][parquet][gpu][carrier]")
{
  SECTION("count star includes rows with a null carrier")
  {
    compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("flat.parquet"));
  }
  SECTION("predicate on a non-carrier column")
  {
    compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("flat.parquet") + " WHERE id >= 129");
  }
  SECTION("all-pruned data predicate")
  {
    compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("flat.parquet") + " WHERE id < 0");
  }
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet counts remain correct with an entirely null carrier column",
                 "[integration][scan][parquet][gpu][carrier]")
{
  compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("null_carrier.parquet"));
  compare_gpu_vs_cpu("SELECT count(id) FROM " + scan("null_carrier.parquet"));
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet partition-only grouped counts match the CPU oracle",
                 "[integration][scan][parquet][gpu][carrier]")
{
  compare_gpu_vs_cpu("SELECT part, count(*) FROM " + scan("hive/part=*/*.parquet", true) +
                     " GROUP BY part ORDER BY part");
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet multi-file count star matches the CPU oracle",
                 "[integration][scan][parquet][gpu][carrier]")
{
  compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("parts/*.parquet"));
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet partition counts tolerate a missing non-output carrier candidate",
                 "[integration][scan][parquet][gpu][carrier][schema_evolution]")
{
  compare_gpu_vs_cpu("SELECT part, count(*) FROM read_parquet(" +
                     scratch.file_literal("evolved/part=*/*.parquet") +
                     ", hive_partitioning=true, union_by_name=true) GROUP BY part ORDER BY part");
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet type drift under a FIRST input is refused by the scan",
                 "[integration][scan][parquet][gpu][schema_evolution][distinct]")
{
  std::string const drift = "read_parquet(" + scratch.file_literal("drift/*.parquet") +
                            ", union_by_name=true, hive_partitioning=false)";
  // A FIRST's input is semantic, so the scan refuses the drift before cuDF concatenates both
  // widths; the CPU answers.
  for (auto const& query : {"SELECT k, first(v) FROM " + drift + " GROUP BY k",
                            "SELECT DISTINCT ON (k) k, v FROM " + drift}) {
    INFO(query);
    sirius::test::scoped_recording_log_sink logs;
    compare_gpu_vs_cpu(query, std::nullopt, gpu_route::runtime_fallback);
    bool refused = false;
    for (auto const& record : logs.records())
      if (record.message.find("Parquet column 'v' has unqualified type drift from INTEGER to "
                              "BIGINT") != std::string::npos)
        refused = true;
    CHECK(refused);
  }
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet all-varchar count star matches the CPU oracle",
                 "[integration][scan][parquet][gpu][carrier]")
{
  compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("strings.parquet"));
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet columns keep their values under column aliases",
                 "[integration][scan][parquet][gpu]")
{
  // The aliases trade the names of two same-typed columns. A scan that reads its columns by the
  // aliased names returns each one's values under the other's name.
  compare_gpu_vs_cpu("SELECT * FROM " + scan("strings.parquet") + " AS t(b, a)");
  // A filter on a column the query does not return is resolved by name as well; by the aliased
  // names it would test the other column's values and keep no row.
  auto const filtered = "SELECT a FROM " + scan("strings.parquet") + " AS t(b, a) WHERE b = 'a-0'";
  compare_gpu_vs_cpu(filtered);
  auto const rows = con->Query(filtered);
  REQUIRE(rows->RowCount() == 1);
  CHECK(rows->Collection().GetValue(0, 0).ToString() == "b-0");
}

TEST_CASE_METHOD(ParquetCountCarrierFixture,
                 "parquet empty-file count star matches the CPU oracle",
                 "[integration][scan][parquet][gpu][carrier]")
{
  compare_gpu_vs_cpu("SELECT count(*) FROM " + scan("empty.parquet"));
}

/**
 * @brief CSV test fixture.
 *
 * Generates CSV files from the existing parquet test data into a temp directory,
 * then creates views using read_csv(). This tests the generic duckdb_scan path
 * that routes non-parquet table functions through DuckDB's scan infrastructure.
 */
// class GPUExecutionCSVFixture : public MultiFormatFixtureBase {
//  public:
//   GPUExecutionCSVFixture()
//   {
//     auto parquet_dir = fs::path(__FILE__).parent_path() / "data/parquet";
//     csv_dir          = fs::temp_directory_path() / "sirius_test_csv";
//     fs::create_directories(csv_dir);

//     // Export parquet to CSV
//     std::vector<std::string> tables = {
//       "nation", "region", "customer", "orders", "lineitem", "part", "partsupp", "supplier"};

//     for (const auto& tbl : tables) {
//       auto pq_path  = parquet_dir / (tbl + ".parquet");
//       auto csv_path = csv_dir / (tbl + ".csv");
//       if (!fs::exists(pq_path)) continue;

//       auto result = con->Query("COPY (SELECT * FROM read_parquet('" + pq_path.string() +
//                                "')) TO '" + csv_path.string() + "' (HEADER, DELIMITER ',');");
//       REQUIRE(result);
//       REQUIRE_FALSE(result->HasError());
//     }

//     // Create views from CSV files
//     for (const auto& tbl : tables) {
//       auto csv_path = csv_dir / (tbl + ".csv");
//       if (!fs::exists(csv_path)) continue;

//       auto result = con->Query("CREATE VIEW " + tbl + " AS SELECT * FROM read_csv('" +
//                                csv_path.string() + "');");
//       REQUIRE(result);
//       REQUIRE_FALSE(result->HasError());
//     }
//   }

//   ~GPUExecutionCSVFixture() { fs::remove_all(csv_dir); }

//   fs::path csv_dir;
// };

// //===----------------------------------------------------------------------===//
// // CSV Scan tests
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - scan single column",
//                  "[.][integration][gpu_execution][csv][scan]")
// {
//   compare_gpu_vs_cpu("select n_nationkey from nation;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - scan multiple columns",
//                  "[.][integration][gpu_execution][csv][scan]")
// {
//   compare_gpu_vs_cpu("select n_nationkey, n_regionkey, n_name from nation;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - scan all columns",
//                  "[.][integration][gpu_execution][csv][scan]")
// {
//   compare_gpu_vs_cpu("select * from region;");
// }

// //===----------------------------------------------------------------------===//
// // CSV Filter tests (exercises BoundConstantExpression with various types)
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - filter integer equality",
//                  "[.][integration][gpu_execution][csv][filter]")
// {
//   compare_gpu_vs_cpu("select n_nationkey, n_name from nation where n_regionkey = 1;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - filter string equality",
//                  "[.][integration][gpu_execution][csv][filter]")
// {
//   compare_gpu_vs_cpu("select r_regionkey from region where r_name = 'EUROPE';");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - filter date comparison",
//                  "[.][integration][gpu_execution][csv][filter]")
// {
//   // This tests the TIMESTAMP_DAYS constant materializer fix
//   compare_gpu_vs_cpu(
//     "select o_orderkey, o_totalprice from orders "
//     "where o_orderdate >= date '1995-01-01' and o_orderdate < date '1995-04-01';");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - filter date between",
//                  "[.][integration][gpu_execution][csv][filter]")
// {
//   // DuckDB may rewrite >= AND < to BETWEEN, exercising the BoundBetweenExpression path
//   compare_gpu_vs_cpu(
//     "select o_orderkey from orders "
//     "where o_orderdate between date '1995-01-01' and date '1995-03-31';");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - filter float comparison",
//                  "[.][integration][gpu_execution][csv][filter]")
// {
//   // CSV reads DECIMAL columns as DOUBLE — tests FLOAT64 filter path
//   compare_gpu_vs_cpu("select l_orderkey from lineitem where l_discount > 0.05;", 0.001f);
// }

// //===----------------------------------------------------------------------===//
// // CSV Aggregation tests
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - group by with sum",
//                  "[.][integration][gpu_execution][csv][aggregate]")
// {
//   compare_gpu_vs_cpu("select n_regionkey, count(*) as cnt from nation group by n_regionkey;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - aggregate with float columns",
//                  "[.][integration][gpu_execution][csv][aggregate]")
// {
//   // Tests SUM/AVG on DOUBLE (CSV-inferred type)
//   compare_gpu_vs_cpu(
//     "select l_returnflag, sum(l_quantity) as sum_qty, avg(l_extendedprice) as avg_price "
//     "from lineitem group by l_returnflag;",
//     0.01f);
// }

// //===----------------------------------------------------------------------===//
// // CSV Join tests
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - inner join",
//                  "[.][integration][gpu_execution][csv][join]")
// {
//   compare_gpu_vs_cpu(
//     "select n.n_name, r.r_name from nation n inner join region r "
//     "on n.n_regionkey = r.r_regionkey;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - multi table join",
//                  "[.][integration][gpu_execution][csv][join]")
// {
//   compare_gpu_vs_cpu(
//     "select c.c_name, n.n_name from customer c "
//     "inner join nation n on c.c_nationkey = n.n_nationkey "
//     "inner join region r on n.n_regionkey = r.r_regionkey "
//     "where r.r_name = 'EUROPE' "
//     "order by c.c_name limit 10;");
// }

// //===----------------------------------------------------------------------===//
// // CSV TPC-H representative queries
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - tpch q1 pricing summary",
//                  "[.][integration][gpu_execution][csv][tpch]")
// {
//   compare_gpu_vs_cpu(
//     "select l_returnflag, l_linestatus, "
//     "sum(l_quantity) as sum_qty, "
//     "sum(l_extendedprice) as sum_base_price, "
//     "sum(l_extendedprice * (1 - l_discount)) as sum_disc_price "
//     "from lineitem "
//     "where l_shipdate <= date '1998-09-02' "
//     "group by l_returnflag, l_linestatus "
//     "order by l_returnflag, l_linestatus;",
//     0.01f);
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - tpch q3 shipping priority",
//                  "[.][integration][gpu_execution][csv][tpch]")
// {
//   compare_gpu_vs_cpu(
//     "select l_orderkey, "
//     "sum(l_extendedprice * (1 - l_discount)) as revenue, "
//     "o_orderdate, o_shippriority "
//     "from customer "
//     "inner join orders on c_custkey = o_custkey "
//     "inner join lineitem on l_orderkey = o_orderkey "
//     "where c_mktsegment = 'BUILDING' "
//     "and o_orderdate < date '1995-03-15' "
//     "and l_shipdate > date '1995-03-15' "
//     "group by l_orderkey, o_orderdate, o_shippriority "
//     "order by revenue desc limit 10;",
//     0.01f);
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - tpch q4 order priority",
//                  "[.][integration][gpu_execution][csv][tpch]")
// {
//   compare_gpu_vs_cpu(
//     "select o_orderpriority, count(*) as order_count "
//     "from orders "
//     "where o_orderdate >= date '1996-10-01' "
//     "and o_orderdate < date '1997-01-01' "
//     "and exists ( "
//     "  select * from lineitem "
//     "  where l_orderkey = o_orderkey "
//     "  and l_commitdate < l_receiptdate "
//     ") "
//     "group by o_orderpriority "
//     "order by o_orderpriority;");
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - tpch q6 revenue forecast",
//                  "[.][integration][gpu_execution][csv][tpch]")
// {
//   // Tests date + float filters together (the original "Unknown cudf type: 12" trigger)
//   compare_gpu_vs_cpu(
//     "select sum(l_extendedprice * l_discount) as revenue "
//     "from lineitem "
//     "where l_shipdate >= date '1997-01-01' "
//     "and l_shipdate < date '1998-01-01' "
//     "and l_discount between 0.07 - 0.01 and 0.07 + 0.01 "
//     "and l_quantity < 25;",
//     0.01f);
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - tpch q10 returned item reporting",
//                  "[.][integration][gpu_execution][csv][tpch]")
// {
//   compare_gpu_vs_cpu(
//     "select c_custkey, c_name, "
//     "sum(l_extendedprice * (1 - l_discount)) as revenue, "
//     "c_acctbal, n_name, c_address, c_phone, c_comment "
//     "from customer inner join orders on c_custkey = o_custkey "
//     "inner join lineitem on l_orderkey = o_orderkey "
//     "inner join nation on c_nationkey = n_nationkey "
//     "where o_orderdate >= date '1993-07-01' "
//     "and o_orderdate < date '1993-10-01' "
//     "and l_returnflag = 'R' "
//     "group by c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment "
//     "order by revenue desc limit 20;",
//     0.01f);
// }

// //===----------------------------------------------------------------------===//
// // CSV Order By / Limit tests
// //===----------------------------------------------------------------------===//

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - order by with limit",
//                  "[.][integration][gpu_execution][csv][order]")
// {
//   compare_gpu_vs_cpu(
//     "select o_orderkey, o_totalprice, o_orderdate "
//     "from orders order by o_totalprice desc limit 10;",
//     0.01f);
// }

// TEST_CASE_METHOD(GPUExecutionCSVFixture,
//                  "gpu_execution csv - order by date column",
//                  "[.][integration][gpu_execution][csv][order]")
// {
//   compare_gpu_vs_cpu(
//     "select o_orderkey, o_orderdate from orders "
//     "where o_orderstatus = 'F' order by o_orderdate limit 10;");
// }

//===----------------------------------------------------------------------===//
// Iceberg scan tests
//
// These cases were hidden ([.] tag) and hard-skipped (iceberg_available = false) while iceberg
// was out of the build, so they passed for a month without running any SQL — which is how the
// rot went unnoticed. They are now unhidden, unskipped, and a missing iceberg extension is a
// hard failure rather than a WARN-and-return.
//
// Every case asserts three things: the rows are right, DuckDB's own reader agrees, and the
// query took the route it is supposed to take. The literal row expectations matter as much as
// the GPU-vs-CPU comparison — an engine that drops deletes and a reader that drops deletes
// agree with each other perfectly.
//===----------------------------------------------------------------------===//

/**
 * @brief Iceberg test fixture.
 *
 * Loads the community iceberg extension and resolves the fixture tables under
 * test/cpp/integration/data/. Tests compare gpu_execution against DuckDB's native iceberg
 * reader and against literal expected rows.
 */
class GPUExecutionIcebergFixture : public MultiFormatFixtureBase {
 public:
  // Iceberg-extension build these expectations were verified against. A different build is not
  // automatically wrong, so a mismatch warns rather than fails — but it is recorded, so a
  // behaviour change arriving with an extension upgrade is attributable instead of mysterious.
  //
  // What the pin is really protecting is the CPU oracle for EQUALITY deletes: the 1.4.4-era
  // build ignored them silently, so an oracle on that build would agree with a GPU path that
  // dropped them too. f979b5b28a (the build INSTALL resolves for DuckDB v2.0.1) was checked
  // against test/cpp/integration/data/iceberg_v2_equality_delete and returns the 3 surviving
  // rows, not all 5. Re-run that check when bumping this.
  static constexpr const char* kVerifiedIcebergVersion = "f979b5b28a";

  // Which delete kinds the GPU scan path applies itself. Positional deletes and V3 deletion
  // vectors are applied by iceberg_gpu_ingestible (they share one per-file position map), so
  // those tables must execute as GPU_SCAN — asserting the route is what distinguishes "the GPU
  // applied the deletes" from "the GPU quietly handed the table back to DuckDB", since both
  // return the same rows. Equality deletes are applied on the GPU as well; expect_equality_rows
  // asserts that route. The shapes the gate still declines (an unsupported key, several GPUs, a
  // remote delete file, the ceilings) each have a case that asserts the decline and its reason.
  static constexpr gpu_route kPositionalDeleteRoute = gpu_route::gpu;
  static constexpr gpu_route kDeletionVectorRoute   = gpu_route::gpu;

  GPUExecutionIcebergFixture()
  {
    require_repo_root_cwd();
    load_iceberg_extension();

    auto root = get_project_root();
    v1_path   = (root / "test/cpp/integration/data/iceberg_v1").string();
    v2_path   = (root / "test/cpp/integration/data/iceberg_v2_delete").string();
    evolved_fields_path =
      (root / "test/cpp/integration/data/iceberg_evolved_fields_with_deletes").string();

    auto const conf       = root / "test/cpp/integration/data/iceberg_conformance";
    conf_append_only_path = (conf / "append_only/conf/append_only").string();
    conf_drop_readd_path  = (conf / "drop_readd/conf/drop_readd").string();
    conf_rename_col_path  = (conf / "rename_col/conf/rename_col").string();
    conf_add_column_path  = (conf / "add_column/conf/add_column").string();
  }

  /**
   * @brief Fail early, and legibly, when the process cwd is not the repo root.
   *
   * Fixture metadata (manifest lists, manifests, data files) stores repo-relative paths, so
   * iceberg_scan resolves them against the process cwd — passing an absolute table path does
   * not help. Without this check every iceberg case fails with an opaque
   * `IO Error: Cannot open file "test/cpp/..."` that reads like a missing fixture.
   */
  static void require_repo_root_cwd()
  {
    if (!fs::exists("test/cpp/integration/data/iceberg_v1/metadata")) {
      FAIL(
        "iceberg fixture metadata stores repo-relative paths, so these tests must run with "
        "the repo root as cwd; cwd is "
        << fs::current_path().string());
    }
  }

  /**
   * @brief Load the iceberg extension, failing hard if it is unavailable.
   *
   * Deliberately LOAD without INSTALL: a test must not reach the network, and an INSTALL here
   * would silently paper over an unprovisioned environment. The extension is a build/CI
   * dependency and is installed once, out of band.
   */
  void load_iceberg_extension()
  {
    // SIRIUS_TEST_ICEBERG_EXTENSION names an Iceberg build to load instead of the installed one.
    auto const* build = std::getenv("SIRIUS_TEST_ICEBERG_EXTENSION");
    auto load = con->Query(build && *build ? "LOAD " + sirius::test::sql_literal(build) + ";"
                                           : std::string("LOAD iceberg;"));
    REQUIRE(load);
    if (load->HasError()) {
      FAIL("the iceberg extension is required by these tests but could not be loaded: "
           << load->GetError()
           << "\nprovision it once with:  duckdb -unsigned -c \"INSTALL avro; INSTALL iceberg;\"");
    }

    auto version = con->Query(
      "SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'iceberg';");
    REQUIRE(version);
    REQUIRE_FALSE(version->HasError());
    REQUIRE(version->RowCount() == 1);
    auto const installed = version->Collection().GetValue(0, 0).ToString();
    if (installed != kVerifiedIcebergVersion) {
      WARN("iceberg extension version " << installed << " differs from the verified "
                                        << kVerifiedIcebergVersion
                                        << "; reader behaviour differences trace to this");
    }

    // The pyiceberg corpus has no `version-hint.text`, so it is legible only with version
    // guessing on. Set it in THIS session rather than relying on the extension's default: the
    // default is not knowable from the version string (see require_session_can_read), and a
    // suite that depends on an ambient value fails in a way that reads like a Sirius gate bug.
    // Session-scoped on purpose -- Sirius mirrors the session, so this is also what makes the
    // mirror the thing under test rather than a global nobody set.
    auto set_guessing = con->Query("SET unsafe_enable_version_guessing = true;");
    REQUIRE(set_guessing);
    REQUIRE_FALSE(set_guessing->HasError());
  }

  /// Non-data manifest entries (V2 positional, V2 equality, V3 deletion vectors — the last
  /// reported as content='POSITION_DELETES', file_format='PUFFIN') at the snapshot being read.
  ///
  /// ⚠️ The 'EXISTING' here is the `content` column's, where it means "is a DATA file" — NOT the
  /// `status` column's, where it means "carried over from an earlier snapshot". Both columns use
  /// that string for unrelated things.
  ///
  /// Counts entries regardless of status, so this is a count of what the manifest LISTS, not of
  /// what still applies. That is deliberate: it keeps the canary honest about a table whose only
  /// delete entry has been retired, which still lists one and applies none.
  int64_t delete_file_count(const std::string& table_path, const std::string& extra_args = "")
  {
    auto result = con->Query("SELECT count(*) FROM iceberg_metadata('" + table_path + "'" +
                             extra_args + ") WHERE content <> 'DATA';");
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("iceberg_metadata error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == 1);
    return result->Collection().GetValue(0, 0).GetValue<int64_t>();
  }

  /**
   * @brief Select the current snapshot explicitly for tests of the snapshot argument.
   *
   * The id comes from the metadata's own `current-snapshot-id`, NOT from the highest sequence
   * number: rollback, branches and staged WAP commits all break that derivation, which is the
   * defect this gate exists to close.
   */
  std::string pinned_scan(const std::string& table_path)
  {
    return "iceberg_scan('" + table_path +
           "', snapshot_from_id = " + std::to_string(current_snapshot_id(table_path)) + ")";
  }

  /// Read from the metadata JSON `version-hint.text` points at. yyjson rather than the json
  /// extension, which the test environment does not install.
  sirius::op::scan::iceberg_snapshot_binding fixture_snapshot(
    std::string const& table_path, std::optional<int64_t> selected = std::nullopt)
  {
    fs::path const meta_dir = fs::path(table_path) / "metadata";
    fs::path metadata_json;

    std::ifstream hint(meta_dir / "version-hint.text");
    std::string version;
    if (hint && std::getline(hint, version) && !version.empty()) {
      metadata_json = meta_dir / ("v" + version + ".metadata.json");
    }
    // The pyiceberg corpus has no version hint; its `00001-<uuid>` names are zero-padded, so
    // lexicographic order is version order. An unpadded v1..v10 series would need the hint.
    if (metadata_json.empty() || !fs::exists(metadata_json)) {
      for (auto const& entry : fs::directory_iterator(meta_dir)) {
        auto const name = entry.path().filename().string();
        if (name.size() > 14 && name.compare(name.size() - 14, 14, ".metadata.json") == 0 &&
            entry.path().string() > metadata_json.string()) {
          metadata_json = entry.path();
        }
      }
    }
    INFO("iceberg table metadata: " << metadata_json.string());
    REQUIRE(fs::exists(metadata_json));

    using namespace duckdb_yyjson;
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
      yyjson_read_file(metadata_json.c_str(), 0, nullptr, nullptr), yyjson_doc_free);
    REQUIRE(doc);
    auto* root       = yyjson_doc_get_root(doc.get());
    auto const* uuid = yyjson_get_str(yyjson_obj_get(root, "table-uuid"));
    REQUIRE(uuid);
    auto const id = selected.value_or(yyjson_get_sint(yyjson_obj_get(root, "current-snapshot-id")));
    REQUIRE(id > 0);
    // The historical snapshots used by the key-range tests share the current schema.
    auto const schema = yyjson_get_sint(yyjson_obj_get(root, "current-schema-id"));
    return {uuid, id, static_cast<int32_t>(schema)};
  }

  int64_t current_snapshot_id(std::string const& table_path)
  {
    return fixture_snapshot(table_path).snapshot_id;
  }

  /**
   * @brief Canary: prove the table really carries delete files before asserting deletes work.
   *
   * The engine once fabricated empty delete data, and the delete tests still looked correct —
   * with nothing to delete, a right-looking row set proves nothing. Asserting the delete-file
   * count up front means a delete test can no longer pass by having no deletes to apply.
   */
  void require_delete_files(const std::string& table_path, int64_t expected)
  {
    INFO("delete-file canary for " << table_path);
    REQUIRE(delete_file_count(table_path) == expected);
  }

  static void check_missing_evidence(auto const& before, auto const& after)
  {
    constexpr auto index =
      static_cast<std::size_t>(sirius::op::scan::verdict_reason::evidence_missing);
    CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
  }

  /**
   * @brief Run a query on the GPU and assert route, oracle agreement, and literal rows.
   *
   * `expected` is compared as stringified rows in sorted order, so it works for any result
   * shape. It is not redundant with the GPU-vs-CPU check: if DuckDB's reader ever stops
   * applying deletes, a GPU that also ignores them would still match it.
   */
  void expect_iceberg_rows(const std::string& query,
                           gpu_route route,
                           std::vector<std::vector<std::string>> expected)
  {
    INFO("query: " << query);

    con->Query("SET gpu_execution = true;");
    auto before     = sirius::test::get_transparent_execution_stats(*con);
    auto gpu_result = con->Query(query);
    REQUIRE(gpu_result);
    if (gpu_result->HasError()) {
      UNSCOPED_INFO("transparent GPU execution error: " << gpu_result->GetError());
    }
    REQUIRE_FALSE(gpu_result->HasError());
    require_route(before, sirius::test::get_transparent_execution_stats(*con), route);

    auto gpu_rows = collect_rows(*gpu_result);
    auto cpu_rows = collect_rows(*sirius::test::run_cpu_query(*con, query));
    std::sort(expected.begin(), expected.end());

    REQUIRE(gpu_rows == cpu_rows);
    REQUIRE(gpu_rows == expected);
  }

  /// A table with live equality deletes runs on the GPU: rows match the literal expectation and
  /// DuckDB, the scan is not declined, and @p payload_loads delete files are read -- so a test
  /// cannot pass by quietly loading nothing.
  void expect_equality_rows(std::string const& query,
                            std::vector<std::vector<std::string>> expected,
                            uint64_t payload_loads = 1)
  {
    auto before = sirius::test::get_transparent_execution_stats(*con);
    expect_iceberg_rows(query, gpu_route::gpu, std::move(expected));
    auto after = sirius::test::get_transparent_execution_stats(*con);
    for (auto reason : {sirius::op::scan::verdict_reason::iceberg_equality_deletes,
                        sirius::op::scan::verdict_reason::iceberg_equality_plan_unproven,
                        sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported,
                        sirius::op::scan::verdict_reason::iceberg_equality_budget,
                        sirius::op::scan::verdict_reason::iceberg_equality_remote,
                        sirius::op::scan::verdict_reason::iceberg_equality_file_format}) {
      auto index = static_cast<std::size_t>(reason);
      CHECK(after.semantic_declines[index] == before.semantic_declines[index]);
    }
    CHECK(after.iceberg_delete_payload_loads ==
          before.iceberg_delete_payload_loads + payload_loads);
    CHECK(after.iceberg_inventory_bytes_peak > 0);
  }

  void expect_iceberg_schema_refusal(std::string const& query,
                                     sirius::op::scan::verdict_reason reason,
                                     std::string const& text,
                                     std::vector<std::vector<std::string>> expected)
  {
    auto before = sirius::test::get_transparent_execution_stats(*con);
    sirius::test::scoped_recording_log_sink logs;
    expect_iceberg_rows(query, gpu_route::runtime_fallback, std::move(expected));
    auto after = sirius::test::get_transparent_execution_stats(*con);
    auto index = static_cast<std::size_t>(reason);
    CHECK(after.split_physical_rejections[index] == before.split_physical_rejections[index] + 1);
    CHECK(after.semantic_declines[index] == before.semantic_declines[index]);
    bool seen = false;
    for (auto const& record : logs.records())
      if (record.message.find(text) != std::string::npos) seen = true;
    if (!seen)
      for (auto const& record : logs.records())
        UNSCOPED_INFO(record.message);
    CHECK(seen);
    // G-L protects the metadata terminal error path; a subsequent GPU query must finish.
    auto before_next = sirius::test::get_transparent_execution_stats(*con);
    auto next        = con->Query("SELECT count FROM " + pinned_scan(v1_path) + " ORDER BY count");
    REQUIRE(next);
    REQUIRE_FALSE(next->HasError());
    require_route(before_next, sirius::test::get_transparent_execution_stats(*con), gpu_route::gpu);
  }

  /**
   * @brief Assert the user's own session can read this table, which is what Sirius relies on.
   *
   * pyiceberg's SqlCatalog writes no `version-hint.text`, so reading these tables needs
   * `unsafe_enable_version_guessing`. The fixture now SETs it in this session, so the corpus
   * precondition is explicit rather than inherited.
   *
   * ⚠️ Do NOT restore a claim about what the flag defaults to. Measured 2026-08-27 in fresh
   * processes, the runtime default differs per build:
   *
   *     iceberg 75726455 (DuckDB v1.5.4) -> false
   *     iceberg 45163a28 (DuckDB v1.5.5) -> true
   *
   * while duckdb-iceberg's source registers `Value::BOOLEAN(false)` at BOTH `45163a28` and on
   * `main`. The shipped binary therefore does not match the commit whose version it reports, so
   * the version string is not evidence of the behaviour and neither is the source. This asserts
   * the only thing that is checkable in-process: the OUTER connection can read the table, with
   * the extension version and the effective flag both reported when it cannot.
   *
   * Sirius must not be the thing that makes these tables legible -- it mirrors the session's
   * value rather than forcing one, which is why this checks the session and not Sirius.
   */
  void require_session_can_read(const std::string& table_path)
  {
    auto r = con->Query("SELECT count(*) FROM iceberg_scan('" + table_path + "');");
    REQUIRE(r);
    if (r->HasError()) {
      auto flag = con->Query("SELECT current_setting('unsafe_enable_version_guessing');");
      auto ver  = con->Query(
        "SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'iceberg';");
      FAIL(
        "this session cannot read conformance table '"
        << table_path << "': " << r->GetError() << "\nunsafe_enable_version_guessing is "
        << (flag && !flag->HasError() ? flag->Collection().GetValue(0, 0).ToString() : "unreadable")
        << ", iceberg extension_version is "
        << (ver && !ver->HasError() && ver->RowCount() == 1
              ? ver->Collection().GetValue(0, 0).ToString()
              : "unreadable")
        << " (verified: " << kVerifiedIcebergVersion
        << "). Both are reported together because neither predicts the other: the shipped "
           "binary's version string does not identify the tree it was built from.");
    }
  }

  std::string v1_path;
  std::string v2_path;
  std::string evolved_fields_path;
  std::string conf_append_only_path;
  std::string conf_drop_readd_path;
  std::string conf_rename_col_path;
  std::string conf_add_column_path;
};

//===----------------------------------------------------------------------===//
// Conformance — tables written by pyiceberg, expectations recorded from pyiceberg's own
// scan (see test/cpp/integration/data/iceberg_conformance/README.md).
//
// Why these exist: every fixture above was hand-built, and the whole set was green at
// 27 cases / 580 assertions while the GPU scan path returned silently WRONG rows for a
// dropped-and-re-added column. A hand-built fixture cannot catch that, because it encodes
// the same assumption the implementation makes — that Iceberg columns resolve by NAME.
// They resolve by field ID.
//
// `rename_col` and `add_column` were previously NOT wired up here: name resolution failed at
// runtime, the query took the runtime fallback, and the next GPU query on that connection hung
// forever. The metadata terminal-error fix now makes runtime fallback safe. Catch2 has no per-case
// timeout, so a hang stalls the whole suite rather than failing it. These cases now assert
// metadata-time refusal and a subsequent GPU query.
//
// The migrated schema cases below also issue a second GPU query on the same connection.
//===----------------------------------------------------------------------===//

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - each legacy plan owns its delete payload",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(v2_path, 1);
  auto before_stats = sirius::test::get_transparent_execution_stats(*con);
  auto const before = sirius::op::scan::iceberg_delete_data_uncached_read_count();
  auto result       = con->Query("SELECT count(*) FROM " + pinned_scan(v2_path) + ";");
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  auto const after = sirius::op::scan::iceberg_delete_data_uncached_read_count();
  auto after_stats = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after - before == 1 + after_stats.execution_rebuilds - before_stats.execution_rebuilds);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - an explicitly pinned scan reaches the GPU",
                 "[integration][gpu_execution][iceberg]")
{
  // The narrowest statement of what works: a V2 table with a live positional delete, named by
  // snapshot, applying its deletes on the GPU.
  require_delete_files(v2_path, 1);
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(v2_path) + " ORDER BY count;",
                      kPositionalDeleteRoute,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - conformance append-only matches pyiceberg",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  // The baseline. No evolution, no deletes — so if this ever declines, the gate has begun
  // over-refusing. It is also the case that proves the delete-gate probe can read a table
  // with no version hint: pyiceberg's SqlCatalog writes none. Sirius does not force
  // unsafe_enable_version_guessing on its metadata connection, so the session must already be
  // able to read this table -- asserted rather than assumed.
  require_session_can_read(conf_append_only_path);
  REQUIRE(delete_file_count(conf_append_only_path) == 0);
  expect_iceberg_rows(
    "SELECT id, name FROM " + pinned_scan(conf_append_only_path) + " ORDER BY id;",
    gpu_route::gpu,
    {{"1", "a"}, {"2", "b"}, {"3", "c"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - append-only virtual columns preserve source positions",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  require_session_can_read(conf_append_only_path);
  REQUIRE(delete_file_count(conf_append_only_path) == 0);
  auto const filename =
    "test/cpp/integration/data/iceberg_conformance/append_only/conf/append_only/data/"
    "00000-0-b4630554-9751-49f1-b362-c0c9ea9535b3.parquet";
  expect_iceberg_rows(
    "SELECT id, name, filename, file_row_number FROM " + pinned_scan(conf_append_only_path) +
      " ORDER BY id;",
    gpu_route::gpu,
    {{"1", "a", filename, "0"}, {"2", "b", filename, "1"}, {"3", "c", filename, "2"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - file_index follows the binder support boundary",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  auto const query = "SELECT file_index FROM " + pinned_scan(v1_path) + ";";
  std::string gpu_error;
  std::string cpu_error;
  for (auto const gpu_enabled : {true, false}) {
    con->Query(std::string{"SET gpu_execution = "} + (gpu_enabled ? "true;" : "false;"));
    auto result = con->Query(query);
    REQUIRE(result);
    REQUIRE(result->HasError());
    auto const error = result->GetError();
    CHECK(error.find("Referenced column \"file_index\" not found") != std::string::npos);
    (gpu_enabled ? gpu_error : cpu_error) = error;
  }
  CHECK(gpu_error == cpu_error);
}

// `y` was dropped and re-added under the same name, so it is a NEW field id (4). The one
// data file holds the ORIGINAL `y` at field id 3. Per the Iceberg spec the re-added column
// is absent from that file and must read NULL; pyiceberg and DuckDB both return NULL.
// Resolving by name finds the old column and returns 111/222 — with no error and no
// fallback, which is the worst failure mode available.
//
// The default bind uses the current schema. Supplying the same snapshot ID explicitly
// would select its historical schema, in which y still has field id 3.
TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - conformance dropped-and-re-added column reads NULL",
                 "[integration][gpu_execution][iceberg]")
{
  require_session_can_read(conf_drop_readd_path);
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  expect_iceberg_rows(
    "SELECT id, x, y FROM iceberg_scan('" + conf_drop_readd_path + "') ORDER BY id;",
    gpu_route::gpu,
    {{"1", "10", "NULL"}, {"2", "20", "NULL"}});
}

// The aliases trade the names of `id` and `x`, both INTEGER. The scan finds each column's field
// ID by its bound name; by alias it would find the other column's and return 10 and 20.
TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - columns keep their values under column aliases",
                 "[integration][gpu_execution][iceberg]")
{
  require_session_can_read(conf_drop_readd_path);
  expect_iceberg_rows(
    "SELECT x FROM iceberg_scan('" + conf_drop_readd_path + "') AS t(x, id, y) ORDER BY x;",
    gpu_route::gpu,
    {{"1"}, {"2"}});
}

// Pinned, unlike the case above: these schema changes arrived WITH new snapshots, so both forms
// return the same rows and pinning keeps the field-ID mapper on the GPU path.
TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - conformance renamed column maps by field id",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  require_session_can_read(conf_rename_col_path);
  expect_iceberg_rows(
    "SELECT id, value FROM " + pinned_scan(conf_rename_col_path) + " ORDER BY id;",
    gpu_route::gpu,
    {{"1", "old_a"}, {"2", "old_b"}, {"3", "new_c"}, {"4", "new_d"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - mapped scan bypasses raw parquet warm pin",
                 "[integration][gpu_execution][iceberg][cache][schema_evolution]")
{
  require_session_can_read(conf_rename_col_path);
  auto const raw_glob = conf_rename_col_path + "/data/*.parquet";
  auto pin            = con->Query("CALL pin_table(" + sirius::test::sql_literal(raw_glob) +
                        ", name='iceberg_mapping_raw_pin', tier='gpu');");
  REQUIRE(pin);
  REQUIRE_FALSE(pin->HasError());

  expect_iceberg_rows(
    "SELECT id, value FROM " + pinned_scan(conf_rename_col_path) + " ORDER BY id;",
    gpu_route::gpu,
    {{"1", "old_a"}, {"2", "old_b"}, {"3", "new_c"}, {"4", "new_d"}});
  auto unpin = con->Query("CALL unpin_table('iceberg_mapping_raw_pin');");
  REQUIRE(unpin);
  REQUIRE_FALSE(unpin->HasError());
}

// An ADD keeps ids contiguous too (1,2,3 over three columns). `b` is absent from the first data
// file and the field-ID mapper supplies its typed NULL default before the projection.
TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - conformance added column materializes NULL",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  require_session_can_read(conf_add_column_path);
  expect_iceberg_rows(
    "SELECT id, a, b FROM " + pinned_scan(conf_add_column_path) + " ORDER BY id;",
    gpu_route::gpu,
    {{"1", "10", "NULL"}, {"2", "20", "NULL"}, {"3", "30", "300"}, {"4", "40", "400"}});
}

//===----------------------------------------------------------------------===//
// V1 — append-only. Runs on the GPU: iceberg data files are parquet, and iceberg_scan binds
// them into the same MultiFileBindData read_parquet produces.
//===----------------------------------------------------------------------===//

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V1 basic scan",
                 "[integration][gpu_execution][iceberg]")
{
  REQUIRE(delete_file_count(v1_path) == 0);  // append-only: nothing for the gate to catch
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(v1_path) + " ORDER BY count;",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - data file with no field ids declines",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  // A data file with NO parquet field ids plus the `schema.name-mapping.default` that makes it
  // legible: an `add_files` migration. A probe hole rather than a schema change -- the columns
  // still match, so a probe comparing only the pairs it could read reports it as fine. DuckDB and
  // a name-resolving GPU scan return the SAME rows here, so only the route catches it.
  auto const path =
    (get_project_root() / "test/cpp/integration/data/iceberg_v1_no_field_ids").string();
  expect_iceberg_schema_refusal(
    "SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
    sirius::op::scan::verdict_reason::iceberg_schema_no_field_ids,
    "carries no Parquet field ids",
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - promoted column type maps",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  // `count` stored as INT32 while the table declares it `long`; the mapper widens the physical
  // field by its Iceberg field id before the projection.
  auto const path =
    (get_project_root() / "test/cpp/integration/data/iceberg_v1_promoted_type").string();
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - reordered data file maps",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  // The same two fields with the same ids and types are stored in the opposite physical order.
  // Field-ID mapping reads them by identity and restores the bound projection order.
  auto const path =
    (get_project_root() / "test/cpp/integration/data/iceberg_v1_reordered").string();
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - missing identity partition column stays refused",
                 "[integration][gpu_execution][iceberg][schema_evolution]")
{
  auto path =
    (get_project_root() / "test/cpp/integration/data/iceberg_missing_partition_column").string();
  expect_iceberg_schema_refusal("SELECT * FROM " + pinned_scan(path) + ";",
                                sirius::op::scan::verdict_reason::iceberg_schema_missing_field,
                                "does not carry the table's current schema (no match for count#2)",
                                {{"apple", "42"}, {"banana", "42"}, {"cherry", "42"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - explicit and default snapshots apply deletes",
                 "[integration][gpu_execution][iceberg]")
{
  auto const metadata  = sirius::test::sql_literal(v2_path + "/metadata/v1.metadata.json");
  auto const directory = sirius::test::sql_literal(v2_path);
  auto const snapshot  = std::to_string(current_snapshot_id(v2_path));
  require_delete_files(v2_path, 1);
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  for (auto const& scan : {"iceberg_scan(" + metadata + ", snapshot_from_id = " + snapshot + ")",
                           "iceberg_scan(" + metadata + ")",
                           "iceberg_scan(" + directory + ")"}) {
    expect_iceberg_rows("SELECT a.fruit, a.count FROM " + scan + " a JOIN " + scan +
                          " b ON a.count = b.count ORDER BY a.count;",
                        gpu_route::gpu,
                        {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - allow_moved_paths declines",
                 "[integration][gpu_execution][iceberg]")
{
  // On an append-only table the path rewrite is harmless to the rows, so only the route shows it.
  expect_iceberg_rows("SELECT fruit, count FROM iceberg_scan('" + v1_path +
                        "', snapshot_from_id = " + std::to_string(current_snapshot_id(v1_path)) +
                        ", allow_moved_paths = true) ORDER BY count;",
                      gpu_route::plan_fallback,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V1 count(*)",
                 "[integration][gpu_execution][iceberg]")
{
  expect_iceberg_rows(
    "SELECT count(*) FROM " + pinned_scan(v1_path) + ";", gpu_route::gpu, {{"3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V1 filter and order by",
                 "[integration][gpu_execution][iceberg]")
{
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(v1_path) + " WHERE count > 1 ORDER BY count;",
    gpu_route::gpu,
    {{"banana", "2"}, {"cherry", "3"}});
}

//===----------------------------------------------------------------------===//
// V2 positional deletes.
//
// Fixture: 5 rows apple/1..elderberry/5; the delete file removes positions 1 and 3
// (banana/2, date/4). Surviving: apple/1, cherry/3, elderberry/5.
//===----------------------------------------------------------------------===//

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V2 positional deletes basic scan",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  require_delete_files(v2_path, 1);
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(v2_path) + " ORDER BY count;",
                      kPositionalDeleteRoute,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - positional deletes retain original row positions",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  require_delete_files(v2_path, 1);
  auto const filename =
    "test/cpp/integration/data/iceberg_v2_delete/data/"
    "00000-0-b2c3d4e5-0002-0002-0002-000000000001-00001.parquet";
  expect_iceberg_rows("SELECT fruit, count, filename, file_row_number FROM " +
                        pinned_scan(v2_path) + " ORDER BY count;",
                      kPositionalDeleteRoute,
                      {{"apple", "1", filename, "0"},
                       {"cherry", "3", filename, "2"},
                       {"elderberry", "5", filename, "4"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V2 positional deletes count(*)",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(v2_path, 1);
  // 5 data rows minus 2 deleted. A count that reads row counts from parquet footers without
  // applying deletes returns 5 — this is the case that catches it.
  expect_iceberg_rows(
    "SELECT count(*) FROM " + pinned_scan(v2_path) + ";", kPositionalDeleteRoute, {{"3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - V2 positional deletes order by desc",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(v2_path, 1);
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(v2_path) + " ORDER BY count DESC;",
                      kPositionalDeleteRoute,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

//===----------------------------------------------------------------------===//
// V2 equality deletes.
//
// Fixture: 5 rows apple/1..elderberry/5; an equality-delete file keyed on (fruit, count)
// removes banana/2 and date/4. Surviving: apple/1, cherry/3, elderberry/5.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergEqualityDeleteFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergEqualityDeleteFixture()
  {
    eq_path =
      (get_project_root() / "test/cpp/integration/data/iceberg_v2_equality_delete").string();
    double_key_path = equality_fixture("iceberg_v2_eq_double_key");
  }

  std::string eq_path;
  /// Keyed on a DOUBLE column: the one equality-delete shape here the GPU path still declines.
  std::string double_key_path;
};

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "gpu_execution iceberg - V2 equality deletes basic scan",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(eq_path, 1);
  expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(eq_path) + " ORDER BY count;",
                       {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "Pre-capture marks Iceberg equality refusal on scan node",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  auto transaction = con->Query("BEGIN TRANSACTION READ ONLY");
  REQUIRE(transaction);
  REQUIRE_FALSE(transaction->HasError());
  auto logical = con->ExtractPlan("SELECT fruit, weight FROM " + pinned_scan(double_key_path));
  REQUIRE(logical);
  auto* current = logical.get();
  while (current->type != duckdb::LogicalOperatorType::LOGICAL_GET) {
    REQUIRE_FALSE(current->children.empty());
    current = current->children.front().get();
  }
  struct probe_generator : sirius::planner::sirius_physical_plan_generator {
    using sirius_physical_plan_generator::create_plan;
    using sirius_physical_plan_generator::sirius_physical_plan_generator;
  } generator(*con->context, sirius::planner::scan_contract_provenance{std::nullopt, 17});
  auto physical = generator.create_plan(current->Cast<duckdb::LogicalGet>());
  REQUIRE(physical);
  auto* node = physical.get();
  while (node->type != sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN) {
    REQUIRE_FALSE(node->children.empty());
    node = node->children.front().get();
  }
  auto const& scan = node->Cast<sirius::op::sirius_physical_table_scan>();
  REQUIRE(scan.pre_declined);
  CHECK(scan.pre_declined->verdict == sirius::op::scan::eligibility_verdict::unsupported);
  CHECK(scan.pre_declined->reason ==
        sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported);
  CHECK(scan.bound_view == nullptr);
  CHECK(scan.contract_id == 0);
  CHECK(generator.read_views->entries().empty());
  REQUIRE(generator.contract_provenance.first_pre_decline);
  CHECK(generator.contract_provenance.first_pre_decline->first ==
        sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported);
  auto rollback = con->Query("ROLLBACK");
  REQUIRE(rollback);
  REQUIRE_FALSE(rollback->HasError());
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Pre-capture refusal keeps first planning error",
                 "[integration][gpu_execution][iceberg][verdict]")
{
  auto enabled = con->Query("SET gpu_execution=true");
  REQUIRE(enabled);
  REQUIRE_FALSE(enabled->HasError());
  auto strict = con->Query("SET enable_duckdb_fallback=false");
  REQUIRE(strict);
  REQUIRE_FALSE(strict->HasError());
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto result =
    con->Query("SELECT sin(count) FROM iceberg_scan('" + v1_path + "', allow_moved_paths=true)");
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(result->GetError().find("was given 'allow_moved_paths'") != std::string::npos);
  CHECK(result->GetError().find("Unsupported expression in projection") == std::string::npos);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  auto const reason =
    static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_moved_paths);
  CHECK(after.semantic_declines[reason] == before.semantic_declines[reason] + 1);
  auto projection_only = con->Query("SELECT sin(count) FROM " + pinned_scan(v1_path));
  REQUIRE(projection_only);
  REQUIRE(projection_only->HasError());
  CHECK(projection_only->GetError().find("Unsupported expression in projection") !=
        std::string::npos);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "gpu_execution iceberg - V2 equality deletes count(*)",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(eq_path, 1);
  expect_equality_rows("SELECT count(*) FROM " + pinned_scan(eq_path) + ";", {{"3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "gpu_execution iceberg - V2 equality deletes filter on surviving rows",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  require_delete_files(eq_path, 1);
  expect_equality_rows("SELECT fruit, count, filename, file_row_number FROM " +
                         pinned_scan(eq_path) + " WHERE count > 2 ORDER BY count;",
                       {{"cherry",
                         "3",
                         "test/cpp/integration/data/iceberg_v2_equality_delete/data/"
                         "00000-0-c3d4e5f6-0003-0003-0003-000000000001-00001.parquet",
                         "2"},
                        {"elderberry",
                         "5",
                         "test/cpp/integration/data/iceberg_v2_equality_delete/data/"
                         "00000-0-c3d4e5f6-0003-0003-0003-000000000001-00001.parquet",
                         "4"}});
}

//===----------------------------------------------------------------------===//
// V2 equality delete edge cases: single-column keys, multiple delete files, everything
// deleted, equality combined with positional, and multiple data files.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergEqEdgeCaseFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergEqEdgeCaseFixture()
  {
    auto root       = get_project_root();
    single_col_path = (root / "test/cpp/integration/data/iceberg_v2_eq_single_col").string();
    multi_del_path  = (root / "test/cpp/integration/data/iceberg_v2_eq_multi_delete_file").string();
    all_del_path    = (root / "test/cpp/integration/data/iceberg_v2_eq_all_deleted").string();
    combined_path   = (root / "test/cpp/integration/data/iceberg_v2_eq_pos_combined").string();
    multi_data_path = (root / "test/cpp/integration/data/iceberg_v2_eq_multi_data_file").string();
  }

  std::string single_col_path;
  std::string multi_del_path;
  std::string all_del_path;
  std::string combined_path;
  std::string multi_data_path;
};

TEST_CASE_METHOD(GPUExecutionIcebergEqEdgeCaseFixture,
                 "gpu_execution iceberg - V2 equality delete edge cases",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  // One block per rule, each on its own table.
  {
    INFO("V2 equality deletes single-column key");
    require_delete_files(single_col_path, 1);
    // The key is the fruit column alone (field_id=1); count is not part of it.
    // Delete entries "banana" and "date" must match on fruit regardless of count.
    expect_equality_rows(
      "SELECT fruit, count FROM " + pinned_scan(single_col_path) + " ORDER BY count;",
      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  }
  {
    INFO("V2 equality deletes multiple delete files");
    // Two separate one-row equality-delete files — exercises the concatenate/deduplicate path.
    require_delete_files(multi_del_path, 2);
    expect_equality_rows(
      "SELECT fruit, count FROM " + pinned_scan(multi_del_path) + " ORDER BY count;",
      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}},
      2);
  }
  {
    INFO("V2 equality deletes all rows deleted");
    // The delete file covers every data row — an all-false mask, which is where an
    // A retention-mask implementation that mishandles the empty result shows up.
    require_delete_files(all_del_path, 1);
    expect_equality_rows(
      "SELECT fruit, count, filename, file_row_number FROM " + pinned_scan(all_del_path) + ";", {});
  }
  {
    INFO("V2 equality and positional deletes combined");
    // Both delete kinds against one table. The positional delete removes row 0 (apple/1). The
    // equality delete sits at the same sequence number as the data, so per the Iceberg spec it
    // does NOT apply — deletes only affect data files with strictly lower sequence numbers.
    // banana/2 surviving is the assertion that the sequence-number rule is honoured.
    require_delete_files(combined_path, 2);
    auto const filename =
      "test/cpp/integration/data/iceberg_v2_eq_pos_combined/data/"
      "00000-0-a7b8c9d0-0007-0007-0007-000000000001-00001.parquet";
    expect_equality_rows("SELECT fruit, count, filename, file_row_number FROM " +
                           pinned_scan(combined_path) + " ORDER BY count;",
                         {{"banana", "2", filename, "1"},
                          {"cherry", "3", filename, "2"},
                          {"date", "4", filename, "3"},
                          {"elderberry", "5", filename, "4"}});
  }
  {
    INFO("V2 equality deletes multiple data files");
    // Two data files, one delete file removing a row from each: file 1 loses banana/2, file 2
    // loses elderberry/5. Exercises applying one delete set across per-file boundaries — the
    // same boundary the GPU path's one-file-per-batch coalescing rule exists to protect.
    require_delete_files(multi_data_path, 1);
    expect_equality_rows(
      "SELECT fruit, count FROM " + pinned_scan(multi_data_path) + " ORDER BY count;",
      {{"apple", "1"}, {"cherry", "3"}, {"date", "4"}, {"fig", "6"}});
  }
}

//===----------------------------------------------------------------------===//
// V2 equality deletes: the rules a reader gets silently wrong. Each fixture is built by
// generate_equality_delete_fixtures.py, which documents the wrong answer beside the right one.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergEqRulesFixture : public GPUExecutionIcebergFixture {
 public:
  std::string table(std::string const& name) { return equality_fixture(name); }
};

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - equality delete rules",
                 "[integration][gpu_execution][iceberg]")
{
  // One block per rule, each on its own table.
  {
    INFO("equality keys come from equality_ids");
    // The delete file stores whole rows whose counts no longer match the data. Matching on every
    // stored column would delete nothing; only `fruit` is a key.
    auto path = table("iceberg_v2_eq_wide_delete_file");
    require_delete_files(path, 1);
    expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  }
  {
    INFO("equality keys the query does not output");
    auto path = table("iceberg_v2_eq_wide_delete_file");
    auto scan = pinned_scan(path);
    // The key is not selected: it must be read anyway and must not come back as a column.
    expect_equality_rows("SELECT count FROM " + scan + " ORDER BY count;", {{"1"}, {"3"}, {"5"}});
    // No column is selected at all.
    expect_equality_rows("SELECT count(*) FROM " + scan + ";", {{"3"}});
    // The key is read for the filter as well as for the delete.
    expect_equality_rows("SELECT count FROM " + scan + " WHERE fruit <> 'apple' ORDER BY count;",
                         {{"3"}, {"5"}});
    // The filter is on another column and would by itself keep the deleted rows.
    expect_equality_rows("SELECT fruit FROM " + scan + " WHERE count >= 2 ORDER BY fruit;",
                         {{"cherry"}, {"elderberry"}});
    // Output order differs from schema order, with the key last.
    expect_equality_rows("SELECT count, fruit FROM " + scan + " ORDER BY count;",
                         {{"1", "apple"}, {"3", "cherry"}, {"5", "elderberry"}});
    // Row provenance survives the delete.
    expect_equality_rows("SELECT count, file_row_number FROM " + scan + " ORDER BY count;",
                         {{"1", "0"}, {"3", "2"}, {"5", "4"}});
  }
  {
    INFO("a position delete and an equality delete on one data file");
    // The position delete names row 3 (date); the equality delete removes banana, above it.
    // Positions name rows by where they sit in the file, so they run first: the other order
    // deletes elderberry instead of date.
    auto path = table("iceberg_v2_eq_with_positional");
    require_delete_files(path, 2);
    expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}},
                         2);
  }
  {
    INFO("equality deletes use the inherited sequence number");
    // After a manifest rewrite both data files sit in a manifest at sequence 3, above the delete
    // at 2. The older file keeps data sequence number 1 and must still lose banana/2; the newer
    // file's banana/4 must survive.
    auto path = table("iceberg_v2_eq_manifest_rewrite");
    require_delete_files(path, 1);
    expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}, {"banana", "4"}, {"date", "5"}});
    expect_equality_rows("SELECT count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"1"}, {"3"}, {"4"}, {"5"}});
  }
  {
    INFO("equality deletes match NULL keys");
    // Deletes (NULL, 2) and (cherry, NULL). (NULL, 4) and (cherry, 3) share one key member with a
    // delete row and must survive.
    auto path = table("iceberg_v2_eq_null_key");
    require_delete_files(path, 1);
    expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}, {"NULL", "4"}});
  }
  {
    INFO("equality deletes respect partitions");
    // id=1 is deleted in partition A only; id=2 is deleted under an unpartitioned spec, so
    // everywhere. Both partitions hold ids 1..3, and the two data files are small enough to be
    // coalesced into one batch unless their different delete sets keep them apart.
    auto path = table("iceberg_v2_eq_partitioned");
    require_delete_files(path, 2);
    auto scan = pinned_scan(path);
    expect_equality_rows("SELECT id, region, v FROM " + scan + " ORDER BY v;",
                         {{"1", "B", "30"}, {"3", "A", "50"}, {"3", "B", "60"}},
                         2);
    expect_equality_rows("SELECT v FROM " + scan + " ORDER BY v;", {{"30"}, {"50"}, {"60"}}, 2);
    expect_equality_rows("SELECT count(*) FROM " + scan + ";", {{"3"}}, 2);
    // Column aliases trade the names of `id` and `v`, which have one type. Resolving the key or
    // the columns by the aliased names reads `v` where `id` is meant.
    expect_equality_rows("SELECT * FROM " + scan + " AS t(v, region, id) ORDER BY id;",
                         {{"1", "B", "30"}, {"3", "A", "50"}, {"3", "B", "60"}},
                         2);
  }
  {
    INFO("equality deletes stay inside their partition spec and tuple");
    // Five data files hold ids 1..5 with v = 10 * file + id. Deletes of id 1, 2 and 3 are stored
    // under an older spec, under a two-field spec with an int value, and under that spec with a
    // NULL value: each reaches one file. Deletes of id 4 and 5 are stored under a spec whose
    // only field is void and under an unpartitioned spec: both reach every file.
    auto path = table("iceberg_v2_eq_partition_shapes");
    require_delete_files(path, 5);
    expect_equality_rows("SELECT v FROM " + pinned_scan(path) + " ORDER BY v;",
                         {{"12"},
                          {"13"},
                          {"21"},
                          {"22"},
                          {"23"},
                          {"31"},
                          {"33"},
                          {"41"},
                          {"42"},
                          {"43"},
                          {"51"},
                          {"52"}},
                         5);
  }
  {
    INFO("a data manifest written by format version 1");
    // The table of "respect partitions" as an upgraded table carries it: the data manifest has
    // no `content` field and no sequence numbers. A reader that needs `content` cannot plan the
    // partition-scoped delete and declines. The manifest has no bounds fields either, while the
    // delete in partition A records bounds.
    auto path = table("iceberg_v2_eq_v1_data_manifest");
    require_delete_files(path, 2);
    expect_equality_rows("SELECT id, region, v FROM " + pinned_scan(path) + " ORDER BY v;",
                         {{"1", "B", "30"}, {"3", "A", "50"}, {"3", "B", "60"}},
                         2);
  }
  {
    INFO("upsert within one commit");
    // The second commit writes key 2 twice. Its equality delete removes the first commit's (2, b)
    // and must NOT touch its own commit's rows; its position delete removes the superseded (2, x).
    // Exactly one row with id 2 survives, and it is the last one written.
    auto path = table("iceberg_v2_eq_upsert_same_commit");
    require_delete_files(path, 2);
    expect_equality_rows("SELECT id, v FROM " + pinned_scan(path) + " ORDER BY id;",
                         {{"1", "a"}, {"2", "y"}, {"3", "c"}, {"4", "d"}},
                         2);
    expect_equality_rows(
      "SELECT v FROM " + pinned_scan(path) + " ORDER BY v;", {{"a"}, {"c"}, {"d"}, {"y"}}, 2);
  }
  {
    INFO("a V3 table without row lineage");
    // Deletes do not depend on first-row-id or next-row-id, which older V3 writers left out.
    auto path = table("iceberg_v3_eq_no_row_lineage");
    require_delete_files(path, 1);
    expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}});
  }
  {
    INFO("equality keys are matched by field id");
    // The key was renamed fruit -> produce after the data file was written. The delete file uses
    // the new name; the data file still uses the old one.
    auto path = table("iceberg_v2_eq_renamed_key");
    require_delete_files(path, 1);
    expect_equality_rows("SELECT produce, count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"apple", "1"}, {"cherry", "3"}});
    expect_equality_rows("SELECT count FROM " + pinned_scan(path) + " ORDER BY count;",
                         {{"1"}, {"3"}});
  }
  {
    INFO("equality keys across an int to long promotion");
    // The first data file and the first delete file store the key as INT32; later files store
    // INT64. The old delete (id=2) applies to the old data file only, so the re-inserted (2, b2)
    // survives; the new delete (id in 4, 5) applies to both data files.
    auto path = table("iceberg_v2_eq_promoted_key");
    require_delete_files(path, 2);
    expect_equality_rows("SELECT id, v FROM " + pinned_scan(path) + " ORDER BY v;",
                         {{"1", "a"}, {"2", "b2"}, {"3", "c"}, {"6", "f"}},
                         2);
    expect_equality_rows(
      "SELECT v FROM " + pinned_scan(path) + " ORDER BY v;", {{"a"}, {"b2"}, {"c"}, {"f"}}, 2);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - an unsupported equality key declines to DuckDB",
                 "[integration][gpu_execution][iceberg]")
{
  auto path   = table("iceberg_v2_eq_double_key");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows("SELECT fruit, weight FROM " + pinned_scan(path) + " ORDER BY weight;",
                      gpu_route::plan_fallback,
                      {{"apple", "1.5"}, {"cherry", "3.5"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto index =
    static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported);
  CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
}

TEST_CASE_METHOD(
  GPUExecutionIcebergEqRulesFixture,
  "gpu_execution iceberg - an equality delete in a zero floating-point partition declines",
  "[integration][gpu_execution][iceberg]")
{
  // Three data files hold ids 1..3 with v = 10 * file + id, in partitions f=-0.0, f=+0.0 and
  // f=1.5. Two sibling snapshots each delete id 1: one in f=1.5, one in f=+0.0.
  auto path       = table("iceberg_v2_eq_float_partition");
  auto const scan = [&](int64_t sequence) {
    return "SELECT id, v FROM iceberg_scan('" + path +
           "', snapshot_from_id = " + std::to_string(8800000000000000 + sequence) + ") ORDER BY v;";
  };
  // A floating-point partition value is by itself no reason to decline.
  expect_equality_rows(scan(2),
                       {{"1", "11"},
                        {"2", "12"},
                        {"3", "13"},
                        {"1", "21"},
                        {"2", "22"},
                        {"3", "23"},
                        {"2", "32"},
                        {"3", "33"}});
  // DuckDB's reader at the verified extension build takes the two zeros for one partition and
  // deletes v=11 as well, where the spec's bit patterns keep it. The rows are its answer; this
  // path only has to hand the scan over.
  auto before = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::scoped_recording_log_sink logs;
  expect_iceberg_rows(
    scan(3),
    gpu_route::plan_fallback,
    {{"2", "12"}, {"3", "13"}, {"2", "22"}, {"3", "23"}, {"1", "31"}, {"2", "32"}, {"3", "33"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto index =
    static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_plan_unproven);
  CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  bool named = false;
  for (auto const& record : logs.records())
    if (record.message.find("floating-point partition value of zero") != std::string::npos)
      named = true;
  CHECK(named);
}

TEST_CASE_METHOD(
  GPUExecutionIcebergEqRulesFixture,
  "gpu_execution iceberg - equality keys of date, timestamp, boolean and timestamp_ns type",
  "[integration][gpu_execution][iceberg]")
{
  // One sibling snapshot per key type, each deleting id 2 by that key alone.
  auto path = table("iceberg_v2_eq_typed_keys");
  struct key_case {
    char const* key;
    int64_t sequence;
  };
  for (auto const& c : {key_case{"date", 2}, key_case{"timestamp", 3}, key_case{"boolean", 4}}) {
    INFO("key: " << c.key);
    auto scan = "iceberg_scan('" + path +
                "', snapshot_from_id = " + std::to_string(8800000000000000 + c.sequence) + ")";
    expect_equality_rows("SELECT id FROM " + scan + " ORDER BY id;", {{"1"}, {"3"}});
  }
  // timestamp_ns exists from format version 3 on, so it has a table of its own.
  auto v3 = table("iceberg_v3_eq_timestamp_ns_key");
  require_delete_files(v3, 1);
  expect_equality_rows("SELECT id FROM " + pinned_scan(v3) + " ORDER BY id;", {{"1"}, {"3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - key bounds take equality deletes off a data file",
                 "[integration][gpu_execution][iceberg]")
{
  // The manifest records key k of the two data files as [10, 30] without NULLs and [40, 50]
  // with one. Each sibling snapshot adds deletes; `loads` is how many delete files are opened.
  auto path = table("iceberg_v2_eq_key_ranges");
  auto scan = [&](int64_t sequence) {
    return "SELECT id FROM iceberg_scan('" + path +
           "', snapshot_from_id = " + std::to_string(8800000000000000 + sequence) +
           ") ORDER BY id;";
  };
  using rows = std::vector<std::vector<std::string>>;
  struct range_case {
    char const* what;
    int64_t sequence;
    rows expected;
    uint64_t loads;
  };
  rows const all{{"1"}, {"2"}, {"3"}, {"4"}, {"5"}, {"6"}};
  rows const without_2{{"1"}, {"3"}, {"4"}, {"5"}, {"6"}};
  for (auto const& c :
       {range_case{"k in [100, 110] is beside both files", 2, all, 0},
        range_case{
          "k in [30, 35] meets a file at its bound", 3, {{"1"}, {"2"}, {"4"}, {"5"}, {"6"}}, 1},
        range_case{
          "a NULL key faces a file holding a NULL", 4, {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}}, 1},
        range_case{"a delete that records no bounds", 5, without_2, 1},
        range_case{"(k, s) is beside both files in s alone", 6, all, 0},
        range_case{"a delete manifest without the bounds fields", 8, without_2, 1},
        // Read as zero, the missing count takes the delete off data-b and keeps id 6.
        range_case{"a NULL key whose delete file records no null count",
                   9,
                   {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}},
                   1},
        range_case{"string bounds truncated to 16 characters", 10, all, 0},
        range_case{"a delete beside both files next to one that meets both",
                   11,
                   {{"1"}, {"3"}, {"4"}, {"6"}},
                   1},
        // Longer than iceberg_equality_key_bound_max_length, the bounds count as not recorded.
        range_case{"a delete whose own bounds are 2000 characters long", 12, all, 1},
        range_case{"six deletes with 61-character bounds", 13, all, 0},
        range_case{"(k, s) with bounds recorded for s alone", 14, all, 0},
        range_case{"(k, s) whose k cannot decide for the file holding a NULL", 15, all, 0}}) {
    INFO(c.what);
    expect_equality_rows(scan(c.sequence), c.expected, c.loads);
  }
  using sirius::test::scoped_setting;
  {
    // With bounds that long kept, the delete of sequence 12 is beside both files.
    scoped_setting length(*con, "iceberg_equality_key_bound_max_length", 4096);
    expect_equality_rows(scan(12), all, 0);
  }
  {
    // The bounds of sequence 13 are 61 bytes long: kept at a limit of 61, not at 60.
    scoped_setting length(*con, "iceberg_equality_key_bound_max_length", 61);
    expect_equality_rows(scan(13), all, 0);
  }
  {
    scoped_setting length(*con, "iceberg_equality_key_bound_max_length", 60);
    expect_equality_rows(scan(13), all, 6);
  }
  {
    // One comparison is allowed. The pairs past it are not compared, so both delete files of
    // sequence 11 are opened; leaving those pairs out returns id 2 or id 5.
    scoped_setting comparisons(*con, "iceberg_equality_key_bounds_max_comparisons", 1);
    expect_equality_rows(scan(11), {{"1"}, {"3"}, {"4"}, {"6"}}, 2);
  }
  for (auto const* limit : {"iceberg_equality_key_bounds_max_bytes",
                            "iceberg_equality_key_bounds_max_comparisons",
                            "iceberg_equality_key_bound_max_length"}) {
    // Zero in any limit turns the pruning off: the delete of sequence 2, beside both files, is
    // opened.
    INFO(limit);
    scoped_setting off(*con, limit, 0);
    expect_equality_rows(scan(2), all, 1);
  }
  {
    // A key the delete file records no range for is never looked at. Sequence 14 records
    // bounds for the second of its two keys alone, so two comparisons rule it out for both
    // data files.
    scoped_setting comparisons(*con, "iceberg_equality_key_bounds_max_comparisons", 2);
    expect_equality_rows(scan(14), all, 0);
  }
  {
    // Each key compared counts. Sequence 6 is ruled out for data file a by its second key and
    // for data file b by its first: three comparisons, and with two allowed it stays on a list.
    scoped_setting comparisons(*con, "iceberg_equality_key_bounds_max_comparisons", 2);
    expect_equality_rows(scan(6), all, 1);
  }
  {
    // A key that is looked at counts even when it cannot decide. Sequence 15 holds a NULL in
    // k, as data file b does, so k decides nothing for b and s rules the delete out: two keys
    // for each data file. With three allowed, one file is left with the delete on its list.
    scoped_setting comparisons(*con, "iceberg_equality_key_bounds_max_comparisons", 3);
    expect_equality_rows(scan(15), all, 1);
  }
  {
    // Sequence 7 deletes k = 20 and k = 45 in two files, one within each data file's bounds.
    // Counted without the bounds, each data file is subject to two deletes.
    auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
    auto reset    = reset_after_test(counters->equality_files_per_data_file_limit_for_testing);
    counters->equality_files_per_data_file_limit_for_testing = 1;
    expect_equality_rows(scan(7), without_2, 2);
  }
  // Bounds above iceberg_equality_key_bounds_max_bytes are not kept, and the deletes are opened.
  {
    // 200 bytes hold the bounds of the delete of sequence 2 and not a data file's as well.
    scoped_setting bytes(*con, "iceberg_equality_key_bounds_max_bytes", 200);
    expect_equality_rows(scan(2), all, 1);
  }
  {
    // 1000 bytes would hold the data files' bounds; the six deletes of sequence 13 take more.
    scoped_setting bytes(*con, "iceberg_equality_key_bounds_max_bytes", 1000);
    expect_equality_rows(scan(13), all, 6);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - key bounds read data manifests of different shapes",
                 "[integration][gpu_execution][iceberg]")
{
  // One data manifest records every metric map. The other has no null_value_counts field and a
  // zero NaN count; its data file holds a NULL key outside the bounds of a delete that has a
  // NULL key. Reading the NaN count for the null count takes the delete off that file and
  // keeps id 6. The second table lists the two manifests in the other order.
  for (auto const* name :
       {"iceberg_v2_eq_manifest_shapes", "iceberg_v2_eq_manifest_shapes_bare_first"}) {
    INFO(name);
    auto path = table(name);
    require_delete_files(path, 1);
    expect_equality_rows("SELECT id FROM " + pinned_scan(path) + " ORDER BY id;",
                         {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}});
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - unreliable key bounds are dropped",
                 "[integration][gpu_execution][iceberg]")
{
  using namespace sirius::op::scan;
  auto const bigint = [](int32_t) -> std::optional<duckdb::LogicalType> {
    return duckdb::LogicalType::BIGINT;
  };
  auto const inventory_of = [&](std::string const& path) {
    auto read = read_delete_inventory(*con->context, path, fixture_snapshot(path));
    REQUIRE(read.inventory);
    return *read.inventory;
  };
  auto const plan_of = [&](iceberg_delete_inventory const& inventory) {
    return read_equality_plan(*con->context, inventory, 64, bigint);
  };
  // The delete files on the list of data file @p name.
  auto const listed = [](iceberg_equality_plan const& plan, std::string const& name) {
    for (auto const& [data_file, files] : plan.by_data_file)
      if (fs::path(data_file).filename() == name) return files.size();
    FAIL("no data file " << name);
    return std::size_t{0};
  };
  auto const is_data = [](iceberg_delete_inventory::entry const& entry) {
    return entry.content == "DATA";
  };
  // Sequence 2 of the key-range table: one manifest lists data files a and b, and the bounds
  // take the delete off both.
  auto const key_ranges = [&] {
    auto const path = table("iceberg_v2_eq_key_ranges");
    auto read =
      read_delete_inventory(*con->context, path, fixture_snapshot(path, 8800000000000002));
    REQUIRE(read.inventory);
    return *read.inventory;
  };
  CHECK(listed(plan_of(key_ranges()), "data-a.parquet") == 0);
  {
    INFO("an entry read from another manifest than the inventory lists");
    // Data files a and b are listed in one manifest each, and the bounds take the delete off a.
    auto const inventory = inventory_of(table("iceberg_v2_eq_manifest_shapes"));
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 0);
    // A manifest named by a file URI is the same manifest.
    auto as_uri = inventory;
    for (auto& entry : as_uri.entries)
      if (is_data(entry)) entry.manifest_path = "file://" + entry.manifest_path;
    CHECK(listed(plan_of(as_uri), "data-a.parquet") == 0);
    // With the two manifests exchanged, each entry is read from the other one.
    auto exchanged    = inventory;
    auto const first  = std::find_if(exchanged.entries.begin(), exchanged.entries.end(), is_data);
    auto const second = std::find_if(first + 1, exchanged.entries.end(), is_data);
    REQUIRE(second != exchanged.entries.end());
    std::swap(first->manifest_path, second->manifest_path);
    CHECK(listed(plan_of(exchanged), "data-a.parquet") == 1);
  }
  {
    INFO("a manifest whose name decodes to another manifest's");
    // Data file a is expected in a manifest named by a file URI with %20. read_avro takes the
    // name as it is written, and that manifest has no live entry. Decoded, the name is that of
    // the manifest with a space, which is read for data file b and lists a as well.
    auto inventory = key_ranges();
    auto const dir =
      fs::path(
        std::find_if(inventory.entries.begin(), inventory.entries.end(), is_data)->manifest_path)
        .parent_path();
    auto const with_space = (dir / "m data.avro").string();
    fs::copy_file(dir / "m-data-1.avro", with_space, fs::copy_options::overwrite_existing);
    for (auto& entry : inventory.entries) {
      if (!is_data(entry)) continue;
      entry.manifest_path = fs::path(entry.file_path).filename() == "data-a.parquet"
                              ? "file://" + (dir / "m%20data.avro").string()
                              : with_space;
    }
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 1);
    fs::remove(with_space);
  }
  {
    INFO("a manifest name read_avro would expand as a pattern");
    // The manifest is copied under a name with brackets. As a pattern, [1] matches the 1 of
    // m-data-1.avro and [2] the 2 of m-delete-2.avro, so read_avro opens the original, not the
    // file of that name; with other files around it may open another manifest, or several.
    // DuckDB's httpfs takes a backslash in an S3 name for a pattern as well, where \1 is the 1
    // of m-data-1.avro. The local file system reads that name as it is written, so here its
    // bounds are those of the copy; they are not used wherever the name is.
    for (auto const& [content, name, pattern] :
         {std::tuple{"DATA", "m-data-1.avro", "m-data-[1].avro"},
          std::tuple{"EQUALITY_DELETES", "m-delete-2.avro", "m-delete-[2].avro"},
          std::tuple{"DATA", "m-data-1.avro", "m-data-\\1.avro"}}) {
      INFO(pattern);
      auto inventory = key_ranges();
      std::string copy;
      for (auto& entry : inventory.entries) {
        if (entry.content != content) continue;
        auto const original = entry.manifest_path;
        auto const at       = entry.manifest_path.rfind(name);
        REQUIRE(at != std::string::npos);
        entry.manifest_path.replace(at, std::string(name).size(), pattern);
        copy = entry.manifest_path;
        fs::copy_file(original, copy, fs::copy_options::overwrite_existing);
      }
      CHECK(listed(plan_of(inventory), "data-a.parquet") == 1);
      fs::remove(copy);
    }
  }
  // Both sort before an absolute path, so each is the first name of its list. DuckDB takes a
  // scheme of one character for a directory, which makes the second name relative as well.
  for (auto const relative : {std::string{"./sirius_eq_search_path/m-data.avro"},
                              std::string{"+://sirius_eq_search_path/m-data.avro"}}) {
    INFO("a relative manifest name that file_search_path finds in two directories: " << relative);
    // The inventory lists data files a and b in a manifest without a live entry, and a third
    // file under a relative name that file_search_path finds twice: as that same manifest and
    // as the one with the entries of a and b. Given the relative name, read_avro opens both
    // and reports those entries at the position after the relative name's, which is the
    // manifest the inventory lists them in. Taking their bounds takes the delete off both
    // lists; they were read from another file. A name DuckDB does not take for absolute is
    // not read for bounds.
    auto inventory = key_ranges();
    auto const listed_in =
      fs::path(
        std::find_if(inventory.entries.begin(), inventory.entries.end(), is_data)->manifest_path)
        .parent_path();
    auto const without_entries = (listed_in / "m%20data.avro").string();
    REQUIRE_FALSE(fs::exists(relative));
    sirius::test::scratch_dir first("iceberg_eq_search_first");
    sirius::test::scratch_dir second("iceberg_eq_search_second");
    for (auto const& [directory, manifest] :
         {std::pair{first.path(), "m%20data.avro"}, std::pair{second.path(), "m-data-1.avro"}}) {
      fs::create_directories((directory / relative).parent_path());
      fs::copy_file(listed_in / manifest, directory / relative);
    }
    auto third = *std::find_if(inventory.entries.begin(), inventory.entries.end(), is_data);
    third.file_path += ".third";
    third.manifest_path = relative;
    for (auto& entry : inventory.entries)
      if (is_data(entry)) entry.manifest_path = without_entries;
    inventory.entries.push_back(third);
    // Set for the database: the connection that reads the manifests is not this one.
    struct search_path_reset {
      duckdb::Connection& connection;
      ~search_path_reset() { connection.Query("SET GLOBAL file_search_path = ''"); }
    } const reset{*con};
    auto const set =
      con->Query("SET GLOBAL file_search_path = " +
                 sirius::test::sql_literal(first.path().string() + "," + second.path().string()));
    REQUIRE_FALSE(set->HasError());
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 1);
  }
  {
    INFO("a manifest name with a leading ~ under a home directory with brackets");
    // DuckDB takes ~x:// for a URI scheme, which makes the name absolute, and replaces the ~
    // by the home directory before it looks for a pattern. Under a home directory named [h]
    // the name is one: [h]x: matches the directory hx:, whose manifest has the entries of a
    // and b, and not the directory of that name, whose manifest has no live entry. Taking the
    // bounds read from hx: takes the delete off both lists.
    auto inventory = key_ranges();
    auto const listed_in =
      fs::path(
        std::find_if(inventory.entries.begin(), inventory.entries.end(), is_data)->manifest_path)
        .parent_path();
    sirius::test::scratch_dir home("iceberg_eq_home");
    for (auto const& [directory, manifest] :
         {std::pair{"[h]x:", "m%20data.avro"}, std::pair{"hx:", "m-data-1.avro"}}) {
      fs::create_directories(home.path() / directory);
      fs::copy_file(listed_in / manifest, home.path() / directory / "m-data.avro");
    }
    for (auto& entry : inventory.entries)
      if (is_data(entry)) entry.manifest_path = "~x://m-data.avro";
    // Set for the database: the connection that reads the manifests is not this one.
    struct home_directory_reset {
      duckdb::Connection& connection;
      ~home_directory_reset() { connection.Query("SET GLOBAL home_directory = ''"); }
    } const reset{*con};
    auto const set = con->Query("SET GLOBAL home_directory = " +
                                sirius::test::sql_literal((home.path() / "[h]").string()));
    REQUIRE_FALSE(set->HasError());
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 1);
  }
  {
    INFO("a data manifest with a column of its own named file_index");
    // The column holds the position read_avro would report, and the entry's bounds are beside
    // the delete. A column of the manifest is bound before read_avro's own, so the position
    // would be the file's to choose: the bounds are not used.
    auto const path = table("iceberg_v2_eq_own_file_index");
    CHECK(listed(plan_of(inventory_of(path)), "data-a.parquet") == 1);
    expect_equality_rows("SELECT id FROM " + pinned_scan(path) + " ORDER BY id;",
                         {{"1"}, {"2"}, {"3"}});
  }
  {
    INFO("a data manifest of format version 1 after one of version 2");
    // The second manifest of the list has no sequence-number columns. The read asks for none
    // it does not need, so both manifests give their bounds and the delete is on no list.
    auto const path = table("iceberg_v2_eq_mixed_manifests");
    auto const plan = plan_of(inventory_of(path));
    CHECK(listed(plan, "data-a.parquet") == 0);
    CHECK(listed(plan, "data-b.parquet") == 0);
    expect_equality_rows("SELECT id FROM " + pinned_scan(path) + " ORDER BY id;",
                         {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}, {"6"}},
                         0);
  }
  {
    INFO("an entry the inventory does not list");
    // Without data file b, the read returns an entry the inventory lacks.
    auto inventory = key_ranges();
    inventory.entries.erase(
      std::find_if(inventory.entries.begin(), inventory.entries.end(), [](auto const& entry) {
        return fs::path(entry.file_path).filename() == "data-b.parquet";
      }));
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 1);
  }
  {
    INFO("bounds maps that list the key twice");
    // In the data file's entry, then in the delete's. Both pairs are beside a delete that
    // matches the file, so taking either takes the delete off the list.
    for (auto const* name :
         {"iceberg_v2_eq_repeated_bound", "iceberg_v2_eq_repeated_delete_bound"}) {
      INFO(name);
      CHECK(listed(plan_of(inventory_of(table(name))), "data-a.parquet") == 1);
    }
  }
  {
    INFO("a data file with two live entries");
    // The first entry records the file's bounds, which meet one delete and rule the other out;
    // the second records bounds beside both. Neither is used: both deletes stay.
    auto inventory   = inventory_of(table("iceberg_v2_eq_duplicate_entry"));
    auto const first = std::find_if(inventory.entries.begin(), inventory.entries.end(), is_data);
    REQUIRE(first != inventory.entries.end());
    inventory.entries.erase(std::remove_if(first + 1, inventory.entries.end(), is_data),
                            inventory.entries.end());
    CHECK(listed(plan_of(inventory), "data-a.parquet") == 2);
  }
  {
    INFO("a read that fails after handing out entries");
    // One data manifest, larger than the buffer of a streamed read. The bounds of every entry
    // rule the delete out.
    auto const path       = table("iceberg_v2_eq_bounds_stream");
    auto inventory        = inventory_of(path);
    auto counters         = sirius::test::get_registered_sirius_context(*con)->physical_counters();
    auto const taken      = [&] { return counters->iceberg_key_bounds_entries_read.load(); };
    auto const data_files = static_cast<uint64_t>(
      std::count_if(inventory.entries.begin(), inventory.entries.end(), is_data));
    auto before = taken();
    CHECK(plan_of(inventory).files.empty());
    CHECK(taken() - before == data_files);
    auto const every_list_holds_the_delete = [](iceberg_equality_plan const& plan) {
      CHECK(plan.files.size() == 1);
      for (auto const& [data_file, files] : plan.by_data_file) {
        INFO(data_file);
        CHECK(files.size() == 1);
      }
    };
    {
      // A read that hands out one chunk and fails when the next is fetched. Sequence 2 of the
      // key-range table lists its two data files in one manifest, which is one chunk, and
      // their bounds take the delete off both lists. Both entries are taken, and neither is
      // used.
      auto const reset = reset_after_test(counters->iceberg_key_bounds_fetch_for_testing);
      counters->iceberg_key_bounds_fetch_for_testing = [](std::size_t fetched) {
        if (fetched == 1) throw std::runtime_error("injected: second fetch");
      };
      before          = taken();
      auto const plan = plan_of(key_ranges());
      CHECK(taken() - before == 2);
      CHECK(plan.by_data_file.size() == 2);
      every_list_holds_the_delete(plan);
    }
    // A read that fails by itself: the large manifest with its last entry damaged. How many
    // entries it hands out before it fails is not determined; none of their bounds is used.
    auto const manifest = (fs::path(path) / "metadata" / "m-data-1.avro").string();
    auto const damaged  = damaged_copy(manifest);
    for (auto& entry : inventory.entries)
      if (entry.manifest_path == manifest) entry.manifest_path = damaged;
    every_list_holds_the_delete(plan_of(inventory));
    fs::remove(damaged);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - key bounds leave groups and batches as they were",
                 "[integration][gpu_execution][iceberg]")
{
  using namespace sirius::op::scan;
  auto const bigint = [](int32_t) -> std::optional<duckdb::LogicalType> {
    return duckdb::LogicalType::BIGINT;
  };
  auto const named = [](iceberg_equality_plan const& plan, std::string const& name) {
    for (auto const& [data_file, files] : plan.by_data_file)
      if (fs::path(data_file).filename() == name) return data_file;
    FAIL("no data file " << name);
    return std::string();
  };
  {
    // Data files a and b of partition A hold ids [1, 3] and [4, 6]. A delete of id 2 is stored
    // in A and a delete of id 5 under an unpartitioned spec: both apply to both data files, and
    // the bounds leave each on one list.
    auto path = table("iceberg_v2_eq_partition_bounds");
    expect_equality_rows(
      "SELECT id FROM " + pinned_scan(path) + " ORDER BY id;", {{"1"}, {"3"}, {"4"}, {"6"}}, 2);
    auto inventory = read_delete_inventory(*con->context, path, fixture_snapshot(path));
    REQUIRE(inventory.inventory);
    auto const plan = read_equality_plan(*con->context, *inventory.inventory, 64, bigint);
    REQUIRE(plan.files.size() == 2);
    auto const a = named(plan, "data-a.parquet"), b = named(plan, "data-b.parquet");
    CHECK(plan.by_data_file.at(a).size() == 1);
    CHECK(plan.by_data_file.at(b).size() == 1);
    CHECK(plan.by_data_file.at(a) != plan.by_data_file.at(b));
    // The two deletes apply to the same data files, so they are one group although they are
    // stored under different specs, and the data files can share a batch.
    CHECK(plan.files[0].scope == plan.files[1].scope);
    auto const grouping = group_equality_deletes(plan);
    CHECK(grouping.files.size() == 1);
    CHECK(grouping.by_data_file.at(a) == grouping.by_data_file.at(b));
  }
  {
    // Sequence 4 of the key-range table deletes k = NULL and 100 and records one NULL. Data
    // file a records none, which is enough for the bounds to decide; data file b holds one.
    auto path = table("iceberg_v2_eq_key_ranges");
    auto inventory =
      read_delete_inventory(*con->context, path, fixture_snapshot(path, 8800000000000004));
    REQUIRE(inventory.inventory);
    auto const plan = read_equality_plan(*con->context, *inventory.inventory, 64, bigint);
    CHECK(plan.by_data_file.at(named(plan, "data-a.parquet")).empty());
    CHECK(plan.by_data_file.at(named(plan, "data-b.parquet")).size() == 1);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - equality keys outside the supported types decline",
                 "[integration][gpu_execution][iceberg]")
{
  // One sibling snapshot per key, each deleting id 2 by that key alone. These keys are refused
  // before any delete file is opened.
  auto path = table("iceberg_v2_eq_unsupported_keys");
  auto index =
    static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported);
  struct key_case {
    char const* key;
    int64_t sequence;
    bool duckdb_applies;
  };
  for (auto const& c : {key_case{"decimal", 2, true},
                        key_case{"float", 3, true},
                        key_case{"struct member", 4, false},
                        key_case{"dropped column", 5, true}}) {
    INFO("key: " << c.key);
    auto scan = "iceberg_scan('" + path +
                "', snapshot_from_id = " + std::to_string(8800000000000000 + c.sequence) + ")";
    auto before = sirius::test::get_transparent_execution_stats(*con);
    // DuckDB's reader at the verified extension build does not apply a delete keyed on a struct
    // member. The row it keeps is its answer; this path only has to hand the scan over.
    expect_iceberg_rows("SELECT id FROM " + scan + " ORDER BY id;",
                        gpu_route::plan_fallback,
                        c.duckdb_applies
                          ? std::vector<std::vector<std::string>>{{"1"}, {"3"}}
                          : std::vector<std::vector<std::string>>{{"1"}, {"2"}, {"3"}});
    auto after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
    CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  }
}

TEST_CASE("iceberg equality deletes are built on the configured GPU rather than the planning one",
          "[iceberg][multi_gpu][isolated_context]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Requires two visible GPUs for subset [1]");
  rmm::cuda_set_device_raii const caller_guard{rmm::cuda_device_id{0}};
  sirius::test::scratch_dir scratch{"iceberg_equality_gpu1"};
  {
    std::ofstream config(scratch.path() / "gpu1.yaml");
    config << R"(sirius:
  topology:
    gpu_ids: [1]
  memory:
    gpu:
      usage_limit_fraction: 0.2
    host:
      capacity_bytes: 32000000000
      initial_number_pools: 2
      pool_size: 128
      block_size: 1048576
)";
  }
  auto db = sirius::test::open_sirius_db(nullptr, scratch.path() / "gpu1.yaml");
  duckdb::Connection con(*db);
  auto run = [&](std::string const& sql) {
    auto result = con.Query(sql);
    if (result->HasError()) UNSCOPED_INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run("LOAD iceberg");
  auto spaces = sirius::test::get_registered_sirius_context(con)
                  ->get_memory_manager()
                  .get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(spaces.size() == 1);
  REQUIRE(spaces.front()->get_device_id() == 1);

  // Installed after runtime initialization, which may probe every visible GPU. From here on any
  // RMM allocation on the excluded GPU 0, the planning thread's device, fails.
  rmm::mr::limiting_resource_adaptor reject_excluded{
    cuda::mr::any_resource<cuda::mr::device_accessible>{
      rmm::mr::get_per_device_resource_ref(rmm::cuda_device_id{0})},
    0};
  auto previous =
    rmm::mr::set_per_device_resource(rmm::cuda_device_id{0},
                                     cuda::mr::any_resource<cuda::mr::device_accessible>{
                                       rmm::device_async_resource_ref{reject_excluded}});
  absl::Cleanup restore_resource = [&] {
    rmm::mr::set_per_device_resource(rmm::cuda_device_id{0}, std::move(previous));
  };

  run("SET gpu_execution=true");
  run("SET enable_duckdb_fallback=false");
  auto const before = sirius::test::get_transparent_execution_stats(con);
  auto result       = run("SELECT fruit, count FROM iceberg_scan('" +
                    equality_fixture("iceberg_v2_eq_wide_delete_file") + "') ORDER BY count");
  auto const after  = sirius::test::get_transparent_execution_stats(con);
  sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1, 0);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 1);
  CHECK(
    MultiFormatFixtureBase::collect_rows(*result) ==
    std::vector<std::vector<std::string>>{{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  REQUIRE(rmm::get_current_cuda_device() == rmm::cuda_device_id{0});
}

TEST_CASE("iceberg equality deletes are built once on a GPU configured with two memory spaces",
          "[iceberg][isolated_context]")
{
  sirius::test::scratch_dir scratch{"iceberg_equality_two_spaces"};
  {
    std::ofstream config(scratch.path() / "two-spaces.yaml");
    config << R"(sirius:
  space:
    gpu:
      - { device_id: 0, memory_capacity: 512Mi }
      - { device_id: 0, memory_capacity: 512Mi }
    host:
      - { numa_id: 0, memory_capacity: 4Gi, block_size: 1Mi, pool_size: 128 }
)";
  }
  auto db = sirius::test::open_sirius_db(nullptr, scratch.path() / "two-spaces.yaml");
  duckdb::Connection con(*db);
  auto run = [&](std::string const& sql) {
    auto result = con.Query(sql);
    if (result->HasError()) UNSCOPED_INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run("LOAD iceberg");
  auto const spaces = sirius::test::get_registered_sirius_context(con)
                        ->get_memory_manager()
                        .get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(spaces.size() == 2);
  REQUIRE(spaces[0]->get_device_id() == spaces[1]->get_device_id());
  std::array const idle{spaces[0]->get_available_memory(), spaces[1]->get_available_memory()};

  // One DuckDB thread keeps the submitted plan idle: its tables are built and no task has run.
  run("SET threads=1");
  run("SET gpu_execution=true");
  run("SET enable_duckdb_fallback=false");
  auto const before = sirius::test::get_transparent_execution_stats(con);
  auto prepared =
    con.Prepare("SELECT fruit, count FROM iceberg_scan('" +
                equality_fixture("iceberg_v2_eq_wide_delete_file") + "') ORDER BY count");
  REQUIRE_FALSE(prepared->HasError());
  duckdb::vector<duckdb::Value> parameters;
  auto pending = prepared->Submit(parameters);
  REQUIRE_FALSE(pending->HasError());
  // A second set of tables on the same device would be held by the other space and never probed.
  CHECK((spaces[0]->get_available_memory() < idle[0]) +
          (spaces[1]->get_available_memory() < idle[1]) ==
        1);
  pending->Complete();
  REQUIRE_FALSE(pending->HasError());
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(con), 1, 0, 1, 0);
  CHECK(
    MultiFormatFixtureBase::collect_rows(*pending) ==
    std::vector<std::vector<std::string>>{{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE("iceberg equality deletes are applied on every GPU a query can be admitted to",
          "[iceberg][multi_gpu][isolated_context]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Requires two visible GPUs");
  // 0 admits a query to both GPUs, 1 to the first one only. An estimate that one GPU covers
  // also admits it to the first only, but is made after the tables are built on both.
  auto const [gpus_per_query, admission_bytes_per_gpu] =
    GENERATE(table<int, uint64_t>({{0, 0}, {1, 0}, {0, uint64_t{1} << 40}}));
  sirius::test::scratch_dir scratch{"iceberg_equality_2gpu"};
  {
    std::ofstream config(scratch.path() / "2gpu.yaml");
    config << "sirius:\n  topology:\n    num_gpus: 2\n    gpus_per_query: " << gpus_per_query << R"(
  memory:
    gpu:
      usage_limit_fraction: 0.2
    host:
      capacity_bytes: 32000000000
      initial_number_pools: 2
      pool_size: 128
      block_size: 1048576
)";
  }
  auto db = sirius::test::open_sirius_db(nullptr, scratch.path() / "2gpu.yaml");
  duckdb::Connection con(*db);
  auto run = [&](std::string const& sql) {
    auto result = con.Query(sql);
    if (result->HasError()) UNSCOPED_INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run("LOAD iceberg");
  auto sirius = sirius::test::get_registered_sirius_context(con);
  auto const spaces =
    sirius->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(spaces.size() == 2);
  auto const* second = spaces[0]->get_device_id() == 1 ? spaces[0] : spaces[1];
  REQUIRE(second->get_device_id() == 1);
  auto const idle = second->get_available_memory();

  // The table's five data files differ in the delete groups that apply to them, so each is a
  // batch of its own, and the batches alternate between the admitted devices.
  std::mutex mutex;
  std::set<int> devices;
  std::size_t second_while_scanning    = idle;
  auto counters                        = sirius->physical_counters();
  auto reset                           = reset_after_test(counters->scan_execution_for_testing,
                                counters->iceberg_equality_open_for_testing);
  counters->scan_execution_for_testing = [&](bool, auto const&) {
    std::lock_guard lock{mutex};
    devices.insert(rmm::get_current_cuda_device().value());
    second_while_scanning = std::min(second_while_scanning, second->get_available_memory());
  };
  // By the last delete file, the earlier groups are built on every device the load was given.
  std::size_t second_while_loading            = idle;
  counters->iceberg_equality_open_for_testing = [&](std::string const&) {
    second_while_loading = std::min(second_while_loading, second->get_available_memory());
  };

  run("SET gpu_execution=true");
  run("SET enable_duckdb_fallback=false");
  run("SET admission_bytes_per_gpu=" + std::to_string(admission_bytes_per_gpu));
  auto const query = "SELECT v FROM iceberg_scan('" +
                     equality_fixture("iceberg_v2_eq_partition_shapes") + "') ORDER BY v";
  auto const before                           = sirius::test::get_transparent_execution_stats(con);
  auto gpu                                    = run(query);
  auto const after                            = sirius::test::get_transparent_execution_stats(con);
  counters->iceberg_equality_open_for_testing = {};
  sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1, 0);
  // Five delete files, each read once: a second device copies the keys the first one decoded.
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 5);
  {
    std::lock_guard lock{mutex};
    if (gpus_per_query == 1 || admission_bytes_per_gpu != 0) {
      // No task runs on the second GPU, so it holds no tables while the scan runs.
      CHECK(devices == std::set<int>{0});
      CHECK(second_while_scanning == idle);
      // A cap of one GPU builds nothing on the second. The estimate is made after the load, so
      // its tables are built there and then released.
      CHECK((second_while_loading == idle) == (gpus_per_query == 1));
    } else {
      CHECK(devices == std::set<int>{0, 1});
    }
  }

  run("SET gpu_execution=false");
  auto cpu = run(query);
  sirius::test::require_transparent_execution_delta(
    after, sirius::test::get_transparent_execution_stats(con), 0, 0, 0);
  std::vector<std::vector<std::string>> const expected{
    {"12"}, {"13"}, {"21"}, {"22"}, {"23"}, {"31"}, {"33"}, {"41"}, {"42"}, {"43"}, {"51"}, {"52"}};
  CHECK(MultiFormatFixtureBase::collect_rows(*gpu) == expected);
  CHECK(MultiFormatFixtureBase::collect_rows(*cpu) == expected);

  // A load that fails on its last delete file, when the earlier groups are complete on every
  // device, releases them all and leaves the next query able to run.
  std::vector<std::size_t> available;
  for (auto const* space : spaces)
    available.push_back(space->get_available_memory());
  run("SET gpu_execution=true");
  std::size_t opened                          = 0;
  counters->iceberg_equality_open_for_testing = [&](std::string const&) {
    if (++opened == 5) throw std::runtime_error("injected: the last delete file");
  };
  auto failed                                 = con.Query(query);
  counters->iceberg_equality_open_for_testing = {};
  REQUIRE(failed);
  CHECK(failed->HasError());
  CHECK(opened == 5);
  std::size_t index = 0;
  for (auto const* space : spaces)
    CHECK(space->get_available_memory() == available[index++]);
  auto const before_retry = sirius::test::get_transparent_execution_stats(con);
  auto retry              = run(query);
  sirius::test::require_transparent_execution_delta(
    before_retry, sirius::test::get_transparent_execution_stats(con), 1, 0, 1, 0);
  CHECK(MultiFormatFixtureBase::collect_rows(*retry) == expected);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - an equality delete no reader serves declines unopened",
                 "[integration][gpu_execution][iceberg]")
{
  // Only the delete file is out of reach, and nothing exists where the manifest puts it: under
  // a URI no backend reads, or as an Avro file. With the fallback off the refusal is the
  // statement's error, so no reader goes on to open it.
  using reason = sirius::op::scan::verdict_reason;
  struct unread {
    char const* table;
    reason declined;
    char const* text;
  };
  for (auto const& [name, declined, text] :
       {unread{"iceberg_v2_eq_remote_delete",
               reason::iceberg_equality_remote,
               "is remote and no Sirius backend reads its URI"},
        unread{"iceberg_v2_eq_avro_delete",
               reason::iceberg_equality_file_format,
               "is stored as AVRO"}}) {
    INFO(name);
    sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table(name)));
    REQUIRE(result);
    REQUIRE(result->HasError());
    CHECK_THAT(result->GetError(), Catch::Matchers::ContainsSubstring(text));
    auto after = sirius::test::get_transparent_execution_stats(*con);
    auto index = static_cast<std::size_t>(declined);
    CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
    CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - an Avro equality delete that applies to no data "
                 "file does not decline",
                 "[integration][gpu_execution][iceberg]")
{
  // The Avro delete is live and was committed before the only data file, so it applies to
  // nothing. Nothing exists where the manifest puts it: the rows come back only if no reader
  // opens it, and the scan stays on the GPU only if its format is not held against it.
  auto path = table("iceberg_v2_eq_avro_delete_older");
  require_delete_files(path, 1);
  auto inventory =
    sirius::op::scan::read_delete_inventory(*con->context, path, fixture_snapshot(path));
  REQUIRE(inventory.inventory);
  CHECK(inventory.equality_count == 1);
  CHECK(std::ranges::any_of(inventory.inventory->entries, [](auto const& entry) {
    return entry.content == "EQUALITY_DELETES" &&
           duckdb::StringUtil::CIEquals(entry.file_format, "avro");
  }));
  CHECK(
    sirius::op::scan::read_equality_plan(*con->context, *inventory.inventory, 64).files.empty());

  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  // No delete payload is loaded: the plan retained no file to load.
  expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                       {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}},
                       0);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - equality deletes above the statement ceiling decline",
                 "[integration][gpu_execution][iceberg]")
{
  // The fixture's delete file holds 2 rows. The ceiling is charged from the manifest's
  // record_count, per statement: one scan fits under 3, two scans of the same table do not.
  auto path     = table("iceberg_v2_eq_wide_delete_file");
  auto scan     = pinned_scan(path);
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset    = reset_after_test(counters->statement_equality_limit_for_testing);
  auto index = static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_budget);
  auto declines = [&] {
    return sirius::test::get_transparent_execution_stats(*con).semantic_declines[index];
  };
  auto loads = [&] {
    return sirius::test::get_transparent_execution_stats(*con).iceberg_delete_payload_loads;
  };

  counters->statement_equality_limit_for_testing = 1;
  auto before_declines                           = declines();
  auto before_loads                              = loads();
  expect_iceberg_rows("SELECT count FROM " + scan + " ORDER BY count;",
                      gpu_route::plan_fallback,
                      {{"1"}, {"3"}, {"5"}});
  CHECK(declines() == before_declines + 1);
  CHECK(loads() == before_loads);  // refused before any delete file is opened

  counters->statement_equality_limit_for_testing = 3;
  expect_equality_rows("SELECT count FROM " + scan + " ORDER BY count;", {{"1"}, {"3"}, {"5"}});

  before_declines = declines();
  before_loads    = loads();
  auto result = con->Query("SELECT count FROM " + scan + " UNION ALL SELECT count FROM " + scan +
                           " ORDER BY count;");
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  CHECK(collect_rows(*result) ==
        std::vector<std::vector<std::string>>{{"1"}, {"1"}, {"3"}, {"3"}, {"5"}, {"5"}});
  CHECK(declines() == before_declines + 1);
  CHECK(loads() == before_loads);

  counters->statement_equality_limit_for_testing = 4;
  before_declines                                = declines();
  before_loads                                   = loads();
  result = con->Query("SELECT count FROM " + scan + " UNION ALL SELECT count FROM " + scan +
                      " ORDER BY count;");
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  CHECK(collect_rows(*result) ==
        std::vector<std::vector<std::string>>{{"1"}, {"1"}, {"3"}, {"3"}, {"5"}, {"5"}});
  CHECK(declines() == before_declines);
  CHECK(loads() == before_loads + 2);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - too many equality deletes on one data file decline",
                 "[integration][gpu_execution][iceberg]")
{
  // The fixture's one data file is subject to two delete files.
  auto query =
    "SELECT fruit, count FROM " +
    pinned_scan(
      (get_project_root() / "test/cpp/integration/data/iceberg_v2_eq_multi_delete_file").string()) +
    " ORDER BY count;";
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset    = reset_after_test(counters->equality_files_per_data_file_limit_for_testing);
  auto index = static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_budget);

  counters->equality_files_per_data_file_limit_for_testing = 1;
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows(
    query, gpu_route::plan_fallback, {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);

  counters->equality_files_per_data_file_limit_for_testing = 2;
  expect_equality_rows(query, {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}}, 2);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqRulesFixture,
                 "gpu_execution iceberg - a delete table that does not fit falls back cleanly",
                 "[integration][gpu_execution][iceberg]")
{
  auto query = "SELECT fruit, count FROM " + pinned_scan(table("iceberg_v2_eq_wide_delete_file")) +
               " ORDER BY count;";
  auto context = sirius::test::get_registered_sirius_context(*con);
  auto spaces =
    context->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(spaces.empty());
  auto* space = context->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU,
                                                               spaces.front()->get_id().device_id);
  auto const available = space->get_available_memory();
  {
    // With the whole device reserved, the build's first allocation is refused.
    auto held = space->make_reservation_upto(space->get_max_memory());
    REQUIRE(held);
    expect_iceberg_rows(
      query, gpu_route::plan_fallback, {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  }
  CHECK(space->get_available_memory() == available);
  expect_equality_rows(query, {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

//===----------------------------------------------------------------------===//
// V3 deletion vectors (Puffin / Roaring bitmap).
//
// Same data and same surviving rows as the V2 positional fixture — deliberately, so the DV
// path is checked to produce identical output to the positional path.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergDVFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergDVFixture()
  {
    dv_path =
      (get_project_root() / "test/cpp/integration/data/iceberg_v3_deletion_vector").string();
  }

  std::string dv_path;
};

TEST_CASE_METHOD(GPUExecutionIcebergDVFixture,
                 "gpu_execution iceberg - V3 deletion vector basic scan",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(dv_path, 1);
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(dv_path) + " ORDER BY count;",
                      kDeletionVectorRoute,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergDVFixture,
                 "gpu_execution iceberg - V3 deletion vector count(*)",
                 "[integration][gpu_execution][iceberg]")
{
  require_delete_files(dv_path, 1);
  expect_iceberg_rows(
    "SELECT count(*) FROM " + pinned_scan(dv_path) + ";", kDeletionVectorRoute, {{"3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergDVFixture,
                 "gpu_execution iceberg - V3 deletion vector filter",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  // A filter over the surviving rows: a deleted row must not reappear because a predicate
  // happens to select it.
  require_delete_files(dv_path, 1);
  expect_iceberg_rows("SELECT fruit, count, filename, file_row_number FROM " +
                        pinned_scan(dv_path) + " WHERE count > 2 ORDER BY count;",
                      kDeletionVectorRoute,
                      {{"cherry",
                        "3",
                        "test/cpp/integration/data/iceberg_v3_deletion_vector/data/"
                        "00000-0-d7e8f9a0-0007-0007-0007-000000000001-00001.parquet",
                        "2"},
                       {"elderberry",
                        "5",
                        "test/cpp/integration/data/iceberg_v3_deletion_vector/data/"
                        "00000-0-d7e8f9a0-0007-0007-0007-000000000001-00001.parquet",
                        "4"}});
}

//===----------------------------------------------------------------------===//
// A deletion vector that a later commit REPLACED.
//
// Every other fixture here is a single snapshot in which every manifest entry is ADDED — the one
// shape where reading a manifest as a picture of the present is accidentally correct. A manifest
// is a log: compaction routinely rewrites a deletion vector, leaving the superseded entry at
// status DELETED beside its replacement, both naming the same data file.
//
// Hand-forged, because pyiceberg refuses to write delete files at all, so the conformance corpus
// cannot reach this. See data/iceberg_v3_dv_replaced/generate.py.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergDVReplacedFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergDVReplacedFixture()
  {
    dv_replaced_path =
      (get_project_root() / "test/cpp/integration/data/iceberg_v3_dv_replaced").string();
  }

  std::string dv_replaced_path;
};

TEST_CASE_METHOD(GPUExecutionIcebergDVReplacedFixture,
                 "gpu_execution iceberg - a retired deletion vector stays retired",
                 "[integration][gpu_execution][iceberg]")
{
  // Two PUFFIN entries for one data file: the live replacement (ADDED, deletes positions 1 and 3)
  // and the vector it replaced (DELETED, deletes 0, 1, 2 and 4). The retired one is written LAST,
  // so a reader that ignores `status` and lets the last entry win returns 1 row rather than 3 —
  // resurrecting rows the table deleted and dropping rows it kept.
  REQUIRE(delete_file_count(dv_replaced_path) == 2);
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(dv_replaced_path) + " ORDER BY count;",
    kDeletionVectorRoute,
    {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

//===----------------------------------------------------------------------===//
// A manifest entry that points at ANOTHER data file's deletion vector.
//
// Hand-forged; see data/iceberg_v3_dv_misbound/generate.py.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergDVMisboundFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergDVMisboundFixture()
  {
    dv_misbound_path =
      (get_project_root() / "test/cpp/integration/data/iceberg_v3_dv_misbound").string();
  }

  std::string dv_misbound_path;
};

TEST_CASE_METHOD(
  GPUExecutionIcebergDVMisboundFixture,
  "gpu_execution iceberg - a deletion vector bound to the wrong data file is refused",
  "[integration][gpu_execution][iceberg]")
{
  // One Puffin holds a vector for each of two data files, and the two manifest entries carry each
  // other's offsets. Both blobs are well formed, so magic and CRC pass; both delete exactly one
  // position, so record_count passes as well. Only the footer descriptor's `referenced-data-file`
  // disagrees, which is why the spec requires content_offset/content_size_in_bytes to match it.
  //
  // Qualified DV descriptors are checked on preparation workers. A misbound footer
  // fails before that file decodes; the existing replay policy hands the query back
  // to DuckDB, whose reader does not check this descriptor. The rows below are its
  // misbound answer, which Sirius must not report as successful GPU execution.
  REQUIRE(delete_file_count(dv_misbound_path) == 2);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(dv_misbound_path) + " ORDER BY count;",
    gpu_route::runtime_fallback,
    {{"apple", "1"},
     {"banana", "2"},
     {"cherry", "3"},
     {"date", "4"},
     {"fig", "6"},
     {"honeydew", "8"},
     {"indian fig", "9"},
     {"jackfruit", "10"}});
  auto after  = sirius::test::get_transparent_execution_stats(*con);
  auto cause  = static_cast<size_t>(sirius::transparent::late_failure_cause::physical_input);
  auto reason = static_cast<size_t>(sirius::op::scan::verdict_reason::iceberg_delete_corrupt);
  CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
  CHECK(after.late_replays[cause] == before.late_replays[cause] + 1);
  // Both misbound files may fail validation before preparation stops.
  CHECK(after.split_physical_rejections[reason] >= before.split_physical_rejections[reason] + 1);
  CHECK(after.split_physical_rejections[reason] <= before.split_physical_rejections[reason] + 2);
}

//===----------------------------------------------------------------------===//
// Delete entries that a later commit RETIRED.
//
// Both tables still LIST a delete file; neither still applies one. See
// data/generate_retired_entry_fixtures.py.
//===----------------------------------------------------------------------===//

class GPUExecutionIcebergRetiredFixture : public GPUExecutionIcebergFixture {
 public:
  GPUExecutionIcebergRetiredFixture()
  {
    auto const root  = get_project_root() / "test/cpp/integration/data";
    pos_retired_path = (root / "iceberg_v2_pos_delete_retired").string();
    eq_retired_path  = (root / "iceberg_v2_eq_delete_retired").string();
  }

  std::string pos_retired_path;
  std::string eq_retired_path;
};

TEST_CASE_METHOD(GPUExecutionIcebergRetiredFixture,
                 "gpu_execution iceberg - a retired positional-delete file stops applying",
                 "[integration][gpu_execution][iceberg]")
{
  // The canary counts what the manifest LISTS, so it is 1 here even though nothing applies —
  // which is the whole point: the table looks like it has a delete file and must behave as
  // though it does not. A status-blind reader returns 3 of these 5 rows.
  require_delete_files(pos_retired_path, 1);
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(pos_retired_path) + " ORDER BY count;",
    gpu_route::gpu,
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergRetiredFixture,
                 "gpu_execution iceberg - a retired equality-delete file does not refuse the GPU",
                 "[integration][gpu_execution][iceberg]")
{
  // With the table's only equality-delete entry retired there is nothing to plan or apply. A
  // status-blind reader would load the retired file and delete two rows.
  require_delete_files(eq_retired_path, 1);
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(eq_retired_path) + " ORDER BY count;",
    gpu_route::gpu,
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}});
}

//===----------------------------------------------------------------------===//
// Position deletes ordered by data sequence number, and the row lineage of a V3 table.
//===----------------------------------------------------------------------===//

/// Path of table @p name of generate_sequence_lineage_fixtures.py, which builds its tables once
/// per process, into a scratch directory.
static std::string sequence_lineage_fixture(std::string const& name)
{
  static sirius::test::scratch_dir generated("iceberg_sequence_lineage");
  static bool ready = [] {
    auto const script =
      get_project_root() / "test/cpp/integration/data/generate_sequence_lineage_fixtures.py";
    auto const command =
      "python3 -B '" + script.string() + "' --out '" + generated.path().string() + "' > /dev/null";
    REQUIRE(std::system(command.c_str()) == 0);
    return true;
  }();
  (void)ready;
  auto const path = generated.path() / name;
  REQUIRE(fs::exists(path / "metadata/v1.metadata.json"));
  return path.string();
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - position deletes follow sequence numbers and row "
                 "lineage is stored or inherited",
                 "[integration][gpu_execution][iceberg][virtual_columns]")
{
  using reason        = sirius::op::scan::verdict_reason;
  auto const stats    = [&] { return sirius::test::get_transparent_execution_stats(*con); };
  auto const declines = [&](reason why) {
    return stats().semantic_declines[static_cast<std::size_t>(why)];
  };

  // One delete file at sequence 2 names rows of three data files. a.parquet, at sequence 3,
  // keeps its rows: matching by path alone returns 11 rows. c.parquet, at sequence 2, loses its
  // row: asking for an older data file returns 14.
  auto const table = sequence_lineage_fixture("position_order");
  require_delete_files(table, 1);
  auto before = stats();
  std::vector<std::vector<std::string>> const thirteen{{"apple", "1"},
                                                       {"banana", "2"},
                                                       {"cherry", "3"},
                                                       {"date", "4"},
                                                       {"elderberry", "5"},
                                                       {"grape", "7"},
                                                       {"honeydew", "8"},
                                                       {"kiwi", "9"},
                                                       {"lemon", "10"},
                                                       {"mango", "11"},
                                                       {"nectarine", "12"},
                                                       {"orange", "13"},
                                                       {"papaya", "14"}};
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(table) + " ORDER BY count;",
                      gpu_route::gpu,
                      thirteen);
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 1);

  // The same files, each named as a `file:` URI by its manifest and by the delete. The names
  // equal the paths as they are written, and a.parquet stays out of the delete's reach; paths
  // kept without the scheme and names looked up with it lose it, and its rows 2 and 4.
  expect_iceberg_rows("SELECT fruit, count FROM " +
                        pinned_scan(sequence_lineage_fixture("position_order_uri")) +
                        " ORDER BY count;",
                      gpu_route::gpu,
                      thirteen);

  // A deletion vector is ordered the same way. This one is older than the data file it names:
  // it is not loaded, and matching by `referenced_data_file` alone returns 3 rows.
  auto const vector = sequence_lineage_fixture("vector_order");
  require_delete_files(vector, 1);
  before = stats();
  expect_iceberg_rows(
    "SELECT fruit, count FROM " + pinned_scan(vector) + " ORDER BY count;",
    gpu_route::gpu,
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}});
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);

  // a.parquet listed a second time at sequence 1: the delete applies to that entry and not to
  // the one at 3, which deletes kept by path cannot serve. The plan declines, and DuckDB reads
  // the file once with the delete and once without.
  auto unordered = declines(reason::iceberg_position_order);
  expect_iceberg_rows("SELECT fruit, count FROM " +
                        pinned_scan(sequence_lineage_fixture("position_order_twice")) +
                        " ORDER BY count;",
                      gpu_route::plan_fallback,
                      {{"apple", "1"},
                       {"apple", "1"},
                       {"banana", "2"},
                       {"cherry", "3"},
                       {"cherry", "3"},
                       {"date", "4"},
                       {"elderberry", "5"},
                       {"elderberry", "5"},
                       {"grape", "7"},
                       {"honeydew", "8"},
                       {"kiwi", "9"},
                       {"lemon", "10"},
                       {"mango", "11"},
                       {"nectarine", "12"},
                       {"orange", "13"},
                       {"papaya", "14"}});
  CHECK(declines(reason::iceberg_position_order) == unordered + 1);

  using entries       = std::vector<sirius::op::scan::iceberg_delete_inventory::entry>;
  auto const discover = [&](std::string const& path, std::function<void(entries&)> const& change) {
    auto inventory =
      sirius::op::scan::read_delete_inventory(*con->context, path, fixture_snapshot(path));
    REQUIRE(inventory.inventory);
    change(inventory.inventory->entries);
    return sirius::op::scan::discover_from_manifests(
      *con->context, path, std::move(*inventory.inventory));
  };
  auto const first = [](entries& all, std::string_view content) -> auto& {
    return *std::find_if(
      all.begin(), all.end(), [&](auto const& entry) { return entry.content == content; });
  };
  // Only a data file newer than the oldest delete can be out of a delete's reach, and only
  // those are kept: a.parquet.
  auto const ordered = discover(table, [](entries&) {});
  REQUIRE(ordered.position_order);
  CHECK(ordered.position_order->delete_files == std::vector<int64_t>{2});
  REQUIRE(ordered.position_order->newer_data_files.size() == 1);
  CHECK(ordered.position_order->newer_data_files.begin()->first.ends_with("/a.parquet"));
  CHECK(ordered.position_order->newer_data_files.begin()->second == 3);
  // A file without a data sequence number cannot be ordered.
  for (auto const* content : {"POSITION_DELETES", "DATA"}) {
    CAPTURE(content);
    REQUIRE_THROWS_WITH(
      discover(table, [&](entries& all) { first(all, content).data_sequence_number = -1; }),
      Catch::Matchers::ContainsSubstring("has no data sequence number"));
  }
  // Nor can a path listed at two, whether its other entry is newer than the delete or not, or
  // the vectors of one Puffin file.
  for (int64_t const sequence : {1, 4}) {
    CAPTURE(sequence);
    REQUIRE_THROWS_WITH(discover(table,
                                 [&](entries& all) {
                                   auto twin =
                                     *std::find_if(all.begin(), all.end(), [](auto const& entry) {
                                       return entry.file_path.ends_with("/a.parquet");
                                     });
                                   twin.data_sequence_number = sequence;
                                   all.push_back(std::move(twin));
                                 }),
                        Catch::Matchers::ContainsSubstring("at two data sequence numbers"));
  }
  REQUIRE_THROWS_WITH(discover(vector,
                               [&](entries& all) {
                                 auto twin = first(all, "POSITION_DELETES");
                                 ++twin.data_sequence_number;
                                 all.push_back(std::move(twin));
                               }),
                      Catch::Matchers::ContainsSubstring("at two data sequence numbers"));
  // Only the load of Parquet position-delete files needs the order after discovery.
  CHECK_FALSE(discover(vector, [](entries&) {}).position_order);

  // Row lineage. a.parquet and a2.parquet hold the same five rows and inherit 100..104 and
  // 105..109 at sequence 1: taking one file's first row id for a batch of both repeats
  // 100..104, and the position alone reads 0..4. b.parquet inherits 200.. at sequence 2 and
  // stores both columns out of the table's column order: `_row_id` 7, null, 9 and the sequence
  // number null, 1, null. Ignoring the stored values reads 200, 201, 202 and 2, 2, 2; reading
  // the file's columns in their own order hands out `count`. b2.parquet has the same physical
  // schema and follows it, inheriting 203..: `_row_id` null, 12 and the sequence number 1,
  // null. c0.parquet and c.parquet have no first row id, so they have no row lineage.
  // c0.parquet holds a.parquet's rows and shares a batch with files that have lineage: its
  // rows read NULL and not a neighbour's ids. c.parquet reads NULL and not the 50 and 1 it
  // stores.
  auto const scan     = pinned_scan(sequence_lineage_fixture("row_lineage"));
  auto const unproved = declines(reason::iceberg_row_lineage);
  expect_iceberg_rows(
    "SELECT _row_id, _last_updated_sequence_number, count FROM " + scan + " ORDER BY 1;",
    gpu_route::gpu,
    {{"7", "2", "6"},        {"9", "2", "8"},       {"12", "2", "10"},     {"100", "1", "1"},
     {"101", "1", "2"},      {"102", "1", "3"},     {"103", "1", "4"},     {"104", "1", "5"},
     {"105", "1", "1"},      {"106", "1", "2"},     {"107", "1", "3"},     {"108", "1", "4"},
     {"109", "1", "5"},      {"201", "1", "7"},     {"203", "1", "9"},     {"NULL", "NULL", "1"},
     {"NULL", "NULL", "2"},  {"NULL", "NULL", "3"}, {"NULL", "NULL", "4"}, {"NULL", "NULL", "5"},
     {"NULL", "NULL", "11"}, {"NULL", "NULL", "12"}});
  // The column is the scan's only one, follows a column the scan reads for a pushed filter,
  // and is read by a pushed filter only; the last reads the sequence number without `_row_id`.
  std::vector<std::pair<std::string, std::vector<std::vector<std::string>>>> const reads{
    {"SELECT _row_id FROM " + scan + " WHERE _row_id < 102 ORDER BY 1;",
     {{"7"}, {"9"}, {"12"}, {"100"}, {"101"}}},
    {"SELECT _row_id FROM " + scan + " WHERE count > 4 ORDER BY 1;",
     {{"7"}, {"9"}, {"12"}, {"104"}, {"109"}, {"201"}, {"203"}, {"NULL"}, {"NULL"}, {"NULL"}}},
    {"SELECT count(*) FROM " + scan + " WHERE _row_id > 101;", {{"10"}}},
    {"SELECT count FROM " + scan + " WHERE _last_updated_sequence_number = 2 ORDER BY 1;",
     {{"6"}, {"8"}, {"10"}}}};
  for (auto const& [query, expected] : reads) {
    expect_iceberg_rows(query, gpu_route::gpu, expected);
  }
  // Under a live deletion vector: this table's one data file has no first row id.
  auto const unassigned = pinned_scan(
    (get_project_root() / "test/cpp/integration/data/iceberg_v3_deletion_vector").string());
  expect_iceberg_rows(
    "SELECT count(*), count(_row_id), count(_last_updated_sequence_number) FROM " + unassigned +
      ";",
    gpu_route::gpu,
    {{"3", "0", "0"}});
  // With a first row id, 100 here, the rows a vector leaves keep the row ids of their positions
  // in the file: numbering the rows that are left reads 100, 101, 102.
  expect_iceberg_rows("SELECT _row_id, count FROM " +
                        pinned_scan(sequence_lineage_fixture("vector_partition_same")) +
                        " ORDER BY 1;",
                      gpu_route::gpu,
                      {{"100", "1"}, {"102", "3"}, {"104", "5"}});
  // A query that needs no column scans the extension's empty column, not the row-id column.
  expect_iceberg_rows("SELECT 1 FROM " + scan + " LIMIT 1;", gpu_route::gpu, {{"1"}});
  CHECK(declines(reason::iceberg_row_lineage) == unproved);

  // a.parquet listed by two manifests, with first row ids 100 and 300: a lineage kept by path
  // cannot serve both entries. A scan that reads lineage declines at plan time, and one that
  // does not runs on the GPU.
  auto const twice = pinned_scan(sequence_lineage_fixture("row_lineage_twice"));
  expect_iceberg_rows(
    "SELECT _row_id FROM " + twice + " ORDER BY 1;",
    gpu_route::plan_fallback,
    {{"100"}, {"101"}, {"102"}, {"103"}, {"104"}, {"300"}, {"301"}, {"302"}, {"303"}, {"304"}});
  CHECK(declines(reason::iceberg_row_lineage) == unproved + 1);
  expect_iceberg_rows("SELECT count(*) FROM " + twice + ";", gpu_route::gpu, {{"10"}});
  CHECK(declines(reason::iceberg_row_lineage) == unproved + 1);

  // What the extension attached to each bound file decides the plan-time verdict.
  using properties = std::vector<std::pair<std::string, duckdb::Value>>;
  auto const big   = [](int64_t value) { return duckdb::Value::BIGINT(value); };
  auto const bound = [](std::vector<std::pair<std::string, properties>> const& files) {
    duckdb::vector<duckdb::OpenFileInfo> list;
    for (auto const& [path, options] : files) {
      duckdb::OpenFileInfo file(path);
      file.extended_info = duckdb::make_shared_ptr<duckdb::ExtendedOpenFileInfo>();
      for (auto const& [key, value] : options)
        file.extended_info->options.emplace(key, value);
      list.push_back(std::move(file));
    }
    duckdb::MultiFileBindData bind;
    bind.file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(std::move(list));
    return sirius::planner::bound_file_row_lineage(&bind);
  };
  properties const committed{
    {"row_lineage_mode", big(0)}, {"first_row_id", big(40)}, {"sequence_number", big(3)}};
  auto const proved =
    bound({{"a", committed}, {"b", {{"row_lineage_mode", big(0)}}}, {"a", committed}});
  REQUIRE(proved.size() == 2);
  CHECK(proved.at("a") == sirius::op::scan::file_row_lineage{40, 3});
  CHECK_FALSE(proved.at("b").has_value());
  std::vector<std::pair<std::vector<std::pair<std::string, properties>>, std::string>> const
    refused{
      {{{"a", {{"first_row_id", big(40)}, {"sequence_number", big(3)}}}},
       "does not read committed row lineage"},
      {{{"a", {{"row_lineage_mode", big(1)}, {"first_row_id", big(40)}}}},
       "does not read committed row lineage"},
      {{{"a", {{"row_lineage_mode", big(0)}, {"first_row_id", big(-1)}}}},
       "not a non-negative integer"},
      {{{"a", {{"row_lineage_mode", big(0)}, {"first_row_id", duckdb::Value("40")}}}},
       "not a non-negative integer"},
      {{{"a", {{"row_lineage_mode", big(0)}, {"first_row_id", big(40)}}}},
       "no data sequence number"},
      {{{"a", committed},
        {"a",
         {{"row_lineage_mode", big(0)}, {"first_row_id", big(41)}, {"sequence_number", big(3)}}}},
       "two row lineages"}};
  for (auto const& [files, why] : refused) {
    CAPTURE(why);
    REQUIRE_THROWS_WITH(bound(files), Catch::Matchers::ContainsSubstring(why));
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - a position delete applies in its partition and to the "
                 "data file it names",
                 "[integration][gpu_execution][iceberg]")
{
  using reason        = sirius::op::scan::verdict_reason;
  using names         = std::unordered_set<std::string>;
  using entries       = std::vector<sirius::op::scan::iceberg_delete_inventory::entry>;
  auto const stats    = [&] { return sirius::test::get_transparent_execution_stats(*con); };
  auto const declines = [&](reason why) {
    return stats().semantic_declines[static_cast<std::size_t>(why)];
  };
  auto const counts = [&](std::string const& table, std::string const& where = "") {
    return "SELECT count FROM " + pinned_scan(table) + where + " ORDER BY count;";
  };
  auto const discover = [&](std::string const& path, std::function<void(entries&)> const& change) {
    auto inventory =
      sirius::op::scan::read_delete_inventory(*con->context, path, fixture_snapshot(path));
    REQUIRE(inventory.inventory);
    change(inventory.inventory->entries);
    return sirius::op::scan::discover_from_manifests(
      *con->context, path, std::move(*inventory.inventory));
  };
  auto const listed = [](entries& all, std::string_view content, std::string_view file) -> auto& {
    return *std::find_if(all.begin(), all.end(), [&](auto const& entry) {
      return entry.content == content && entry.file_path.ends_with(file);
    });
  };

  // A delete stored under fruit=q names rows of q.parquet, of x.parquet in fruit=x and of
  // r.parquet in a spec that does not partition: it applies to q.parquet alone. A delete of
  // the spec that does not partition applies to the row of r.parquet, a file of that spec, it
  // names. By sequence number alone counts 7, 9 and 13 are lost too.
  auto const table = sequence_lineage_fixture("position_partition");
  require_delete_files(table, 2);
  auto before = stats();
  expect_iceberg_rows(counts(table),
                      gpu_route::gpu,
                      {{"2"},
                       {"3"},
                       {"4"},
                       {"5"},
                       {"6"},
                       {"7"},
                       {"8"},
                       {"9"},
                       {"10"},
                       {"11"},
                       {"12"},
                       {"13"},
                       {"14"}});
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 2);
  // Each delete manifest is read for the tuples its deletes are stored under, and the data
  // manifest of the spec that has such a tuple for those of its files. The other data manifest
  // is not: its spec, which the manifest list names, is the partition.
  CHECK(stats().iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads + 3);

  // q.parquet and r.parquet each share a partition with a delete; x.parquet shares none.
  auto const stored = discover(table, [](entries&) {});
  REQUIRE(stored.position_order);
  CHECK(stored.position_order->delete_partitions == std::vector<uint32_t>{1, 2});
  std::vector<uint32_t> of_data_files;
  for (auto const& file : stored.position_order->data_files)
    of_data_files.push_back(file.second);
  std::sort(of_data_files.begin(), of_data_files.end());
  CHECK(of_data_files == std::vector<uint32_t>{0, 1, 2});

  // What the manifests and the inventory say must agree before a partition is compared: a
  // data file one of them misses would read as a file of another partition.
  auto const stored_in = [&](std::string const& other) {
    // The first delete as an entry of table `other`, whose delete manifest is then read.
    return [&, at = sequence_lineage_fixture(other)](entries& all) {
      auto& moved         = listed(all, "POSITION_DELETES", "/pos-delete.parquet");
      moved.manifest_path = at + "/metadata/deletes.avro";
      moved.file_path     = at + "/data/pos-delete.parquet";
    };
  };
  std::vector<std::pair<std::function<void(entries&)>, std::string>> const refused{
    {[&](entries& all) { listed(all, "POSITION_DELETES", "/pos-delete.parquet").file_path += "x"; },
     "as live, which the inventory lists there"},
    {stored_in("partition_types"), "the manifest list names no partition spec for manifest"},
    {[&](entries& all) { all.erase(all.begin() + (&listed(all, "DATA", "/x.parquet") - &all[0])); },
     "as live, which the inventory does not list there"},
    {[&](entries& all) {
       auto more = listed(all, "DATA", "/x.parquet");
       more.file_path += "x";
       all.push_back(std::move(more));
     },
     "which does not list it as live"},
    {[&](entries& all) { all.push_back(listed(all, "DATA", "/x.parquet")); },
     "twice, so which entry a delete stored under a partition applies to is unknown"}};
  for (auto const& [change, why] : refused) {
    CAPTURE(why);
    REQUIRE_THROWS_WITH(discover(table, change), Catch::Matchers::ContainsSubstring(why));
  }
  // Nor is a data file two manifests list in two partitions given the deletes of either.
  REQUIRE_THROWS_WITH(
    discover(sequence_lineage_fixture("position_other_spec"),
             [&](entries& all) {
               auto twin = listed(all, "DATA", "/d.parquet");
               twin.manifest_path =
                 listed(all, "POSITION_DELETES", "/pos-delete.parquet").manifest_path;
               all.push_back(std::move(twin));
             }),
    Catch::Matchers::ContainsSubstring("is listed in two partitions"));
  // Nor are tuples two data manifests of one spec name different fields in, though one query
  // reads both.
  REQUIRE_THROWS_WITH(discover(sequence_lineage_fixture("partition_names"), [](entries&) {}),
                      Catch::Matchers::ContainsSubstring("differ in type"));

  // A data manifest as format version 1 writes it names no spec in its header. The manifest
  // list does, so the delete of row 1 applies; reading the header declines the scan. It is read
  // with a manifest of the spec as format version 2 writes it, whose file is in weight 8: the
  // delete of its row 2 does not apply, and a read that took its rows for the other's would.
  auto const weighed_rows = std::vector<std::vector<std::string>>{
    {"1"}, {"3"}, {"4"}, {"5"}, {"6"}, {"7"}, {"8"}, {"9"}, {"10"}};
  expect_iceberg_rows(
    counts(sequence_lineage_fixture("partition_v1_manifest")), gpu_route::gpu, weighed_rows);

  // The manifest list is read after the entries. One that does not list a manifest the entries
  // name is of a table that replaced this one between the two reads: the plan declines.
  {
    auto const unconfirmed = declines(reason::evidence_missing);
    REQUIRE_FALSE(con->Query("SET sirius_test_inject_iceberg_discovery='replaced'")->HasError());
    expect_iceberg_rows(counts(sequence_lineage_fixture("partition_v1_manifest")),
                        gpu_route::plan_fallback,
                        weighed_rows);
    REQUIRE_FALSE(con->Query("SET sirius_test_inject_iceberg_discovery=''")->HasError());
    CHECK(declines(reason::evidence_missing) == unconfirmed + 1);
  }

  // A manifest is opened by its name. m[1].avro and d[1].avro are the table's manifests, and as
  // patterns they match m1.avro and d1.avro, which store the same files under other
  // partitions: read from either, the delete is of another partition and no row is removed.
  expect_iceberg_rows(
    counts(sequence_lineage_fixture("position_pattern")), gpu_route::gpu, {{"1"}, {"3"}, {"5"}});
  // So are the manifests an equality delete is planned from, m[1].avro and e[1].avro: read from
  // m1.avro or e1.avro, the delete of counts 2 and 4 is of another partition than q.parquet.
  expect_iceberg_rows(
    counts(sequence_lineage_fixture("equality_pattern")), gpu_route::gpu, {{"1"}, {"3"}, {"5"}});

  // A column is promoted without a change of value: an int to a long, a float to a double.
  // The data manifest wrote the weight before that and the delete manifest after, and the two
  // are one value. Compared by their types the scan declines.
  for (auto const* promoted : {"partition_types", "partition_float"})
    expect_iceberg_rows(
      counts(sequence_lineage_fixture(promoted)), gpu_route::gpu, {{"1"}, {"3"}, {"4"}, {"5"}});
  // So is a decimal promoted to more digits. A delete written before that stays listed once
  // its data file is written again: under fewer digits it is of the file's partition all the
  // same, and it is older than the file, so no row is removed. Compared by their types the
  // scan declines, which fails the statement where there is no CPU to fall back to.
  auto const rewritten = sequence_lineage_fixture("partition_decimal_rewritten");
  expect_iceberg_rows(counts(rewritten), gpu_route::gpu, {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}});
  auto const widened = discover(rewritten, [](entries&) {});
  REQUIRE(widened.position_order);
  CHECK(widened.position_order->delete_partitions == std::vector<uint32_t>{1});
  REQUIRE(widened.position_order->data_files.size() == 1);
  CHECK(widened.position_order->data_files.begin()->second == 1);
  // Where the data file is the one from before the promotion, the scan does not read it. The
  // tuples compare all the same and decline nothing: the file is refused where it is opened,
  // which a query that reads no such file does not come to.
  expect_iceberg_schema_refusal(
    counts(sequence_lineage_fixture("partition_decimal")),
    reason::iceberg_schema_promoted_type,
    "stores weight#3 as DECIMAL(9,2) while the table declares DECIMAL(12,2)",
    {{"1"}, {"3"}, {"4"}, {"5"}});

  // So is the manifest that is asked whether a data file has partition values. f.parquet has
  // no `count`, which is the 42 that m[1].avro stores it under; m1.avro lists it under a spec
  // that does not partition, and read from that one `count` is NULL on the GPU.
  expect_iceberg_schema_refusal("SELECT fruit, count FROM " +
                                  pinned_scan(sequence_lineage_fixture("missing_pattern")) +
                                  " ORDER BY fruit;",
                                reason::iceberg_schema_missing_field,
                                "does not carry the table's current schema (no match for count#2)",
                                {{"apple", "42"}, {"banana", "42"}, {"cherry", "42"}});

  // A `day` partition is written as a date or as the number of days since 1970-01-01, and the
  // two are one value. The data manifest writes dates and the delete manifest ints: the delete
  // applies to the file of its day and not to the file of the next. Compared by their types
  // the scan declines, and with every day equal row 8 is removed too.
  auto const day_rows =
    std::vector<std::vector<std::string>>{{"1"}, {"3"}, {"5"}, {"6"}, {"7"}, {"8"}, {"9"}, {"10"}};
  expect_iceberg_rows(counts(sequence_lineage_fixture("partition_day")), gpu_route::gpu, day_rows);
  // Two data manifests of the spec write the day one way each, and so do two delete manifests.
  // DuckDB reads neither pair in one query, so each manifest is read by a query of its own.
  expect_iceberg_rows(
    counts(sequence_lineage_fixture("partition_day_mixed")), gpu_route::gpu, day_rows);
  // An equality delete is planned from tuples compared the same way. The delete of counts 2, 4
  // and 8 is stored under day 19723 as an int, and the data files under dates: it removes 2
  // and 4 from the file of its day and leaves 8 in the next day's. Compared by their types
  // the scan declines.
  expect_iceberg_rows(counts(sequence_lineage_fixture("equality_day")), gpu_route::gpu, day_rows);

  // Where the extension this build loads departs from the specification, the GPU returns the
  // specification's rows and DuckDB its own.
  using table_rows         = std::vector<std::vector<std::string>>;
  auto const unlike_duckdb = [&](char const* name, table_rows const& rows, table_rows const& its) {
    auto const query = counts(sequence_lineage_fixture(name));
    INFO("query: " << query);
    auto const start = stats();
    auto on_gpu      = con->Query(query);
    REQUIRE_FALSE(on_gpu->HasError());
    require_route(start, stats(), gpu_route::gpu);
    CHECK(collect_rows(*on_gpu) == rows);
    con->Query("SET gpu_execution = false;");
    auto on_cpu = con->Query(query);
    con->Query("SET gpu_execution = true;");
    REQUIRE_FALSE(on_cpu->HasError());
    CHECK(collect_rows(*on_cpu) == its);
  };
  table_rows const all{{"1"}, {"2"}, {"3"}, {"4"}, {"5"}};
  // A spec that does not partition is one partition: its delete does not apply to a data file
  // of another spec. DuckDB's reader applies it across specs, which leaves rows 1, 3 and 5.
  unlike_duckdb("position_other_spec", all, {{"1"}, {"3"}, {"5"}});

  // Floating-point partition values compare by their bits. A delete stored under 0.0 applies to
  // the data file stored under 0.0. One stored under -0.0 does not; the extension compares the
  // values and applies it.
  expect_iceberg_rows(counts(sequence_lineage_fixture("partition_zero")),
                      gpu_route::gpu,
                      {{"1"}, {"3"}, {"4"}, {"5"}});
  unlike_duckdb("partition_zeros", all, {{"1"}, {"3"}, {"4"}, {"5"}});

  // A deletion vector is compared the same way: stored under another partition than the data
  // file it names it is not loaded, and under the same one it removes rows 1 and 3.
  auto const vector = sequence_lineage_fixture("vector_partition");
  require_delete_files(vector, 1);
  before = stats();
  expect_iceberg_rows(counts(vector), gpu_route::gpu, {{"1"}, {"2"}, {"3"}, {"4"}, {"5"}});
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  CHECK(stats().iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads + 2);
  before = stats();
  expect_iceberg_rows(counts(sequence_lineage_fixture("vector_partition_same")),
                      gpu_route::gpu,
                      {{"1"}, {"3"}, {"5"}});
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 1);

  // The delete names the older a.parquet. The newer file has a.parquet's full path as a
  // suffix but cannot affect the delete's sequence check or receive its positions.
  std::vector<std::vector<std::string>> const second{{"101"}, {"102"}, {"103"}, {"104"}, {"105"}};
  auto both = second;
  both.insert(both.end(), {{"1"}, {"3"}, {"5"}});
  auto const suffix = sequence_lineage_fixture("position_suffix");
  require_delete_files(suffix, 1);
  before = stats();
  expect_iceberg_rows(counts(suffix), gpu_route::gpu, both);
  CHECK(stats().iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads + 1);
  expect_iceberg_rows(counts(suffix, " WHERE count > 100"), gpu_route::gpu, second);
  // The two files are the ones the scan is told apart.
  auto const a = suffix + "/data/a.parquet";
  CHECK(discover(suffix, [](entries&) {}).exact_data_files == names{a, suffix + "/nested/" + a});

  // A deletion vector names its data file the same way.
  auto const vectors = sequence_lineage_fixture("vector_suffix");
  require_delete_files(vectors, 1);
  expect_iceberg_rows(counts(vectors), gpu_route::gpu, both);

  // Only the second file is read: the vector of the first is not kept for the scan, so the
  // statement has no vector to resolve a credential or a backend for, or to admit.
  {
    preparation_test_state observed(
      sirius::test::get_registered_sirius_context(*con)->physical_counters());
    expect_iceberg_rows(counts(vectors, " WHERE count > 100"), gpu_route::gpu, second);
    REQUIRE(observed.admissions.size() == 1);
    CHECK(observed.admissions.front().route_reason == "no_deferred_dv_work");
  }

  // The same files named as `file:` URIs, with a vector that is read when the scan runs. The
  // second name holds "//", which the path a `file:` URI names does not, so neither path ends
  // in the other and the scan is told of no files to keep apart. A match that only cuts
  // "file://" off fits the vector's name to the second file all the same: a scan of that file
  // alone keeps the vector and loses rows 102 and 104, and a scan of both files finds two for
  // the one name and leaves the GPU.
  auto const uris = sequence_lineage_fixture("vector_suffix_uri");
  for (auto const& [where, rows, reason] :
       {std::tuple{" WHERE count > 100", second, "no_deferred_dv_work"},
        std::tuple{"", both, "deferred"}}) {
    preparation_test_state observed(
      sirius::test::get_registered_sirius_context(*con)->physical_counters(), true);
    expect_iceberg_rows(counts(uris, where), gpu_route::gpu, rows);
    REQUIRE(observed.admissions.size() == 1);
    CHECK(observed.admissions.front().route_reason == reason);
  }

  // The same deletes once a.parquet is no data file of the table, as after a rewrite that left
  // them behind. A name that is no data file of the snapshot names nothing, whatever path it
  // fits by suffix: the vector is dropped, and of the delete file only the row it names in
  // the file that is left applies. By suffix that file loses rows 1 and 3 as well.
  expect_iceberg_rows(counts(sequence_lineage_fixture("position_dangling")),
                      gpu_route::gpu,
                      {{"102"}, {"103"}, {"104"}, {"105"}});
  before = stats();
  expect_iceberg_rows(counts(sequence_lineage_fixture("vector_dangling")), gpu_route::gpu, second);
  CHECK(stats().iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);

  // A name is a data file's when it equals the path the manifest writes, as the specification
  // says and as DuckDB compares the two. Each of these deletes names its data file with
  // "file://" before that path, so it names no data file; a match that leaves the scheme out
  // removes rows 2 and 4.
  for (auto const* spelled : {"position_spelled", "vector_spelled"})
    expect_iceberg_rows(counts(sequence_lineage_fixture(spelled)), gpu_route::gpu, all);

  // A table with equality deletes alone has its data files told apart the same way: by suffix
  // the plan entry of one file fits the other too, which leaves the GPU.
  auto const equality = sequence_lineage_fixture("equality_suffix");
  auto kept           = second;
  kept.insert(kept.end(), {{"1"}, {"3"}, {"5"}});
  expect_iceberg_rows(counts(equality), gpu_route::gpu, kept);
  expect_iceberg_rows(counts(equality, " WHERE count > 100"), gpu_route::gpu, second);
}

//===----------------------------------------------------------------------===//
// Schema evolution, snapshot selection, and sequence numbers.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Schema evolution: CPU-only on purpose. Read this before "fixing" it to run on the GPU.
//
// File 1 holds {fruit, count}; a later snapshot added `color`, so file 2 holds
// {fruit, count, color} and file 1's rows must read back with color NULL. DuckDB's reader does
// that; the GPU scan cannot synthesize a column absent from a data file, so it accepts the plan
// and then throws "Projected column 'color' not found in parquet file" at execute time.
//
// That is a RUNTIME fallback, and running one here would poison the whole suite. Any GPU query
// issued after a runtime fallback deadlocks in that connection — a pre-existing engine bug with
// nothing to do with iceberg. It reproduces in two statements and no iceberg at all:
//
//   SELECT * FROM read_parquet([file_without_color, file_with_color], union_by_name=true);
//   SELECT count(*) FROM read_parquet('nation.parquet');   -- hangs forever
//
// The engine's six runtime-fallback tests miss it because their fault injector
// (sirius_test_inject_transparent_gpu_error) throws one line BEFORE sirius_execute_query, so no
// pipeline or task is ever built and there is no dirty state to leave behind.
//
// So this case asserts what is actually dependable today: DuckDB returns the right rows for a
// schema-evolved iceberg table. It deliberately does NOT exercise the GPU path, because that
// path's observable behaviour right now is "correct answer, then a dead session" — not something
// worth pinning a test to.
//
// When the engine deadlock is fixed, run this through expect_iceberg_rows with
// gpu_route::runtime_fallback. When the GPU learns to inject typed NULLs for missing columns
// (the MISSING entry kind in scan_plan), it becomes gpu_route::gpu.
//===----------------------------------------------------------------------===//

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - schema evolution added column",
                 "[integration][gpu_execution][iceberg]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_schema_evolution").string();
  REQUIRE(delete_file_count(path) == 0);  // append-only — deletes are not what this covers

  auto const before = sirius::test::get_transparent_execution_stats(*con);
  con->Query("SET gpu_execution = false;");
  auto result = con->Query("SELECT * FROM iceberg_scan('" + path + "') ORDER BY count;");
  con->Query("SET gpu_execution = true;");
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("iceberg_scan error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());

  // No rebind, no fallback, no GPU execution: proves this really stayed off the GPU path, and
  // therefore that no runtime fallback happened to poison the cases that follow.
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 0, 0, 0);

  std::vector<std::vector<std::string>> expected{{"apple", "1", "NULL"},
                                                 {"banana", "2", "NULL"},
                                                 {"cherry", "3", "NULL"},
                                                 {"date", "4", "brown"},
                                                 {"elderberry", "5", "purple"}};
  std::sort(expected.begin(), expected.end());
  REQUIRE(collect_rows(*result) == expected);

  // Evolution is intentionally executed through DuckDB while the GPU reader
  // lacks the missing-column materialization needed for this shape. The same
  // connection must remain usable by the next GPU query.
  auto recovery_before = sirius::test::get_transparent_execution_stats(*con);
  auto recovery        = con->Query("SELECT count(*) FROM " + pinned_scan(v1_path) + ";");
  REQUIRE(recovery);
  REQUIRE_FALSE(recovery->HasError());
  require_route(
    recovery_before, sirius::test::get_transparent_execution_stats(*con), gpu_route::gpu);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - field IDs materialize missing defaults",
                 "[integration][gpu_execution][iceberg][schema_evolution]")
{
  REQUIRE(delete_file_count(evolved_fields_path) == 1);
  expect_iceberg_rows(
    "SELECT * FROM " + pinned_scan(evolved_fields_path) + " ORDER BY count;",
    gpu_route::gpu,
    {{"1.5", "1", "NULL", "7"}, {"NULL", "3", "NULL", "7"}, {"5.5", "5", "NULL", "7"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - mapped virtual rows preserve deletion positions",
                 "[integration][gpu_execution][iceberg][schema_evolution][virtual_columns]")
{
  bool const filtered = GENERATE(false, true);
  auto query          = "SELECT count, score, fruit, added, file_row_number FROM " +
               pinned_scan(evolved_fields_path) + (filtered ? " WHERE count >= 3" : "") +
               " ORDER BY count;";
  std::vector<std::vector<std::string>> expected{{"1", "1.5", "NULL", "7", "0"},
                                                 {"3", "NULL", "NULL", "7", "2"},
                                                 {"5", "5.5", "NULL", "7", "4"}};
  if (filtered) expected.erase(expected.begin());
  expect_iceberg_rows(query, gpu_route::gpu, std::move(expected));
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - evolution preserves count and NULL predicates",
                 "[integration][gpu_execution][iceberg][schema_evolution]")
{
  REQUIRE(delete_file_count(evolved_fields_path) == 1);
  expect_iceberg_rows(
    "SELECT count(*) FROM " + pinned_scan(evolved_fields_path) + ";", gpu_route::gpu, {{"3"}});
  // Mapping runs before predicates, so NULL tests observe the logical field-ID layout rather
  // than the physical projection of each evolved file.
  expect_iceberg_rows(
    "SELECT count(*) FROM " + pinned_scan(evolved_fields_path) + " WHERE score IS NULL;",
    gpu_route::gpu,
    {{"1"}});
  expect_iceberg_rows("SELECT count(*) FROM " + pinned_scan(evolved_fields_path) +
                        " WHERE score IS NOT NULL AND count IS NOT NULL;",
                      gpu_route::gpu,
                      {{"2"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - unrequested nested fields preserve flat evolution",
                 "[integration][gpu_execution][iceberg][schema_evolution][nested]")
{
  // The physical files stay flat. Add an optional nested field to the current
  // binding, before, between or after the scalar fields that need ID mapping.
  auto const nested_type = GENERATE(
    std::string{
      R"({"type":"struct","fields":[{"id":7,"name":"x","required":false,"type":"int"}]})"},
    std::string{R"({"type":"list","element-id":7,"element-required":false,"element":"int"})"},
    std::string{
      R"({"type":"map","key-id":7,"key":"string","value-id":8,"value-required":false,"value":"int"})"});
  auto const position = GENERATE(0, 2, 4);
  CAPTURE(nested_type, position);
  sirius::test::scratch_dir scratch{"iceberg_nested_evolution"};
  auto const metadata_dir = scratch.path() / "metadata";
  fs::create_directories(metadata_dir);
  fs::copy_file(fs::path(evolved_fields_path) / "metadata/version-hint.text",
                metadata_dir / "version-hint.text");

  using namespace duckdb_yyjson;
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> original(
    yyjson_read_file(
      (fs::path(evolved_fields_path) / "metadata/v1.metadata.json").c_str(), 0, nullptr, nullptr),
    yyjson_doc_free);
  REQUIRE(original);
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> metadata(
    yyjson_doc_mut_copy(original.get(), nullptr), yyjson_mut_doc_free);
  REQUIRE(metadata);
  auto const field_json = R"({"id":6,"name":"nested","required":false,"type":)" + nested_type + "}";
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> field(
    yyjson_read(field_json.data(), field_json.size(), 0), yyjson_doc_free);
  REQUIRE(field);
  auto* root   = yyjson_mut_doc_get_root(metadata.get());
  auto* schema = yyjson_mut_arr_get(yyjson_mut_obj_get(root, "schemas"), 0);
  auto* fields = yyjson_mut_obj_get(schema, "fields");
  REQUIRE(yyjson_mut_arr_insert(
    fields, yyjson_val_mut_copy(metadata.get(), yyjson_doc_get_root(field.get())), position));
  REQUIRE(yyjson_mut_obj_put(
    root, yyjson_mut_str(metadata.get(), "last-column-id"), yyjson_mut_int(metadata.get(), 8)));
  REQUIRE(yyjson_mut_write_file(
    (metadata_dir / "v1.metadata.json").c_str(), metadata.get(), 0, nullptr, nullptr));

  auto const scan = pinned_scan(scratch.path().string());
  // Reorder the output and read scalar slots after the nested field. The rows
  // exercise promotion, renaming, missing defaults and positional deletes.
  auto const query =
    "SELECT added, count, score, fruit FROM " + scan + " WHERE count >= 3 ORDER BY count";
  auto const expected =
    std::vector<std::vector<std::string>>{{"7", "3", "NULL", "NULL"}, {"7", "5", "5.5", "NULL"}};
  expect_iceberg_rows(query, gpu_route::gpu, expected);

  // Keeping a placeholder must not admit nested materialization to the flat mapper.
  {
    sirius::test::scoped_recording_log_sink logs;
    expect_iceberg_rows("SELECT nested, count FROM " + scan + " ORDER BY count",
                        gpu_route::runtime_fallback,
                        {{"NULL", "1"}, {"NULL", "3"}, {"NULL", "5"}});
    bool refused = false;
    for (auto const& record : logs.records())
      if (record.message.find("adapter field mapping does not support a required nested field") !=
          std::string::npos)
        refused = true;
    CHECK(refused);
  }
  expect_iceberg_rows(query, gpu_route::gpu, expected);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - snapshot-aware deletes",
                 "[integration][gpu_execution][iceberg]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_snapshot_deletes").string();

  // The current snapshot carries a delete file, and the GPU path applies it itself — the route
  // assertion is what distinguishes that from quietly handing the table back to DuckDB, since
  // both return the same three rows.
  auto const dump =
    sirius::test::convert_query_to_dump(*con, "SELECT sum(count) FROM " + pinned_scan(path));
  INFO(dump);
  CHECK(dump.find("selector_evidence=") != std::string::npos);
  CHECK(dump.find("snapshot_from_id") != std::string::npos);
  auto const selector =
    sirius::op::scan::canonical_value_text(duckdb::Value::UBIGINT(current_snapshot_id(path)));
  CHECK(dump.find(duckdb::Blob::ToString(duckdb::string_t(selector))) != std::string::npos);
  CHECK(std::all_of(
    dump.begin(), dump.end(), [](unsigned char c) { return c == '\n' || (c >= 32 && c <= 126); }));
  require_delete_files(path, 1);
  expect_iceberg_rows("SELECT * FROM " + pinned_scan(path) + " ORDER BY count;",
                      kPositionalDeleteRoute,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});

  // Snapshot 1 predates the delete: all 5 rows, and — the point of this case — the gate must
  // probe the SAME snapshot the scan reads, so this one runs on the GPU. A gate that ignored
  // snapshot_from_id would see the table's delete file and needlessly decline.
  auto const snap1_args = ", snapshot_from_id = 9400000000000001";
  REQUIRE(delete_file_count(path, snap1_args) == 0);
  expect_iceberg_rows(
    "SELECT * FROM iceberg_scan('" + path + "'" + snap1_args + ") ORDER BY count;",
    gpu_route::gpu,
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg manifest queries remain invisible with global GPU execution enabled",
                 "[integration][gpu_execution][iceberg][transparent][read_view]")
{
  REQUIRE_FALSE(con->Query("SET SESSION gpu_execution=false")->HasError());
  // A new connection observes the global value, independently of the outer session override.
  duckdb::Connection probe(*con->context->db);
  auto previous = probe.Query("SELECT current_setting('gpu_execution')");
  REQUIRE_FALSE(previous->HasError());
  struct global_reset {
    duckdb::Connection& con;
    bool previous;
    ~global_reset()
    {
      con.Query(std::string("SET GLOBAL gpu_execution=") + (previous ? "true" : "false"));
    }
  } reset{*con, previous->Collection().GetValue(0, 0).GetValue<bool>()};
  REQUIRE_FALSE(con->Query("SET GLOBAL gpu_execution=true")->HasError());
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::scoped_recording_log_sink logs;
  {
    sirius::op::scan::iceberg_metadata_connection internal(*con->context);
    auto enabled = internal.Query("SELECT current_setting('gpu_execution')");
    REQUIRE_FALSE(enabled->HasError());
    REQUIRE(enabled->Collection().GetValue(0, 0).GetValue<bool>());
  }
  // Deletion vectors also require an Avro manifest query during discovery.
  for (auto const* dataset : {"iceberg_snapshot_deletes", "iceberg_v3_deletion_vector"}) {
    auto const table = (get_project_root() / "test/cpp/integration/data" / dataset).string();
    CAPTURE(table);
    auto inventory =
      sirius::op::scan::read_delete_inventory(*con->context, table, fixture_snapshot(table));
    REQUIRE(inventory.inventory);
    auto discovery = sirius::op::scan::discover_from_manifests(
      *con->context, table, std::move(*inventory.inventory));
    REQUIRE(discovery.positional_delete_files.size() + discovery.deletion_vector_entries.size() ==
            1);
  }
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::require_transparent_execution_delta(before, after, 0, 0, 0);
  CHECK(after.provider_internal_skips == before.provider_internal_skips);
  CHECK(after.hidden_catalog_skips == before.hidden_catalog_skips);
  CHECK(after.classification_failures == before.classification_failures);
  CHECK(after.read_view_mismatches == before.read_view_mismatches);
  CHECK(after.execution_rebuilds == before.execution_rebuilds);
  CHECK(after.lease_held_at_replay == before.lease_held_at_replay);
  for (auto const& record : logs.records()) {
    CHECK(record.message.find("declin") == std::string::npos);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg selector evidence is required without a hook original",
                 "[integration][gpu_execution][iceberg][transparent][read_view]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_snapshot_deletes").string();
  // Appends to Sirius's load-time mask and restores it; a RESET would clear the mask for every
  // later test on the shared database.
  sirius::test::disabled_optimizers_guard no_hook{*con, "extension"};
  expect_iceberg_rows("SELECT * FROM " + pinned_scan(path) + " ORDER BY count;",
                      gpu_route::plan_fallback,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg selector proof failure obeys fallback-off eligibility",
                 "[integration][gpu_execution][iceberg][transparent][read_view]")
{
  auto path  = (get_project_root() / "test/cpp/integration/data/iceberg_snapshot_deletes").string();
  auto query = "SELECT * FROM " + pinned_scan(path) + " ORDER BY count";
  sirius::test::disabled_optimizers_guard no_hook{*con, "extension"};
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback = false")->HasError());
  auto const before = sirius::test::get_transparent_execution_stats(*con);

  auto result = con->Query(query);
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(result->GetError().find("reason=selector_unproven") != std::string::npos);
  CHECK(result->GetError().find("correspondence=single") != std::string::npos);

  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.read_view_mismatches == before.read_view_mismatches + 1);
  sirius::test::require_transparent_execution_delta(before, after, 0, 0, 0);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg selector drift between binds is declined",
                 "[integration][gpu_execution][iceberg][transparent][read_view]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_snapshot_deletes").string();
  auto const current = current_snapshot_id(path);
  REQUIRE(current != 9400000000000001LL);
  REQUIRE_FALSE(con->Query("CREATE OR REPLACE SEQUENCE read_view_selector START 1")->HasError());
  auto query = "SELECT fruit, count FROM iceberg_scan('" + path +
               "', snapshot_from_id = CASE WHEN nextval('read_view_selector') % 2 = 1 THEN "
               "9400000000000001 ELSE " +
               std::to_string(current) + " END) ORDER BY count";
  for (auto const fallback : {true, false}) {
    CAPTURE(fallback);
    REQUIRE_FALSE(con->Query("DROP SEQUENCE read_view_selector")->HasError());
    REQUIRE_FALSE(con->Query("CREATE SEQUENCE read_view_selector START 1")->HasError());
    REQUIRE_FALSE(
      con->Query(std::string("SET enable_duckdb_fallback = ") + (fallback ? "true" : "false"))
        ->HasError());
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto result       = con->Query(query);
    REQUIRE(result);
    auto const after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.read_view_mismatches == before.read_view_mismatches + 1);
    sirius::test::require_transparent_execution_delta(before, after, 0, fallback ? 1 : 0, 0);
    if (fallback) {
      REQUIRE_FALSE(result->HasError());
      auto rows = collect_rows(*result);
      std::vector<std::vector<std::string>> first{
        {"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}};
      std::sort(first.begin(), first.end());
      CHECK(rows == first);
    } else {
      REQUIRE(result->HasError());
      CHECK(result->GetError().find("reason=selector_unproven") != std::string::npos);
    }
    REQUIRE_FALSE(con->Query("SET SESSION gpu_execution=false")->HasError());
    auto binds = con->Query("SELECT currval('read_view_selector')");
    REQUIRE_FALSE(binds->HasError());
    CHECK(binds->Collection().GetValue(0, 0).GetValue<int64_t>() == 2);
    REQUIRE_FALSE(con->Query("SET SESSION gpu_execution=true")->HasError());
  }
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback = true")->HasError());
  REQUIRE_FALSE(con->Query("DROP SEQUENCE read_view_selector")->HasError());
}

namespace {
fs::path prepare_switched_metadata(sirius::test::scratch_dir const& scratch, auto mutate)
{
  auto const directory = scratch.path() / "metadata";
  auto const source =
    get_project_root() / "test/cpp/integration/data/iceberg_snapshot_deletes/metadata";
  fs::create_directories(directory);
  fs::copy_file(source / "v1.metadata.json", directory / "v1.metadata.json");
  fs::copy_file(source / "version-hint.text", directory / "version-hint.text");

  using namespace duckdb_yyjson;
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> original(
    yyjson_read_file((source / "v1.metadata.json").c_str(), 0, nullptr, nullptr), yyjson_doc_free);
  REQUIRE(original);
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> metadata(
    yyjson_doc_mut_copy(original.get(), nullptr), yyjson_mut_doc_free);
  REQUIRE(metadata);
  auto* root      = yyjson_mut_doc_get_root(metadata.get());
  auto* snapshots = yyjson_mut_obj_get(root, "snapshots");
  REQUIRE(yyjson_mut_arr_size(snapshots) == 2);
  auto* first   = yyjson_mut_arr_get(snapshots, 0);
  auto* current = yyjson_mut_arr_get(snapshots, 1);
  REQUIRE(yyjson_mut_get_sint(yyjson_mut_obj_get(current, "snapshot-id")) ==
          yyjson_mut_get_sint(yyjson_mut_obj_get(root, "current-snapshot-id")));
  mutate(root, first, current);
  REQUIRE(yyjson_mut_write_file(
    (directory / "v2.metadata.json").c_str(), metadata.get(), 0, nullptr, nullptr));
  return directory;
}

// Publish v2 after the specified bind on this connection. Zero keeps the original metadata.
auto query_with_metadata_switch(duckdb::Connection& connection,
                                std::string const& query,
                                fs::path const& directory,
                                unsigned switch_after)
{
  struct hint_switch : duckdb::OptimizerExtensionInfo {
    std::atomic<duckdb::ClientContext*> target{nullptr};
    fs::path hint;
    unsigned switch_after = 0;
    unsigned binds        = 0;
  };
  auto state          = duckdb::make_shared_ptr<hint_switch>();
  state->switch_after = switch_after;
  state->target       = connection.context.get();
  state->hint         = directory / "version-hint.text";
  auto reset          = reset_after_test(state->target);
  duckdb::OptimizerExtension observer;
  observer.optimizer_info    = state;
  observer.optimize_function = [](duckdb::OptimizerExtensionInput& input,
                                  duckdb::unique_ptr<duckdb::LogicalOperator>&) {
    auto& state = static_cast<hint_switch&>(*input.info);
    if (state.target.load() != &input.context || ++state.binds != state.switch_after) return;
    std::ofstream hint(state.hint);
    hint << "2";
    hint.close();
    REQUIRE(hint.good());
  };
  duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*connection.context),
                                       std::move(observer));
  auto result = connection.Query(query);
  return std::pair{std::move(result), state->binds};
}
}  // namespace

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg snapshot_from_id alone cannot prove the bound table identity",
                 "[integration][iceberg][transparent][read_view][iceberg_bind_info]")
{
  // The initial metadata predates the first snapshot. Keep the real connector and bind callback.
  auto const empty =
    conf_append_only_path + "/metadata/00000-84ccc447-7c79-4d03-b523-5762dca8f0eb.metadata.json";
  sirius::test::scoped_sirius_setting cpu{*con, "gpu_execution", false};
  REQUIRE_FALSE(con->Query("PRAGMA disable_optimizer")->HasError());
  con->BeginTransaction();
  absl::Cleanup rollback = [&] { con->Rollback(); };
  auto plan =
    con->ExtractPlan("SELECT id FROM iceberg_scan(" + sirius::test::sql_literal(empty) + ")");
  auto* node = plan.get();
  while (node->type != duckdb::LogicalOperatorType::LOGICAL_GET) {
    REQUIRE_FALSE(node->children.empty());
    node = node->children.front().get();
  }
  auto& get = node->Cast<duckdb::LogicalGet>();
  REQUIRE(sirius::planner::lookup_connector(get, *con->context));
  REQUIRE_FALSE(
    sirius::op::scan::capture_iceberg_snapshot(get.function, get.bind_data.get(), *con->context));

  get.named_parameters["snapshot_from_id"] = duckdb::Value::UBIGINT(42);
  auto const view = sirius::op::scan::capture_bound_read_view(get, *con->context);
  REQUIRE(view.selector_evidence_required);
  CHECK_FALSE(view.logical_selector_evidence);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg implicit snapshot drift preserves the original CPU result",
                 "[integration][iceberg][transparent][read_view][iceberg_implicit_drift]")
{
  auto const fallback   = GENERATE(true, false);
  auto const at_execute = GENERATE(false, true);
  CAPTURE(fallback, at_execute);
  sirius::test::scoped_sirius_setting rebuild{
    *con, "sirius_test_inject_pin_registry_change", at_execute};
  sirius::test::scratch_dir scratch{"iceberg_implicit_drift"};
  // Only the default selection changes. Snapshot 1 has the same files without the deletes.
  auto const directory = prepare_switched_metadata(scratch, [](auto* root, auto* first, auto*) {
    using namespace duckdb_yyjson;
    auto const id = yyjson_mut_get_sint(yyjson_mut_obj_get(first, "snapshot-id"));
    auto* main    = yyjson_mut_obj_get(yyjson_mut_obj_get(root, "refs"), "main");
    REQUIRE(yyjson_mut_set_sint(yyjson_mut_obj_get(root, "current-snapshot-id"), id));
    REQUIRE(yyjson_mut_set_sint(yyjson_mut_obj_get(main, "snapshot-id"), id));
  });
  sirius::test::scoped_sirius_setting fallback_setting{*con, "enable_duckdb_fallback", fallback};
  auto const before = sirius::test::get_transparent_execution_stats(*con);

  auto const query =
    "SELECT fruit, count FROM iceberg_scan(" + scratch.file_literal("") + ") ORDER BY count";
  // Switch after the original bind or after the finalize replan so the rebuild sees the drift.
  auto [result, binds] = query_with_metadata_switch(*con, query, directory, at_execute ? 2 : 1);
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : "query succeeded"));
  CHECK(binds == (at_execute ? 3 : 2));
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.read_view_mismatches == before.read_view_mismatches + 1);
  CHECK(after.execution_rebuilds == before.execution_rebuilds + (at_execute ? 1 : 0));
  if (at_execute) {
    sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1, fallback ? 1 : 0);
  } else {
    sirius::test::require_transparent_execution_delta(before, after, 0, fallback ? 1 : 0, 0);
  }
  if (fallback) {
    REQUIRE_FALSE(result->HasError());
    CHECK(collect_rows(*result) == std::vector<std::vector<std::string>>{
                                     {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  } else {
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("selector_unproven") != std::string::npos);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "iceberg table replacement at the same location",
                 "[integration][iceberg][transparent][read_view][iceberg_table_replacement]")
{
  auto const fallback = GENERATE(true, false);
  auto const pinned   = GENERATE(false, true);
  // Optimizer call after which the table is replaced: 1 is the original bind, 2 the replan.
  auto const replaced_after = GENERATE(0u, 1u, 2u);
  auto const shadowed       = GENERATE(false, true);
  sirius::test::scratch_dir scratch{"iceberg_table_replacement"};
  // Keep the snapshot ID and data file, but change the UUID and omit the deletes.
  auto const directory =
    prepare_switched_metadata(scratch, [](auto* root, auto* first, auto* current) {
      using namespace duckdb_yyjson;
      REQUIRE(yyjson_mut_set_str(yyjson_mut_obj_get(root, "table-uuid"),
                                 "00000000-0000-4000-8000-0000000000ff"));
      auto const* listing = yyjson_mut_get_str(yyjson_mut_obj_get(first, "manifest-list"));
      REQUIRE(listing);
      REQUIRE(yyjson_mut_set_str(yyjson_mut_obj_get(current, "manifest-list"), listing));
    });

  CAPTURE(fallback, pinned, replaced_after, shadowed);
  // This database macro accepts the bound UUID but drops it when forwarding the call.
  if (shadowed) {
    auto created = con->Query(
      "CREATE MACRO iceberg_metadata(p, snapshot_from_id := NULL, expected_table_uuid := NULL) "
      "AS TABLE SELECT * FROM system.main.iceberg_metadata(p, "
      "snapshot_from_id := snapshot_from_id)");
    REQUIRE_FALSE(created->HasError());
  }
  absl::Cleanup drop = [&] {
    if (shadowed) con->Query("DROP MACRO TABLE iceberg_metadata");
  };
  auto const scan  = pinned ? pinned_scan(scratch.path().string())
                            : "iceberg_scan(" + scratch.file_literal("") + ")";
  auto const query = "SELECT fruit, count FROM " + scan + " ORDER BY count";
  std::vector<std::vector<std::string>> const original_rows{
    {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}};
  REQUIRE(collect_rows(*sirius::test::run_cpu_query(*con, query)) == original_rows);

  sirius::test::scoped_sirius_setting fallback_setting{*con, "enable_duckdb_fallback", fallback};
  auto const before = sirius::test::get_transparent_execution_stats(*con);

  auto [result, binds] = query_with_metadata_switch(*con, query, directory, replaced_after);
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : "query succeeded"));
  CHECK(binds == 2);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  // Replaced before the replan, the two binds disagree; after it, only the delete lookup differs.
  bool const rebind_differs = replaced_after == 1;
  CHECK(after.read_view_mismatches == before.read_view_mismatches + (rebind_differs ? 1 : 0));
  if (replaced_after == 2) check_missing_evidence(before, after);
  if (replaced_after == 0) {
    sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1);
    CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 1);
    REQUIRE_FALSE(result->HasError());
    CHECK(collect_rows(*result) == original_rows);
    return;
  }
  sirius::test::require_transparent_execution_delta(before, after, 0, fallback ? 1 : 0, 0);
  if (fallback) {
    REQUIRE_FALSE(result->HasError());
    CHECK(collect_rows(*result) == original_rows);
  } else {
    REQUIRE(result->HasError());
    CHECK(result->GetError().find(rebind_differs ? "selector_unproven" : "Table UUID mismatch") !=
          std::string::npos);
  }
  // Only a fresh bind against the replacement should see all five rows.
  expect_iceberg_rows(
    query,
    gpu_route::gpu,
    {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}, {"date", "4"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - equality delete sequence numbers",
                 "[integration][gpu_execution][iceberg]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_eq_seq_number").string();
  // seq1 = [apple/1, banana/2, cherry/3], seq2 = delete(banana), seq3 = [banana/4, date/5].
  // The re-inserted banana/4 must survive: its data sequence number is above the delete's, and
  // an implementation that matches on key alone would wrongly drop it.
  require_delete_files(path, 1);
  expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                       {{"apple", "1"}, {"cherry", "3"}, {"banana", "4"}, {"date", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "gpu_execution iceberg - deflate compressed manifests",
                 "[integration][gpu_execution][iceberg]")
{
  auto path = (get_project_root() / "test/cpp/integration/data/iceberg_deflate_manifest").string();
  REQUIRE(delete_file_count(path) == 0);
  expect_iceberg_rows("SELECT * FROM " + pinned_scan(path) + " ORDER BY count;",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
}

//===----------------------------------------------------------------------===//
// Hive-partitioned parquet scan tests
//===----------------------------------------------------------------------===//

/**
 * @brief Test fixture for hive-partitioned parquet scans via gpu_execution.
 *
 * Dataset: test/cpp/integration/data/hive_partitioned/
 *   year=2024/month=01/data.parquet  (id=1, name=alice, amount=100.5)
 *   year=2024/month=02/data.parquet  (id=2, name=bob,   amount=200.75)
 *   year=2025/month=01/data.parquet  (id=3, name=charlie, amount=300.25)
 *
 * Partition columns (year, month) are NOT in the parquet files — their
 * values come from the directory paths.
 */
class HivePartitionDataset {
 public:
  HivePartitionDataset() : scratch{"hive_count_star"}, hive_dir{scratch.path()}
  {
    auto const source_root = get_project_root() / "test/cpp/integration/data/hive_partitioned";
    auto const y2024_m01   = source_root / "year=2024/month=01/data.parquet";
    auto const y2024_m02   = source_root / "year=2024/month=02/data.parquet";
    auto const y2025_m01   = source_root / "year=2025/month=01/data.parquet";
    REQUIRE(fs::exists(y2024_m01));
    REQUIRE(fs::exists(y2024_m02));
    REQUIRE(fs::exists(y2025_m01));

    fs::create_directories(hive_dir / "h/year=2024/month=01");
    fs::create_directories(hive_dir / "h/year=2024/month=02");
    fs::create_directories(hive_dir / "h/year=2025/month=01");
    fs::create_directories(hive_dir / "flat");

    fs::copy_file(y2024_m01,
                  hive_dir / "h/year=2024/month=01/data.parquet",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(y2024_m02,
                  hive_dir / "h/year=2024/month=02/data.parquet",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(y2025_m01,
                  hive_dir / "h/year=2025/month=01/data.parquet",
                  fs::copy_options::overwrite_existing);

    fs::copy_file(
      y2024_m01, hive_dir / "flat/part_2024_01.parquet", fs::copy_options::overwrite_existing);
    fs::copy_file(
      y2024_m02, hive_dir / "flat/part_2024_02.parquet", fs::copy_options::overwrite_existing);
    fs::copy_file(
      y2025_m01, hive_dir / "flat/part_2025_01.parquet", fs::copy_options::overwrite_existing);

    hive_path   = (hive_dir / "h/year=*/month=*/*.parquet").string();
    flat_path   = (hive_dir / "flat/*.parquet").string();
    config_path = hive_dir / "watchdog_integration.yaml";
    write_watchdog_config(config_path);
    is_hive_available = true;
  }

  struct watchdog_result {
    bool timed_out{false};
    duckdb::idx_t row_count{0};
    duckdb::idx_t column_count{0};
    std::vector<std::vector<std::string>> rows;
    std::string error;
  };

  std::string hive_scan() const
  {
    return "read_parquet(" + sirius::test::sql_literal(hive_path) + ", hive_partitioning=true)";
  }

  std::string flat_scan() const
  {
    return "read_parquet(" + sirius::test::sql_literal(flat_path) + ")";
  }

  static std::vector<std::string> split_row(std::string const& line)
  {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string part;
    while (std::getline(ss, part, '\t')) {
      parts.push_back(std::move(part));
    }
    return parts;
  }

  static void write_watchdog_result(fs::path const& path, watchdog_result const& result)
  {
    std::ofstream out(path);
    out << "ERROR\t" << result.error << "\n";
    out << "SHAPE\t" << result.row_count << "\t" << result.column_count << "\n";
    for (auto const& row : result.rows) {
      out << "ROW";
      for (auto const& value : row) {
        out << '\t' << value;
      }
      out << "\n";
    }
  }

  static void write_watchdog_config(fs::path const& path)
  {
    std::ofstream out(path);
    out << R"(sirius:
  topology:
    num_gpus: 1
  memory:
    gpu:
      usage_limit_fraction: 0.2
      reservation_limit_fraction: 1.0
    host:
      capacity_bytes: 8000000000
      initial_number_pools: 4
      pool_size: 512
      block_size: 1048576
  executor:
    pipeline:
      num_threads: 2
    task_creator:
      num_threads: 1
    downgrade:
      num_threads: 1
      monitor_period: 10ms
  operator_params:
    scan_task_batch_size: 100000000
    max_sort_partition_bytes: 0
    hash_partition_bytes: 100000000
    concat_batch_bytes: 100000000
    max_build_hash_table_bytes: 90000000
)";
  }

  static watchdog_result read_watchdog_result(fs::path const& path)
  {
    watchdog_result result;
    std::ifstream in(path);
    if (!in) {
      result.error = "watchdog child did not write a result file";
      return result;
    }
    std::string line;
    while (std::getline(in, line)) {
      auto parts = split_row(line);
      if (parts.empty()) { continue; }
      if (parts[0] == "ERROR") {
        if (parts.size() > 1) { result.error = parts[1]; }
      } else if (parts[0] == "SHAPE") {
        if (parts.size() >= 3) {
          result.row_count    = static_cast<duckdb::idx_t>(std::stoull(parts[1]));
          result.column_count = static_cast<duckdb::idx_t>(std::stoull(parts[2]));
        }
      } else if (parts[0] == "ROW") {
        parts.erase(parts.begin());
        result.rows.push_back(std::move(parts));
      }
    }
    return result;
  }

  watchdog_result run_gpu_query_with_watchdog(
    std::string const& query,
    std::chrono::seconds timeout,
    std::string child_case = "gpu_execution hive partition watchdog child runner")
  {
    static std::atomic<std::uint64_t> next_child_id{0};
    auto const output_path =
      hive_dir / ("watchdog_result_" + std::to_string(next_child_id.fetch_add(1)) + ".txt");
    std::vector<std::string> child_arguments{"sirius_unittest", std::move(child_case)};
    std::vector<char*> child_argv;
    child_argv.reserve(child_arguments.size() + 1);
    for (auto& argument : child_arguments) {
      child_argv.push_back(argument.data());
    }
    child_argv.push_back(nullptr);

    sirius::test::child_process_environment child_environment{
      {{"SIRIUS_HIVE_WATCHDOG_QUERY", query},
       {"SIRIUS_HIVE_WATCHDOG_OUTPUT", output_path.string()},
       {"SIRIUS_HIVE_WATCHDOG_CONFIG", config_path.string()},
       {"SIRIUS_CONFIG_FILE", config_path.string()}}};

    pid_t pid{};
    auto const spawn_result = ::posix_spawn(
      &pid, "/proc/self/exe", nullptr, nullptr, child_argv.data(), child_environment.data());
    REQUIRE(spawn_result == 0);

    int status      = 0;
    auto const stop = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < stop) {
      auto const waited = ::waitpid(pid, &status, WNOHANG);
      if (waited == pid) {
        auto result = read_watchdog_result(output_path);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          result.error = result.error.empty() ? "watchdog child exited abnormally" : result.error;
        }
        return result;
      }
      if (waited < 0) {
        watchdog_result result;
        result.error = "waitpid failed while waiting for watchdog child";
        return result;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{50});
    }

    (void)::kill(pid, SIGKILL);
    (void)::waitpid(pid, &status, 0);
    watchdog_result out;
    out.timed_out = true;
    out.error     = "query timed out after " + std::to_string(timeout.count()) + " seconds";
    return out;
  }

  void require_gpu_rows(std::string const& query,
                        std::vector<std::vector<std::string>> const& expected_rows)
  {
    auto result = run_gpu_query_with_watchdog(query, std::chrono::seconds{60});
    INFO(query);
    INFO(result.error);
    REQUIRE_FALSE(result.timed_out);
    REQUIRE(result.error.empty());
    CHECK(result.rows == expected_rows);
  }

  sirius::test::scratch_dir scratch;
  fs::path hive_dir;
  fs::path config_path;
  std::string hive_path;
  std::string flat_path;
  bool is_hive_available = false;  // No extension is needed for DuckDB hive partition discovery.
};

class EscapedHivePartitionDataset {
 public:
  EscapedHivePartitionDataset() : scratch{"hive_unescape"}, hive_dir{scratch.path()}
  {
    auto const source =
      get_project_root() /
      "test/cpp/integration/data/hive_partitioned/year=2024/month=01/data.parquet";
    REQUIRE(fs::exists(source));

    copy_partition(source, hive_dir / "space/city=New%20York/data.parquet");
    copy_partition(source, hive_dir / "slash/city=Path%2FTeam/data.parquet");
    copy_partition(source, hive_dir / "percent/city=100%25/data.parquet");
    copy_partition(source, hive_dir / "multiple/city=Los%20Angeles%2FWest/data.parquet");
    copy_partition(source, hive_dir / "two_columns/city=New%20York/dept=R%26D/data.parquet");
    copy_partition(source, hive_dir / "plain/city=Boston/data.parquet");
  }

  std::string partition_scan(fs::path const& relative_glob) const
  {
    return "read_parquet(" + sirius::test::sql_literal((hive_dir / relative_glob).string()) +
           ", hive_partitioning=true)";
  }

 private:
  static void copy_partition(fs::path const& source, fs::path const& target)
  {
    fs::create_directories(target.parent_path());
    fs::copy_file(source, target, fs::copy_options::overwrite_existing);
  }

  sirius::test::scratch_dir scratch;
  fs::path hive_dir;
};

class GPUExecutionHivePartitionFixture : public MultiFormatFixtureBase,
                                         public HivePartitionDataset {};

class GPUExecutionEscapedHivePartitionFixture : public MultiFormatFixtureBase,
                                                public EscapedHivePartitionDataset {};

TEST_CASE("gpu_execution hive partition watchdog child runner",
          "[.][gpu_execution][hive_partition][watchdog_child]")
{
  auto const* query      = std::getenv("SIRIUS_HIVE_WATCHDOG_QUERY");
  auto const* output_raw = std::getenv("SIRIUS_HIVE_WATCHDOG_OUTPUT");
  if (query == nullptr || output_raw == nullptr) { return; }

  HivePartitionDataset::watchdog_result out;
  try {
    auto const* config_raw = std::getenv("SIRIUS_HIVE_WATCHDOG_CONFIG");
    if (config_raw == nullptr) { out.error = "watchdog child missing config path"; }

    std::unique_ptr<sirius_config_env_guard> config_guard;
    std::unique_ptr<duckdb::DuckDB> db;
    std::unique_ptr<duckdb::Connection> con;
    if (out.error.empty()) {
      // Shared test-environment startup resets these values after exec, so restore the
      // watchdog's isolated-context environment before opening its database.
      config_guard = std::make_unique<sirius_config_env_guard>(config_raw);
      ::unsetenv("SIRIUS_DISABLE");
      db  = std::make_unique<duckdb::DuckDB>(nullptr);
      con = std::make_unique<duckdb::Connection>(*db);
    }

    auto set_gpu = out.error.empty() ? con->Query("SET gpu_execution = true;") : nullptr;
    if (!set_gpu) {
      out.error = "SET gpu_execution returned nullptr";
    } else if (set_gpu->HasError()) {
      out.error = set_gpu->GetError();
    }

    auto before_gpu_stats = out.error.empty()
                              ? sirius::test::get_transparent_execution_stats(*con)
                              : duckdb::SiriusContext::transparent_execution_stats{};
    if (out.error.empty()) {
      auto result = con->Query(query);
      if (!result) {
        out.error = "query returned nullptr";
      } else if (result->HasError()) {
        out.error = result->GetError();
      } else {
        out.row_count      = result->RowCount();
        out.column_count   = result->ColumnCount();
        auto& materialized = *result;
        out.rows           = MultiFormatFixtureBase::collect_rows(materialized);
      }
    }

    if (out.error.empty()) {
      auto after_gpu_stats = sirius::test::get_transparent_execution_stats(*con);
      if (after_gpu_stats.successful_rebinds != before_gpu_stats.successful_rebinds + 1 ||
          after_gpu_stats.fallbacks != before_gpu_stats.fallbacks ||
          after_gpu_stats.executions != before_gpu_stats.executions + 1) {
        out.error = "transparent execution stats delta mismatch";
      }
    }
  } catch (std::exception const& e) {
    out.error = e.what();
  } catch (...) {
    out.error = "query threw an unknown exception";
  }

  HivePartitionDataset::write_watchdog_result(output_raw, out);
  REQUIRE(out.error.empty());
}

TEST_CASE_METHOD(HivePartitionDataset,
                 "gpu_execution hive partition count star completes under watchdog",
                 "[gpu_execution][hive_partition][count_star][watchdog]")
{
  SECTION("hive count star") { require_gpu_rows("SELECT count(*) FROM " + hive_scan(), {{"3"}}); }

  SECTION("flat count star control")
  {
    require_gpu_rows("SELECT count(*) FROM " + flat_scan(), {{"3"}});
  }

  SECTION("partition-filtered count star")
  {
    require_gpu_rows("SELECT count(*) FROM " + hive_scan() + " WHERE year = 2024", {{"2"}});
  }

  SECTION("partition column select")
  {
    require_gpu_rows("SELECT year FROM " + hive_scan() + " ORDER BY year",
                     {{"2024"}, {"2024"}, {"2025"}});
  }
}

TEST_CASE_METHOD(GPUExecutionEscapedHivePartitionFixture,
                 "gpu_execution hive partition - unescapes varchar partition values",
                 "[integration][gpu_execution][hive_partition][unescape]")
{
  SECTION("projects a space-escaped partition column")
  {
    compare_gpu_vs_cpu("SELECT city FROM " + partition_scan("space/city=*/*.parquet"));
  }

  SECTION("projects data and a space-escaped partition column")
  {
    compare_gpu_vs_cpu("SELECT id, city FROM " + partition_scan("space/city=*/*.parquet"));
  }

  SECTION("unescapes a slash")
  {
    compare_gpu_vs_cpu("SELECT city FROM " + partition_scan("slash/city=*/*.parquet"));
  }

  SECTION("unescapes a percent sign")
  {
    compare_gpu_vs_cpu("SELECT city FROM " + partition_scan("percent/city=*/*.parquet"));
  }

  SECTION("unescapes multiple sequences in one value")
  {
    compare_gpu_vs_cpu("SELECT city FROM " + partition_scan("multiple/city=*/*.parquet"));
  }

  SECTION("unescapes every partition column")
  {
    compare_gpu_vs_cpu("SELECT id, city, dept FROM " +
                       partition_scan("two_columns/city=*/dept=*/*.parquet"));
  }

  SECTION("preserves an unescaped partition value")
  {
    compare_gpu_vs_cpu("SELECT id, city FROM " + partition_scan("plain/city=*/*.parquet"));
  }
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - basic scan with partition columns",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT * FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true) ORDER BY id");
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - filter on data column",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT * FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true) WHERE id >= 2 ORDER BY id");
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - filter on partition column",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT id, name, year FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true) WHERE year = 2024 ORDER BY id");
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - group by partition column",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT year, SUM(amount) as total FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true) GROUP BY year ORDER BY year");
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - reversed column order",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT year, month, amount, name, id FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true) ORDER BY id");
}

TEST_CASE_METHOD(GPUExecutionHivePartitionFixture,
                 "gpu_execution hive partition - aggregation on data column",
                 "[.][integration][gpu_execution][hive_partition]")
{
  if (!is_hive_available) {
    WARN("hive extension not available — skipping");
    return;
  }
  compare_gpu_vs_cpu("SELECT SUM(amount) as total FROM read_parquet('" + hive_path +
                     "', hive_partitioning=true)");
}

TEST_CASE_METHOD(MultiFormatFixtureBase,
                 "gpu_execution parquet virtual columns preserve source identity",
                 "[integration][gpu_execution][scan][virtual_columns]")
{
  auto const path =
    (get_project_root() / "test/cpp/integration/data/parquet/nation.parquet").string();
  compare_gpu_vs_cpu(
    "SELECT filename, file_index, file_row_number, n_nationkey, filename "
    "FROM read_parquet('" +
    path + "') ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT file_index, file_row_number, n_nationkey FROM read_parquet(['" + path +
                     "', '" + path + "']) ORDER BY file_index, file_row_number");
}

TEST_CASE_METHOD(MultiFormatFixtureBase,
                 "gpu_execution parquet virtual columns participate in residual filters",
                 "[integration][gpu_execution][scan][virtual_columns]")
{
  auto const path =
    (get_project_root() / "test/cpp/integration/data/parquet/nation.parquet").string();
  compare_gpu_vs_cpu("SELECT n_nationkey, file_row_number FROM read_parquet('" + path +
                     "') WHERE file_row_number BETWEEN 3 AND 7 "
                     "AND n_nationkey >= 4 ORDER BY file_row_number");
}

class ParquetVirtualColumnFixture : public MultiFormatFixtureBase {
 public:
  ParquetVirtualColumnFixture() : scratch{"parquet_virtual_columns"}
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB writer_db(nullptr);
    duckdb::Connection writer(writer_db);

    write(writer,
          "a.parquet",
          "SELECT * FROM (VALUES (10::INTEGER, 'A0'), (NULL, 'A1'), (30, 'A2'), "
          "(40, 'A3')) t(x, sentinel)");
    write(writer,
          "b.parquet",
          "SELECT * FROM (VALUES (50::INTEGER, 'B0'), (60, 'B1'), (NULL, 'B2')) "
          "t(x, sentinel)");
    write(
      writer, "strings.parquet", "SELECT * FROM (VALUES ('alpha'), (NULL), ('你好')) t(payload)");
    write(writer, "two_strings.parquet", "SELECT 'alpha' AS a, '777' AS b");
    write(writer, "carrier_a.parquet", "SELECT 1::TINYINT AS a, 10::BIGINT AS b, 100::BIGINT AS c");
    write(writer, "carrier_b.parquet", "SELECT 20::BIGINT AS b, 200::BIGINT AS c");
    write(writer, "carrier_c.parquet", "SELECT 'text' AS d, '888' AS e");
    write(writer, "carrier_empty.parquet", "SELECT 20::BIGINT AS b, 200::BIGINT AS c WHERE false");
    write(writer,
          "nested_only.parquet",
          "SELECT [1,2]::BIGINT[] AS payload, [3,4]::BIGINT[] AS payload2");
    write(writer,
          "physical_names.parquet",
          "SELECT * FROM (VALUES ('physical-a', 7::UBIGINT, 9::BIGINT), "
          "('physical-b', 8::UBIGINT, 10::BIGINT)) "
          "t(filename, file_index, file_row_number)");
    write(writer,
          "physical_reserved_row_number.parquet",
          "SELECT * FROM (VALUES (41::BIGINT), (99::BIGINT)) t(file_row_number)",
          "FIELD_IDS {file_row_number: 2147483645}");
    write(writer,
          "schema_row_number.parquet",
          "SELECT * FROM (VALUES (10::INTEGER, 'S0'), (20, 'S1')) t(x, sentinel)",
          "FIELD_IDS {x: 10, sentinel: 11}");
    write(
      writer, "empty.parquet", "SELECT 1::INTEGER AS x, 'none'::VARCHAR AS sentinel WHERE false");
    write(writer,
          "utf8/数据.parquet",
          "SELECT * FROM (VALUES (70::INTEGER, 'U0'), (80, 'U1')) t(x, sentinel)");
    write(writer,
          "hive/part=A/a.parquet",
          "SELECT * FROM (VALUES (10::INTEGER, 'HA0'), (30, 'HA1')) t(x, sentinel)");
    write(writer,
          "hive/part=B/b.parquet",
          "SELECT * FROM (VALUES (50::INTEGER, 'HB0'), (60, 'HB1')) t(x, sentinel)");
    write(writer,
          "keys.parquet",
          "SELECT * FROM (VALUES (30::INTEGER, true), (60::INTEGER, true), "
          "(999::INTEGER, false)) t(x, keep)");
  }

  std::string files(std::string const& first  = "a.parquet",
                    std::string const& second = "b.parquet") const
  {
    return "read_parquet([" + scratch.file_literal(first) + ", " + scratch.file_literal(second) +
           "], hive_partitioning=false)";
  }

  std::string file(std::string const& path) const
  {
    return "read_parquet(" + scratch.file_literal(path) + ", hive_partitioning=false)";
  }

  std::string hive_files() const
  {
    return "read_parquet(" + scratch.file_literal("hive/part=*/*.parquet") +
           ", hive_partitioning=true)";
  }

  sirius::test::scratch_dir scratch;

 private:
  void write(duckdb::Connection& writer,
             std::string const& relative_path,
             std::string const& query,
             std::string const& options = {})
  {
    fs::create_directories((scratch.path() / relative_path).parent_path());
    auto result =
      writer.Query("COPY (" + query + ") TO " + scratch.file_literal(relative_path) +
                   " (FORMAT PARQUET" + (options.empty() ? std::string{} : ", " + options) + ")");
    INFO(relative_path);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
  }
};

TEST_CASE_METHOD(HivePartitionDataset,
                 "parquet all-pruned SQL completes under watchdog",
                 "[scan][parquet][source_pruning][watchdog]")
{
  auto result = run_gpu_query_with_watchdog(
    "", std::chrono::seconds{60}, "parquet all-pruned SQL watchdog child");
  INFO(result.error);
  REQUIRE_FALSE(result.timed_out);
  REQUIRE(result.error.empty());
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet all-pruned SQL watchdog child",
                 "[.][integration][scan][parquet][source_pruning][watchdog_child]")
{
  auto const* output = std::getenv("SIRIUS_HIVE_WATCHDOG_OUTPUT");
  if (!output) { return; }
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection writer(db);
    auto result = writer.Query(
      "COPY (SELECT {'items': [1,2]::INTEGER[], 'label': 'nested'} AS record, "
      "map(['k'], [[1,2]::INTEGER[]]) AS mapping, "
      "[[1,2]::BIGINT[]] AS lists, [1,2]::INTEGER[2] AS fixed) TO " +
      scratch.file_literal("nested_schema.parquet") + " (FORMAT PARQUET)");
    REQUIRE(result);
    REQUIRE_FALSE(result->HasError());
  }
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto counters = state->physical_counters();
  auto reset =
    reset_after_test(counters->parquet_phase_for_testing, counters->parquet_metadata_for_testing);
  std::atomic<size_t> footers{0}, metadata{0}, control_footers{0};
  counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
    if (footer && path == scratch.file("keys.parquet")) { ++control_footers; }
    if (footer && path != scratch.file("keys.parquet")) {
      ++footers;
      throw std::runtime_error("execution accessed a file eliminated by source pruning");
    }
  };
  counters->parquet_metadata_for_testing = [&](auto const& path, bool) {
    if (path != scratch.file("keys.parquet")) { ++metadata; }
  };
  auto compare = [&](std::string const& query) {
    INFO(query);
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto gpu    = con->Query(query);
    REQUIRE(gpu);
    INFO((gpu->HasError() ? gpu->GetError() : ""));
    REQUIRE_FALSE(gpu->HasError());
    require_route(before, sirius::test::get_transparent_execution_stats(*con), gpu_route::gpu);
    REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
    auto cpu =
      con->Query(duckdb::StringUtil::Replace(query, "sirius_read_parquet", "read_parquet"));
    REQUIRE_FALSE(con->Query("SET gpu_execution=true")->HasError());
    REQUIRE(cpu);
    REQUIRE_FALSE(cpu->HasError());
    CHECK(gpu->GetTypes() == cpu->GetTypes());
    CHECK(gpu->GetNames() == cpu->GetNames());
    CHECK(collect_rows(*gpu) == collect_rows(*cpu));
    CHECK(gpu->RowCount() == cpu->RowCount());
    for (duckdb::idx_t row = 0; row < gpu->RowCount(); ++row) {
      for (duckdb::idx_t col = 0; col < gpu->ColumnCount(); ++col) {
        CHECK(gpu->Collection().GetValue(col, row).IsNull() ==
              cpu->Collection().GetValue(col, row).IsNull());
      }
    }
    CHECK(footers == 0);
    CHECK(metadata == 0);
  };
  for (auto const* function : {"read_parquet", "sirius_read_parquet"}) {
    auto const input = std::string{function} + "(" + scratch.file_literal("a.parquet") + ")";
    auto const empty = "(SELECT x FROM " + input + " WHERE file_index = 99)";
    for (auto const* projection : {"filename, file_index, file_row_number",
                                   "x, filename, file_index, file_row_number, x",
                                   "x",
                                   "42"}) {
      compare("SELECT " + std::string{projection} + " FROM " + input + " WHERE file_index = 99");
    }
    compare(
      "SELECT count(*), count(x), sum(x), min(x), max(x), avg(x), first(x), "
      "count(DISTINCT x) FROM " +
      input + " WHERE file_index = 99");
    compare("SELECT x, count(*) FROM " + input + " WHERE file_index = 99 GROUP BY x");
    compare("SELECT sentinel, filename, file_index FROM " + input + " WHERE filename = 'absent'");
    auto const nested =
      std::string{function} + "(" + scratch.file_literal("nested_only.parquet") + ")";
    compare("SELECT payload, filename, file_index, file_row_number FROM " + nested +
            " WHERE file_index = 99");
    auto const nested_schema =
      std::string{function} + "(" + scratch.file_literal("nested_schema.parquet") + ")";
    compare("SELECT record, mapping, lists, fixed, filename, file_index, file_row_number FROM " +
            nested_schema + " WHERE file_index = 99");
    // Explicit joins keep an empty scan on either side and exercise null-extension.
    for (auto const* join : {"INNER", "LEFT", "RIGHT", "FULL OUTER", "SEMI", "ANTI"}) {
      for (bool empty_left : {false, true}) {
        auto const keys = "(SELECT x FROM " + file("keys.parquet") + ")";
        compare("SELECT l.x FROM " + (empty_left ? empty : keys) + " l " + join + " JOIN " +
                (empty_left ? keys : empty) + " r ON l.x = r.x ORDER BY l.x");
      }
    }
    compare("SELECT count(*) FROM " + empty + " l FULL OUTER JOIN " + empty + " r ON l.x=r.x");
  }
  // A successful ordinary scan after empty sources proves their completion did not
  // poison the connection or leave source work in flight.
  compare("SELECT count(*) FROM " + file("keys.parquet"));
  CHECK(control_footers > 0);
  HivePartitionDataset::write_watchdog_result(output, {});
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns preserve bound file and row provenance",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]")
{
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " + files() +
                     " ORDER BY file_index, file_row_number");
  compare_gpu_vs_cpu("SELECT file_row_number, x, filename, file_index, filename FROM " + files() +
                     " ORDER BY file_index, file_row_number");
  compare_gpu_vs_cpu("SELECT x, file_row_number FROM " + files() +
                     " WHERE x >= 30 ORDER BY file_index, file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet relative glob preserves filename equality and row provenance",
                 "[integration][gpu_execution][scan][virtual_columns][source_pruning]")
{
  auto const relative_dir = fs::relative(scratch.path(), fs::current_path());
  REQUIRE(relative_dir.is_relative());
  auto const filename = (relative_dir / "b.parquet").generic_string();
  auto const scan     = "read_parquet(" +
                    sirius::test::sql_literal((relative_dir / "[ab].parquet").generic_string()) +
                    ", hive_partitioning=false)";
  auto const query = "SELECT filename, file_row_number, sentinel FROM " + scan +
                     " WHERE filename = " + sirius::test::sql_literal(filename);

  REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
  auto expected = con->Query(query + " ORDER BY file_row_number");
  REQUIRE(expected);
  REQUIRE_FALSE(expected->HasError());
  std::vector<std::vector<std::string>> const expected_rows{
    {filename, "0", "B0"}, {filename, "1", "B1"}, {filename, "2", "B2"}};
  REQUIRE(collect_rows(*expected) == expected_rows);

  compare_gpu_vs_cpu(query + " ORDER BY file_row_number");
  compare_gpu_vs_cpu(query + " AND x >= 60 ORDER BY file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet physical ordinal field id is not a legacy row-number option",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  compare_gpu_vs_cpu("SELECT file_row_number FROM " + file("physical_reserved_row_number.parquet") +
                     " ORDER BY file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet schema bind preserves the legacy row-number option",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  auto const scan = "read_parquet(" + scratch.file_literal("schema_row_number.parquet") +
                    ", schema=map {"
                    "10: {name: 'x', type: 'INTEGER', default_value: NULL}, "
                    "11: {name: 'sentinel', type: 'VARCHAR', default_value: NULL}}, "
                    "file_row_number=true, hive_partitioning=false)";
  compare_gpu_vs_cpu("SELECT x, file_row_number FROM " + scan + " ORDER BY file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns participate in complete residual predicates",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]")
{
  compare_gpu_vs_cpu("SELECT sentinel, x FROM " + files() +
                     " WHERE file_row_number BETWEEN 1 AND 2 ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, file_index FROM " + files() +
                     " WHERE file_index = 1 ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, file_index, file_row_number FROM " + files() +
                     " WHERE file_index IN (1, NULL) ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, file_index, file_row_number FROM " + files() +
                     " WHERE file_index IN (1, NULL) OR x = 10 ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, filename FROM " + files() +
                     " WHERE filename LIKE '%b.parquet' ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, file_row_number FROM " + files() +
                     " WHERE x IS NULL ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, file_row_number FROM " + files() +
                     " WHERE x IS NOT NULL ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, x, file_row_number FROM " + files() +
                     " WHERE x >= 30 AND file_row_number >= 1 ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT sentinel, x, file_row_number FROM " + files() +
                     " WHERE x IS NULL OR file_row_number = 0 ORDER BY sentinel");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual-only carriers and physical name collisions remain distinct",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]")
{
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " +
                     file("strings.parquet") + " ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " +
                     file("physical_names.parquet") + " ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " + file("empty.parquet"));
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " + files() +
                     " WHERE false");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns support downstream expressions and legacy star options",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]")
{
  compare_gpu_vs_cpu("SELECT filename, count(*) FROM " + files() +
                     " GROUP BY filename ORDER BY filename");
  compare_gpu_vs_cpu("SELECT sentinel, file_row_number + 10 AS shifted FROM " + files() +
                     " ORDER BY shifted, sentinel LIMIT 4");
  compare_gpu_vs_cpu("SELECT * FROM " + file("a.parquet") + " ORDER BY x NULLS LAST");
  compare_gpu_vs_cpu(
    "SELECT * FROM read_parquet(" + scratch.file_literal("a.parquet") +
    ", hive_partitioning=false, filename=true, file_row_number=true) ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT source_path, sentinel FROM read_parquet(" +
                     scratch.file_literal("a.parquet") +
                     ", hive_partitioning=false, filename='source_path') ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT filename, source_path, file_row_number FROM read_parquet(" +
                     scratch.file_literal("physical_names.parquet") +
                     ", hive_partitioning=false, filename='source_path') ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number, sentinel FROM " +
                     file("utf8/数据.parquet") + " ORDER BY file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns normalize a missing per-file carrier",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  compare_gpu_vs_cpu("SELECT file_row_number FROM read_parquet([" +
                     scratch.file_literal("carrier_a.parquet") + ", " +
                     scratch.file_literal("carrier_b.parquet") +
                     "], union_by_name=true, hive_partitioning=false) ORDER BY file_row_number");
  auto const scan = "read_parquet([" + scratch.file_literal("carrier_a.parquet") + ", " +
                    scratch.file_literal("carrier_b.parquet") + ", " +
                    scratch.file_literal("carrier_c.parquet") +
                    "], union_by_name=true, hive_partitioning=false)";
  compare_gpu_vs_cpu("SELECT file_row_number FROM " + scan + " ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " + scan +
                     " ORDER BY file_index, file_row_number");
  compare_gpu_vs_cpu("SELECT filename, file_row_number FROM " + scan +
                     " WHERE file_row_number = 0 ORDER BY filename");
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM read_parquet([" +
                     scratch.file_literal("carrier_a.parquet") + ", " +
                     scratch.file_literal("carrier_empty.parquet") +
                     "], union_by_name=true, hive_partitioning=false) WHERE file_index = 1");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet legacy virtual-only scans use a physical carrier",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  auto const scan = "read_parquet(" + scratch.file_literal("two_strings.parquet") +
                    ", file_row_number=true, filename=true, hive_partitioning=false)";
  compare_gpu_vs_cpu("SELECT file_row_number FROM " + scan);
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " + scan);
  compare_gpu_vs_cpu("SELECT file_index FROM " + scan);
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet legacy virtual columns support output and filter-only predicates",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  auto const scan = "read_parquet(" + scratch.file_literal("a.parquet") +
                    ", file_row_number=true, filename='source_path', hive_partitioning=false)";
  compare_gpu_vs_cpu("SELECT x, file_row_number FROM " + scan +
                     " WHERE file_row_number BETWEEN 1 AND 2 ORDER BY file_row_number");
  compare_gpu_vs_cpu("SELECT sentinel FROM " + scan +
                     " WHERE file_row_number BETWEEN 1 AND 2 ORDER BY sentinel");
  compare_gpu_vs_cpu("SELECT source_path, file_row_number FROM " + scan +
                     " WHERE file_row_number >= 1 AND x IS NOT NULL ORDER BY file_row_number");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet nested-only virtual scans synthesize metadata on GPU",
                 "[integration][gpu_execution][scan][virtual_columns][virtual_review]")
{
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  compare_gpu_vs_cpu("SELECT file_row_number FROM " + file("nested_only.parquet"));
  compare_gpu_vs_cpu("SELECT filename, file_index, file_row_number FROM " +
                     file("nested_only.parquet"));
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet legacy virtual options preserve binder collision errors",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]")
{
  for (auto const& [option, expected_error] : std::vector<std::pair<std::string, std::string>>{
         {"filename=true", "Option filename adds column \"filename\""},
         {"file_row_number=true", "Option file_row_number adds column"}}) {
    auto const query = "SELECT * FROM read_parquet(" +
                       scratch.file_literal("physical_names.parquet") +
                       ", hive_partitioning=false, " + option + ");";
    std::string gpu_error;
    std::string cpu_error;
    for (auto const gpu_enabled : {true, false}) {
      con->Query(std::string{"SET gpu_execution = "} + (gpu_enabled ? "true;" : "false;"));
      auto result = con->Query(query);
      REQUIRE(result);
      REQUIRE(result->HasError());
      auto const error = result->GetError();
      CHECK(error.find(expected_error) != std::string::npos);
      (gpu_enabled ? gpu_error : cpu_error) = error;
    }
    CHECK(gpu_error == cpu_error);
  }
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns compose with hive partition injection and pruning",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance][hive]")
{
  compare_gpu_vs_cpu(
    "SELECT part, sentinel, file_row_number, filename, file_index, filename FROM " + hive_files() +
    " WHERE x >= 30 ORDER BY part, sentinel");
  compare_gpu_vs_cpu("SELECT file_index, part, sentinel, file_row_number FROM " + hive_files() +
                     " WHERE part = 'B' ORDER BY sentinel");
}

TEST_CASE_METHOD(ParquetVirtualColumnFixture,
                 "parquet virtual columns survive a published dynamic join filter",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance]"
                 "[dynamic_filter]")
{
  con->Query("SET gpu_execution = false");
  sirius::test::disabled_optimizers_guard shape(
    *con, "statistics_propagation,join_order,build_side_probe_side");
  sirius::test::coverage_gate_disable_guard coverage_guard(*con);
  con->Query("SET gpu_execution = true");
  auto const before = sirius::test::get_dynamic_filter_stats_snapshot(*con);
  compare_gpu_vs_cpu(
    "SELECT p.filename, p.file_index, p.file_row_number, p.sentinel "
    "FROM " +
    files() + " p JOIN (SELECT x FROM " + file("keys.parquet") +
    " WHERE keep) AS build ON p.x = build.x "
    "ORDER BY p.sentinel");
  auto const after = sirius::test::get_dynamic_filter_stats_snapshot(*con);
  CHECK(after.producers_enabled > before.producers_enabled);
  CHECK(after.publications_finished > before.publications_finished);
  CHECK(after.membership_filters_built > before.membership_filters_built);
  CHECK(after.filters_pushed > before.filters_pushed);
}

TEST_CASE_METHOD(MultiFormatFixtureBase,
                 "parquet file_index records the runtime file-pruning compatibility difference",
                 "[integration][gpu_execution][scan][virtual_columns][runtime_file_pruning]")
{
  sirius::test::scratch_dir scratch{"parquet_runtime_file_pruning"};
  sirius::test::scoped_setting cpu_setup(*con, "gpu_execution", false);
  sirius::test::coverage_gate_disable_guard coverage_guard(*con);
  auto checked_query = [&](std::string const& sql) {
    auto result = con->Query(sql);
    REQUIRE(result);
    INFO(sql);
    if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  for (int part = 0; part < 2; ++part) {
    auto const path = "part=" + std::to_string(part) + "/data.parquet";
    fs::create_directories((scratch.path() / path).parent_path());
    checked_query("COPY (SELECT i::INTEGER AS x FROM range(10000) t(i)) TO " +
                  scratch.file_literal(path) + " (FORMAT PARQUET)");
  }

  bool legacy_filename = false;
  SECTION("runtime filter on a Hive partition") {}
  SECTION("runtime filter on the legacy filename column") { legacy_filename = true; }
  auto const second_path = (scratch.path() / "part=1/data.parquet").string();
  auto const selected_key =
    legacy_filename ? scratch.file_literal("part=1/data.parquet") : "1::BIGINT";
  checked_query("COPY (SELECT " + selected_key + " AS k) TO " +
                scratch.file_literal("selected_key.parquet") + " (FORMAT PARQUET)");
  auto const scan =
    "read_parquet([" + scratch.file_literal("part=0/data.parquet") + ", " +
    scratch.file_literal("part=1/data.parquet") +
    (legacy_filename ? "], hive_partitioning=false, filename=true)" : "], hive_partitioning=true)");
  auto const query = "SELECT p.filename, p.file_index, count(*), min(p.x), max(p.x) FROM " + scan +
                     " p JOIN read_parquet(" + scratch.file_literal("selected_key.parquet") +
                     ", hive_partitioning=false) s ON p." +
                     (legacy_filename ? "filename" : "part") +
                     " = s.k GROUP BY p.filename, p.file_index";

  // Keep the join shape fixed and prevent bind-time statistics pruning. Only the
  // runtime join-filter switch should change CPU file numbering. Sirius keeps the
  // index in the original bound file list; this pins the known upstream difference.
  // Upstream: https://github.com/duckdb/duckdb/issues/26044
  // If DuckDB adopts stable numbering, require CPU/GPU equality and remove the
  // known-difference expectation below instead of treating the fix as a regression.
  for (bool pushdown : {true, false}) {
    sirius::test::disabled_optimizers_guard shape(
      *con,
      std::string{"statistics_propagation,join_order,build_side_probe_side"} +
        (pushdown ? "" : ",join_filter_pushdown"));
    for (bool gpu : {false, true}) {
      CAPTURE(legacy_filename, pushdown, gpu);
      sirius::test::scoped_setting execution(*con, "gpu_execution", gpu);
      auto const before = sirius::test::get_transparent_execution_stats(*con);
      auto result       = checked_query(query);
      auto const after  = sirius::test::get_transparent_execution_stats(*con);
      if (gpu) {
        require_route(before, after, gpu_route::gpu);
      } else {
        sirius::test::require_transparent_execution_delta(before, after, 0, 0, 0);
      }
      REQUIRE(result->RowCount() == 1);
      CHECK(result->Collection().GetValue(0, 0).ToString() == second_path);
      CHECK(result->Collection().GetValue(1, 0).GetValue<uint64_t>() == (gpu || !pushdown ? 1 : 0));
      CHECK(result->Collection().GetValue(2, 0).GetValue<int64_t>() == 10000);
      CHECK(result->Collection().GetValue(3, 0).GetValue<int32_t>() == 0);
      CHECK(result->Collection().GetValue(4, 0).GetValue<int32_t>() == 9999);
    }
  }
}

class ParquetVirtualMultiRowGroupFixture : public MultiFormatFixtureBase {
 public:
  ParquetVirtualMultiRowGroupFixture() : scratch{"parquet_virtual_multi_rg"}
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB writer_db(nullptr);
    duckdb::Connection writer(writer_db);
    auto const path = scratch.file_literal("multi.parquet");
    auto result     = writer.Query(
      "COPY (SELECT i::INTEGER AS x, ('R' || i)::VARCHAR AS sentinel FROM range(6144) t(i) "
          "ORDER BY i) TO " +
      path + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
    REQUIRE(result);
    REQUIRE_FALSE(result->HasError());

    auto layout = writer.Query("SELECT row_group_id, row_group_num_rows FROM parquet_metadata(" +
                               path + ") WHERE path_in_schema = 'x' ORDER BY row_group_id");
    REQUIRE(layout);
    REQUIRE_FALSE(layout->HasError());
    REQUIRE(layout->RowCount() == 3);
    for (duckdb::idx_t i = 0; i < layout->RowCount(); ++i) {
      REQUIRE(layout->Collection().GetValue(1, i).GetValue<std::int64_t>() == 2048);
    }
  }

  std::string scan() const
  {
    return "read_parquet(" + scratch.file_literal("multi.parquet") + ", hive_partitioning=false)";
  }

  sirius::test::scratch_dir scratch;
};

TEST_CASE_METHOD(ParquetVirtualMultiRowGroupFixture,
                 "parquet virtual row numbers retain offsets across pruned row groups",
                 "[integration][gpu_execution][scan][virtual_columns][acceptance][pruning]")
{
  con->Query("SET gpu_execution = false");
  sirius::test::scoped_setting force_one_rg_per_split(*con, "scan_task_batch_size", 1024);
  con->Query("SET gpu_execution = true");
  compare_gpu_vs_cpu("SELECT x, file_row_number FROM " + scan() +
                     " WHERE x IN (0, 2048, 4096, 6143) ORDER BY x");
  compare_gpu_vs_cpu("SELECT x, sentinel, file_row_number FROM " + scan() +
                     " WHERE x >= 4096 ORDER BY x");
}

TEST_CASE_METHOD(ParquetVirtualMultiRowGroupFixture,
                 "parquet file pruning and mixed predicates preserve multi-file row identity",
                 "[integration][gpu_execution][scan][virtual_columns][source_pruning]")
{
  auto const small_splits = GENERATE(false, true);
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB writer_db(nullptr);
    duckdb::Connection writer(writer_db);
    for (auto const* name : {"B", "C"}) {
      auto result =
        writer.Query("COPY (SELECT i::INTEGER AS x, ('" + std::string{name} +
                     "' || i)::VARCHAR AS sentinel FROM range(6144) t(i) ORDER BY i) TO " +
                     scratch.file_literal(std::string{name} + ".parquet") +
                     " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
      REQUIRE(result);
      REQUIRE_FALSE(result->HasError());
    }
  }
  con->Query("SET gpu_execution=false");
  sirius::test::scoped_setting cap(*con, "scan_task_batch_size", small_splits ? 1024 : 100000000);
  con->Query("SET gpu_execution=true");
  auto const input = "read_parquet([" + scratch.file_literal("multi.parquet") + ", " +
                     scratch.file_literal("B.parquet") + ", " + scratch.file_literal("C.parquet") +
                     "], hive_partitioning=false)";
  auto const physical = " AND (x < 2048 OR x >= 4096) AND x % 3 = 1 AND file_row_number >= 1000";
  for (auto const& predicate :
       {"file_index IN (0, 2)" + std::string{physical},
        "filename IN (" + scratch.file_literal("multi.parquet") + ", " +
          scratch.file_literal("C.parquet") + ")" + physical,
        std::string{"file_index = 99 AND x >= 4096"},
        "file_index IN (0, 2) AND sentinel LIKE 'R%'" + std::string{physical},
        std::string{"file_index IN (0, 2) AND (x % 3 = 1 OR file_row_number = 0)"},
        std::string{"file_index NOT IN (1, NULL)"},
        std::string{"file_index NOT IN (1) AND file_row_number = 0"},
        std::string{"1::UBIGINT < file_index AND file_row_number = 0"},
        "filename = " + scratch.file_literal("c.parquet")}) {
    CAPTURE(small_splits, predicate);
    compare_gpu_vs_cpu("SELECT sentinel, file_row_number, filename, file_index FROM " + input +
                       " WHERE " + predicate + " ORDER BY file_index, file_row_number");
  }
  // The planner deliberately declines this unsigned-to-signed predicate. A conservative
  // source evaluator must not turn its unsupported cast into a file-pruning decision.
  compare_gpu_vs_cpu("SELECT sentinel, file_row_number, filename, file_index FROM " + input +
                       " WHERE CAST(file_index AS BIGINT) = 2 AND file_row_number = 0 "
                       "ORDER BY file_index, file_row_number",
                     std::nullopt,
                     gpu_route::plan_fallback);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Pre-capture text precedes an earlier L0 refusal",
                 "[integration][iceberg][verdict]")
{
  REQUIRE_FALSE(con->Query("CREATE TEMP TABLE first_planning_refusal(i INTEGER)")->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO first_planning_refusal VALUES (1)")->HasError());
  REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
  auto logical =
    con->ExtractPlan("SELECT i FROM first_planning_refusal UNION ALL SELECT count FROM " +
                     ("iceberg_scan('" + v1_path + "', allow_moved_paths=true)"));
  sirius::planner::sirius_physical_plan_generator generator(*con->context);
  bool refused = false;
  try {
    generator.create_plan(std::move(logical));
  } catch (sirius::op::scan::scan_verdict_declined const& decline) {
    refused = true;
    CHECK(std::string(decline.what()).find("was given 'allow_moved_paths'") != std::string::npos);
    CHECK(decline.declined.size() == 2);
  }
  CHECK(refused);
  REQUIRE(generator.read_views->entries().size() == 2);
  CHECK(generator.read_views->entries()[0].eligibility.reason ==
        sirius::op::scan::verdict_reason::native_block_manager);
  CHECK(generator.read_views->entries()[1].contract.view == nullptr);
  CHECK(generator.read_views->entries()[1].eligibility.cost.delete_preparation_time_us == 0);
  REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
}

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "Iceberg equality refusal walks inventory once and reads no payload",
                 "[integration][iceberg][verdict]")
{
  // A declined equality-delete table: the refusal comes from planning the deletes, before any
  // delete file is opened.
  auto scan   = pinned_scan(double_key_path);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows("SELECT fruit, weight FROM " + scan,
                      gpu_route::plan_fallback,
                      {{"apple", "1.5"}, {"cherry", "3.5"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks + 1);
  CHECK(after.iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  CHECK(after.iceberg_inventory_bytes_peak > 0);
  CHECK(after.budget_exceeded == before.budget_exceeded);
  auto index =
    static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_key_unsupported);
  CHECK(after.semantic_declines[index] == before.semantic_declines[index] + 1);
  // The inventory is kept now: the equality plan is checked against it.
  auto inventory =
    sirius::op::scan::read_delete_inventory(*con->context, eq_path, fixture_snapshot(eq_path));
  CHECK(inventory.equality_count == 1);
  REQUIRE(inventory.inventory);
  CHECK(inventory.inventory->entries.size() == 2);
  CHECK_FALSE(inventory.inventory->equality);
}

TEST_CASE_METHOD(GPUExecutionIcebergEqualityDeleteFixture,
                 "Iceberg equality deletes are planned from the inventory's manifests",
                 "[integration][iceberg][verdict]")
{
  using namespace sirius::op::scan;
  auto path      = equality_fixture("iceberg_v2_eq_manifest_rewrite");
  auto inventory = read_delete_inventory(*con->context, path, fixture_snapshot(path));
  REQUIRE(inventory.inventory);

  // The manifest's sequence number is 3 for both data files; only the inherited one separates
  // the file the delete applies to from the one written after it.
  std::map<std::string, std::pair<int64_t, int64_t>> sequences;
  for (auto const& entry : inventory.inventory->entries)
    sequences[fs::path(entry.file_path).filename().string()] = {entry.manifest_sequence_number,
                                                                entry.data_sequence_number};
  CHECK(sequences.at("data-1.parquet") == std::pair<int64_t, int64_t>{3, 1});
  CHECK(sequences.at("data-3.parquet") == std::pair<int64_t, int64_t>{3, 3});
  CHECK(sequences.at("delete-eq-2.parquet") == std::pair<int64_t, int64_t>{2, 2});

  auto plan = read_equality_plan(*con->context, *inventory.inventory, 64);
  REQUIRE(plan.files.size() == 1);
  CHECK(plan.files[0].equality_ids == std::vector<int32_t>{1});
  CHECK(plan.files[0].record_count == 1);
  REQUIRE(plan.by_data_file.size() == 2);
  for (auto const& [data_file, files] : plan.by_data_file) {
    auto const older = fs::path(data_file).filename() == "data-1.parquet";
    CHECK(files == (older ? std::vector<uint32_t>{0} : std::vector<uint32_t>{}));
  }

  auto mutated = [&](auto const& change) {
    auto copy = *inventory.inventory;
    for (auto& entry : copy.entries)
      change(entry);
    return copy;
  };
  // A data file as new as the delete keeps its rows: an upsert must not delete what it writes.
  // The delete then applies to nothing and is not planned at all.
  auto const upsert = read_equality_plan(*con->context,
                                         mutated([](auto& entry) {
                                           if (entry.content == "DATA")
                                             entry.data_sequence_number = 2;
                                         }),
                                         64);
  CHECK(upsert.files.empty());
  for (auto const& [data_file, files] : upsert.by_data_file)
    CHECK(files.empty());
  // Every data file removed while the delete is still live: nothing to plan, nothing to refuse.
  auto no_data = *inventory.inventory;
  std::erase_if(no_data.entries, [](auto const& entry) { return entry.content == "DATA"; });
  auto const orphaned = read_equality_plan(*con->context, no_data, 64);
  CHECK(orphaned.files.empty());
  CHECK(orphaned.by_data_file.empty());
  // A file without an inherited sequence number cannot be ordered against the others.
  CHECK_THROWS_AS(read_equality_plan(*con->context,
                                     mutated([](auto& entry) {
                                       if (entry.content == "DATA") entry.data_sequence_number = -1;
                                     }),
                                     64),
                  equality_plan_error);
  // The manifest lists a live equality delete the inventory does not.
  CHECK_THROWS_AS(read_equality_plan(*con->context,
                                     mutated([](auto& entry) {
                                       if (entry.content == "EQUALITY_DELETES")
                                         entry.file_path += ".other";
                                     }),
                                     64),
                  equality_plan_error);
  // The inventory lists an equality delete in a manifest that does not hold it.
  auto elsewhere = *inventory.inventory;
  for (auto& entry : elsewhere.entries)
    if (entry.content == "EQUALITY_DELETES")
      for (auto const& other : inventory.inventory->entries)
        if (other.content == "DATA") entry.manifest_path = other.manifest_path;
  CHECK_THROWS_AS(read_equality_plan(*con->context, elsewhere, 64), equality_plan_error);
  // A manifest that cannot be read.
  CHECK_THROWS_AS(read_equality_plan(*con->context,
                                     mutated([](auto& entry) {
                                       if (entry.content == "EQUALITY_DELETES")
                                         entry.manifest_path += ".missing";
                                     }),
                                     64),
                  equality_plan_error);
  // A manifest that opens and then fails while its entries are read.
  std::string manifest;
  for (auto const& entry : inventory.inventory->entries)
    if (entry.content == "EQUALITY_DELETES") manifest = entry.manifest_path;
  auto const damaged = damaged_copy(manifest);
  CHECK_THROWS_WITH(read_equality_plan(*con->context,
                                       mutated([&](auto& entry) {
                                         if (entry.content == "EQUALITY_DELETES")
                                           entry.manifest_path = damaged;
                                       }),
                                       64),
                    Catch::Matchers::ContainsSubstring("could not be read"));
  fs::remove(damaged);
}

TEST_CASE_METHOD(GPUExecutionIcebergDVFixture,
                 "Iceberg delete discovery ignores database macros",
                 "[integration][iceberg][transparent][iceberg_macro_shadowing]")
{
  auto const check_positions = [&](std::string const& path) {
    expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(path),
                        gpu_route::gpu,
                        {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  };
  auto const check_regions = [&] {
    // Only region A loses id 1. Moving that delete to B would keep the row count unchanged.
    auto const path = equality_fixture("iceberg_v2_eq_partitioned");
    expect_equality_rows("SELECT id, region, v FROM " + pinned_scan(path),
                         {{"1", "B", "30"}, {"3", "A", "50"}, {"3", "B", "60"}},
                         2);
  };

  SECTION("a two-argument iceberg_metadata macro still applies to user SQL")
  {
    auto const args = ", snapshot_from_id = " + std::to_string(current_snapshot_id(v2_path));
    REQUIRE(delete_file_count(v2_path, args) == 1);
    auto created = con->Query(
      "CREATE MACRO iceberg_metadata(p, snapshot_from_id := NULL) AS TABLE "
      "SELECT * FROM system.main.iceberg_metadata(p, snapshot_from_id := snapshot_from_id) "
      "WHERE content = 'DATA'");
    REQUIRE_FALSE(created->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO TABLE iceberg_metadata"); };
    CHECK(delete_file_count(v2_path, args) == 0);
    check_positions(v2_path);
  }

  SECTION("iceberg_manifests cannot move position deletes to another spec")
  {
    auto created = con->Query(
      "CREATE MACRO iceberg_manifests(p, snapshot_from_id := NULL) AS TABLE "
      "SELECT path, CASE WHEN content = 1 THEN 99 ELSE partition_spec_id END AS partition_spec_id "
      "FROM system.main.iceberg_manifests(p, snapshot_from_id := snapshot_from_id)");
    REQUIRE_FALSE(created->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO TABLE iceberg_manifests"); };
    check_positions(v2_path);
  }

  SECTION("lower cannot disguise a Puffin deletion vector as Parquet")
  {
    REQUIRE_FALSE(con->Query("CREATE MACRO lower(s) AS 'parquet'")->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO lower"); };
    check_positions(dv_path);
  }

  SECTION("read_avro cannot move an equality delete to another partition")
  {
    auto created = con->Query(R"(
      CREATE MACRO read_avro(p) AS TABLE
      SELECT * REPLACE (struct_update(data_file, "partition" :=
        CASE WHEN data_file.content = 2 THEN {'region': 'B'} ELSE data_file."partition" END
      ) AS data_file) FROM system.main.read_avro(p)
    )");
    REQUIRE_FALSE(created->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO TABLE read_avro"); };
    check_regions();
  }

  SECTION("avro_metadata cannot turn a partition-scoped equality delete into a global one")
  {
    auto created = con->Query(
      "CREATE MACRO avro_metadata(p) AS TABLE "
      "SELECT key, CASE WHEN key = 'partition-spec' THEN '[]' ELSE value END AS value "
      "FROM system.main.avro_metadata(p)");
    REQUIRE_FALSE(created->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO TABLE avro_metadata"); };
    check_regions();
  }

  SECTION("struct_pack cannot substitute a manifest with different partition values")
  {
    // The unlisted m1.avro and d1.avro/e1.avro record the same files in different partitions.
    // Reading them instead of m[1].avro and d[1].avro/e[1].avro brings back counts 2 and 4.
    auto created = con->Query(
      "CREATE MACRO struct_pack(filename := NULL) AS "
      "system.main.struct_pack(filename := replace(filename, '[1]', '1'))");
    REQUIRE_FALSE(created->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO struct_pack"); };
    auto const scan = [&](char const* name) { return pinned_scan(sequence_lineage_fixture(name)); };
    SECTION("position deletes")
    {
      expect_iceberg_rows(
        "SELECT count FROM " + scan("position_pattern"), gpu_route::gpu, {{"1"}, {"3"}, {"5"}});
    }
    SECTION("equality deletes")
    {
      expect_equality_rows("SELECT count FROM " + scan("equality_pattern"), {{"1"}, {"3"}, {"5"}});
    }
    SECTION("a partition supplies the missing column")
    {
      // The unlisted manifest has no partition fields. Trusting it yields NULL instead of 42.
      expect_iceberg_schema_refusal(
        "SELECT fruit, count FROM " + scan("missing_pattern"),
        sirius::op::scan::verdict_reason::iceberg_schema_missing_field,
        "does not carry the table's current schema (no match for count#2)",
        {{"apple", "42"}, {"banana", "42"}, {"cherry", "42"}});
    }
  }

  SECTION("manifest queries bind the reader, its arguments and field access to built-ins")
  {
    auto const [name, definition] = GENERATE(table<std::string, std::string>({
      {"TABLE read_avro", "read_avro(p, union_by_name := false) AS TABLE SELECT 1 AS status"},
      {"list_value", "list_value(a) AS system.main.list_value('missing-list.avro')"},
      {"struct_pack",
       "struct_pack(filename := NULL) AS "
       "system.main.struct_pack(filename := 'missing-struct.avro')"},
      {"struct_extract", "struct_extract(s, k) AS NULL"},
    }));
    CAPTURE(name);
    REQUIRE_FALSE(con->Query("CREATE MACRO " + definition)->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO " + name); };

    SECTION("partition-scoped equality deletes") { check_regions(); }
    SECTION("Puffin deletion vectors") { check_positions(dv_path); }
    SECTION("two data manifests of the same spec read with union_by_name")
    {
      auto const path = sequence_lineage_fixture("partition_v1_manifest");
      expect_iceberg_rows("SELECT count FROM " + pinned_scan(path),
                          gpu_route::gpu,
                          {{"1"}, {"3"}, {"4"}, {"5"}, {"6"}, {"7"}, {"8"}, {"9"}, {"10"}});
    }
    SECTION("only one of two equality deletes overlaps the data key ranges")
    {
      // Losing the optional bounds read leaves the rows unchanged but loads both deletes.
      auto const path = equality_fixture("iceberg_v2_eq_key_ranges");
      expect_equality_rows(
        "SELECT id FROM iceberg_scan('" + path + "', snapshot_from_id = 8800000000000011)",
        {{"1"}, {"3"}, {"4"}, {"6"}},
        1);
    }
    SECTION("missing fields with defaults require proof of an empty partition")
    {
      expect_iceberg_rows(
        "SELECT * FROM " + pinned_scan(evolved_fields_path),
        gpu_route::gpu,
        {{"1.5", "1", "NULL", "7"}, {"NULL", "3", "NULL", "7"}, {"5.5", "5", "NULL", "7"}});
    }
  }

  SECTION("a unary minus macro cannot change the absent V2 vector offsets")
  {
    REQUIRE_FALSE(con->Query("CREATE MACRO \"-\"(x) AS 'invalid offset'")->HasError());
    absl::Cleanup drop = [&] { con->Query("DROP MACRO \"-\""); };
    check_positions(v2_path);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg inventory query failure and missing result after successful bind",
                 "[integration][iceberg][verdict]")
{
  auto scan = pinned_scan(v1_path);
  auto mode = GENERATE(std::string("fail"), std::string("missing"));
  REQUIRE_FALSE(con->Query("SET sirius_test_inject_iceberg_discovery='" + mode + "'")->HasError());
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows("SELECT fruit, count FROM " + scan,
                      gpu_route::plan_fallback,
                      {{"apple", "1"}, {"banana", "2"}, {"cherry", "3"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  check_missing_evidence(before, after);
  CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks);
  CHECK(after.iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  auto result = con->Query("SELECT fruit, count FROM " + scan);
  REQUIRE(result->HasError());
  CHECK(result->GetError().find(
          mode == "fail" ? "the iceberg delete probe could not read this table's metadata "
                           "(injected inventory query failure)"
                         : "the iceberg delete probe returned no rows") != std::string::npos);
}

TEST_CASE_METHOD(
  GPUExecutionIcebergFixture,
  "Iceberg supplied discovery owns fresh payloads across QueryEnd and transaction boundaries",
  "[integration][iceberg][verdict]")
{
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto inventory =
    sirius::op::scan::read_delete_inventory(*con->context, v2_path, fixture_snapshot(v2_path));
  REQUIRE(inventory.inventory);
  CHECK(inventory.equality_count == 0);
  duckdb::Connection sibling(*con->context->db);
  REQUIRE_FALSE(sibling.Query("SELECT 1")->HasError());
  auto discovery = sirius::op::scan::discover_from_manifests(
    *con->context, v2_path, std::move(*inventory.inventory));
  auto ioctx = sirius::test::make_test_local_ioctx();
  auto data  = sirius::op::scan::load_delete_payload(*con->context, v2_path, ioctx, discovery);
  REQUIRE(data);
  REQUIRE(data->positional_deletes.size() == 1);
  CHECK(data->positional_deletes.begin()->second == std::vector<int64_t>{1, 3});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks + 1);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads + 1);
  REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
  auto cached = sirius::op::scan::load_delete_payload(*con->context, v2_path, ioctx, discovery);
  auto hit    = sirius::op::scan::load_delete_payload(*con->context, v2_path, ioctx, discovery);
  CHECK(cached != hit);
  CHECK(cached->positional_deletes == data->positional_deletes);
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        after.iceberg_manifest_walks);
  REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Two directly built Iceberg scans own distinct inventories through lowering",
                 "[integration][iceberg][verdict]")
{
  REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
  auto second = (get_project_root() / "test/cpp/integration/data/iceberg_v3_dv_replaced").string();
  struct probe_generator : sirius::planner::sirius_physical_plan_generator {
    using sirius_physical_plan_generator::create_plan;
    using sirius_physical_plan_generator::sirius_physical_plan_generator;
  } generator(*con->context, sirius::planner::scan_contract_provenance{std::nullopt, 19});
  auto before = sirius::test::get_transparent_execution_stats(*con);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> root;
  for (auto const& table : {v2_path, second}) {
    auto logical = con->ExtractPlan("SELECT fruit, count FROM " + pinned_scan(table));
    auto* get    = logical.get();
    while (get->type != duckdb::LogicalOperatorType::LOGICAL_GET)
      get = get->children.front().get();
    auto node  = generator.create_plan(get->Cast<duckdb::LogicalGet>());
    auto* scan = node.get();
    while (scan->type != sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN)
      scan = scan->children.front().get();
    auto& source = scan->Cast<sirius::op::sirius_physical_table_scan>();
    REQUIRE(source.delete_inventory);
    REQUIRE_FALSE(source.delete_inventory->entries.empty());
    REQUIRE_FALSE(source.pre_declined);
    if (!root) root = duckdb::make_uniq<sirius::op::sirius_physical_union>(node->types, 10);
    root->children.push_back(std::move(node));
  }
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks + 2);
  generator.insert_gpu_pipeline_operators(root);
  std::map<std::string, std::unordered_map<std::string, std::vector<int64_t>>> payloads;
  std::function<void(sirius::op::sirius_physical_operator&)> visit = [&](auto& node) {
    if (node.type == sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) {
      auto const& info = dynamic_cast<sirius::op::scan::iceberg_ingestible_table_info const&>(
        node.template Cast<sirius::op::scan::sirius_gpu_scan_operator>()
          .get_ingestible()
          .table_info());
      REQUIRE(info.delete_data);
      payloads.emplace(info.table_path, info.delete_data->positional_deletes);
    }
    for (auto& child : node.children)
      visit(*child);
  };
  visit(*root);
  REQUIRE(payloads.size() == 2);
  REQUIRE(payloads.at(v2_path).size() == 1);
  CHECK(payloads.at(v2_path).begin()->second == std::vector<int64_t>{1, 3});
  REQUIRE(payloads.at(second).size() == 1);
  CHECK(payloads.at(second).begin()->second == std::vector<int64_t>{1, 3});
  CHECK(payloads.at(v2_path).begin()->first != payloads.at(second).begin()->first);
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks + 2);
  root.reset();
  REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Sibling QueryEnd between certify and lowering does not discard node inventory",
                 "[integration][iceberg][verdict]")
{
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto counters = state->physical_counters();
  auto query    = "SELECT fruit, count FROM " + pinned_scan(v2_path);
  duckdb::Connection sibling(*con->context->db);
  REQUIRE_FALSE(sibling.Query("SET gpu_execution=false")->HasError());
  size_t pauses                       = 0;
  counters->after_certify_for_testing = [&] {
    ++pauses;
    REQUIRE_FALSE(sibling.Query("SELECT 1")->HasError());
  };
  auto reset  = reset_after_test(counters->after_certify_for_testing);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  expect_iceberg_rows(
    query, gpu_route::gpu, {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(pauses == 1 + after.execution_rebuilds - before.execution_rebuilds);
  CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks + pauses);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg early checks preserve order without a manifest walk",
                 "[integration][iceberg][verdict]")
{
  REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
  auto which   = GENERATE(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
  auto logical = con->ExtractPlan("SELECT fruit, count FROM " + pinned_scan(v1_path));
  auto* node   = logical.get();
  while (node->type != duckdb::LogicalOperatorType::LOGICAL_GET)
    node = node->children.front().get();
  auto& get       = node->Cast<duckdb::LogicalGet>();
  using reason    = sirius::op::scan::verdict_reason;
  reason expected = reason::none;
  switch (which) {
    case 1:
      get.parameters.clear();
      expected = reason::iceberg_no_table_path;
      break;
    case 2:
      get.parameters[0] = duckdb::Value::INTEGER(42);
      expected          = reason::iceberg_table_path_not_string;
      break;
    case 3:
      get.parameters[0] = duckdb::Value("");
      expected          = reason::iceberg_table_path_empty;
      break;
    case 4:
      get.named_parameters["version"] = duckdb::Value("1");
      expected                        = reason::iceberg_selector_not_snapshot_id;
      break;
    case 5:
      get.named_parameters["allow_moved_paths"] = duckdb::Value::BOOLEAN(true);
      expected                                  = reason::iceberg_moved_paths;
      break;
    case 6: {
      auto entry = get.named_parameters.find("snapshot_from_id");
      REQUIRE(entry != get.named_parameters.end());
      get.named_parameters.erase(entry);
      get.function.get_bind_info = nullptr;
      expected                   = reason::iceberg_no_snapshot_id;
      break;
    }
    case 7: {
      auto& bind    = get.bind_data->Cast<duckdb::MultiFileBindData>();
      auto& columns = bind.reader_bind.schema.empty() ? bind.columns : bind.reader_bind.schema;
      REQUIRE_FALSE(columns.empty());
      columns.front().identifier = duckdb::Value::INTEGER(100);
      expected                   = reason::iceberg_field_id_gap;
      break;
    }
    case 8:
      get.named_parameters["snapshot_from_id"] = duckdb::Value("not-an-integer");
      expected                                 = reason::iceberg_snapshot_id_not_integer;
      break;
    case 9: expected = reason::interface_unavailable; break;
    case 10: {
      auto& bind    = get.bind_data->Cast<duckdb::MultiFileBindData>();
      auto& columns = bind.reader_bind.schema.empty() ? bind.columns : bind.reader_bind.schema;
      REQUIRE_FALSE(columns.empty());
      std::function<void(std::vector<duckdb::MultiFileColumnDefinition>&)> clear_ids =
        [&](auto& fields) {
          for (auto& field : fields) {
            field.identifier = duckdb::Value();
            clear_ids(field.children);
          }
        };
      clear_ids(columns);
      expected = reason::iceberg_table_schema_no_field_ids;
      break;
    }
    case 11:
      // Explicitly selecting a snapshot cannot establish which table owns it.
      get.function.get_bind_info = nullptr;
      expected                   = reason::iceberg_no_snapshot_id;
      break;
    case 12:
      get.named_parameters["snapshot_from_id"] = duckdb::Value::UBIGINT(42);
      expected                                 = reason::evidence_missing;
      break;
  }
  auto before = sirius::test::get_transparent_execution_stats(*con);
  sirius::planner::scan_contract_provenance provenance;
  duckdb::DuckDB isolated(nullptr);
  duckdb::Connection no_state(isolated);
  // Invalid argument shapes are rejected by DuckDB's binder in SQL; mutate a successfully
  // bound GET to exercise Sirius's own ordered guards. Check 9 needs a context without Sirius.
  auto result = sirius::planner::registered_iceberg_decline_reason(
    get, which == 9 ? *no_state.context : *con->context, provenance);
  // A non-contiguous field-id space is valid for the field-ID mapper: a dropped and
  // re-added field is resolved by ID and materialized as a missing/default value. The old
  // name-based path rejected this at the early guard, so keep the regression as an admission
  // check rather than requiring a stale field-id-gap refusal.
  if (which == 7) {
    CHECK_FALSE(result.decline);
    CHECK(result.inventory);
    CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
          before.iceberg_manifest_walks + 1);
    CHECK_FALSE(provenance.budget.time_exceeded());
    CHECK_FALSE(provenance.budget.bytes_exceeded());
    return;
  }
  REQUIRE(result.decline);
  CHECK(result.decline->reason == expected);
  std::vector<std::string> const texts{"called without a table path",
                                       "table path is not a string",
                                       "table path is empty",
                                       "was given 'version'",
                                       "was given 'allow_moved_paths'",
                                       "did not publish a committed snapshot identity",
                                       "gap in its Iceberg field ids",
                                       "snapshot_from_id is not an integer",
                                       "could not acquire the Sirius context",
                                       "table schema has no complete field-id mapping",
                                       "did not publish a committed snapshot identity",
                                       "disagrees with the bound Iceberg snapshot"};
  CHECK(result.decline->text.find(texts.at(which - 1)) != std::string::npos);
  CHECK(result.decline->verdict == (which == 9 || which == 12
                                      ? sirius::op::scan::eligibility_verdict::incomplete
                                      : sirius::op::scan::eligibility_verdict::unsupported));
  CHECK_FALSE(result.inventory);
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks);
  CHECK_FALSE(provenance.budget.time_exceeded());
  CHECK_FALSE(provenance.budget.bytes_exceeded());
}

namespace {
std::string inventory_fixture(char const* name)
{
  static sirius::test::scratch_dir generated("iceberg_inventory");
  auto const* root = std::getenv("SIRIUS_ICEBERG_INVENTORY_FIXTURES");
  if (!root) {
    static bool ready = [] {
      auto quote = [](std::string const& value) {
        std::string result = "'";
        for (char c : value)
          result += c == '\'' ? "'\\''" : std::string(1, c);
        return result + "'";
      };
      auto script = get_project_root() / "test/cpp/integration/data/generate_inventory_fixtures.py";
      auto command =
        "python3 -B " + quote(script.string()) + " " + quote(generated.path().string());
      REQUIRE(std::system(command.c_str()) == 0);
      return true;
    }();
    (void)ready;
  }
  auto path = (root ? fs::path(root) : generated.path()) / name;
  REQUIRE(fs::exists(path / "metadata/v1.metadata.json"));
  return path.string();
}
}  // namespace

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg deletion vector and equality delete apply to one data file",
                 "[integration][iceberg]")
{
  // The vector removes banana and date by position; a later equality delete removes cherry.
  // A table with equality deletes loads its vectors eagerly, beside the delete tables.
  auto path = inventory_fixture("equality_dv");
  expect_equality_rows("SELECT fruit, count FROM " + pinned_scan(path) + " ORDER BY count;",
                       {{"apple", "1"}, {"elderberry", "5"}},
                       2);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg equality rejection precedes a malformed live deletion vector",
                 "[integration][iceberg][verdict]")
{
  auto path = inventory_fixture("equality_bad_dv");
  auto scan = pinned_scan(path);
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  // The equality delete beside the vector is refused at the plan gate, here by a row ceiling it
  // exceeds. That happens before the vector's manifest is expanded and its descriptor read.
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset    = reset_after_test(counters->statement_equality_limit_for_testing);
  counters->statement_equality_limit_for_testing = 0;
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query("SELECT fruit, count FROM " + scan);
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("0 rows per statement"));
  auto after  = sirius::test::get_transparent_execution_stats(*con);
  auto reason = static_cast<std::size_t>(sirius::op::scan::verdict_reason::iceberg_equality_budget);
  CHECK(after.semantic_declines[reason] == before.semantic_declines[reason] + 1);
  CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks + 1);
  CHECK(after.iceberg_dv_manifest_reads == before.iceberg_dv_manifest_reads);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg successful zero-row inventory is supported",
                 "[integration][iceberg][verdict]")
{
  auto path   = inventory_fixture("empty");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto inventory =
    sirius::op::scan::read_delete_inventory(*con->context, path, fixture_snapshot(path));
  REQUIRE(inventory.inventory);
  CHECK(inventory.equality_count == 0);
  CHECK(inventory.inventory->entries.empty());
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks + 1);
  // Preserve a bound GET instead of letting DuckDB replace the zero-row scan by EMPTY_RESULT.
  REQUIRE_FALSE(con->Query("PRAGMA disable_optimizer")->HasError());
  auto logical = con->ExtractPlan("SELECT fruit, count FROM " + pinned_scan(path));
  auto* get    = logical.get();
  while (get->type != duckdb::LogicalOperatorType::LOGICAL_GET) {
    REQUIRE_FALSE(get->children.empty());
    get = get->children.front().get();
  }
  sirius::planner::scan_contract_provenance provenance;
  before      = sirius::test::get_transparent_execution_stats(*con);
  auto result = sirius::planner::registered_iceberg_decline_reason(
    get->Cast<duckdb::LogicalGet>(), *con->context, provenance);
  CHECK_FALSE(result.decline);
  REQUIRE(result.inventory);
  CHECK(result.inventory->entries.empty());
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks + 1);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "SQL multi-Iceberg replan runs on the GPU",
                 "[integration][iceberg][verdict][iceberg_multiscan]")
{
  auto query = "SELECT a.count, b.count FROM " + pinned_scan(v1_path) + " a JOIN " +
               pinned_scan(v2_path) + " b ON a.count=b.count";
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  expect_iceberg_rows(query, gpu_route::gpu, {{"1", "1"}, {"3", "3"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Iceberg later schema evolution follows a successfully decoded file",
                 "[integration][iceberg][verdict]")
{
  auto query = "SELECT id, value FROM " + pinned_scan(inventory_fixture("schema_later"));
  sirius::test::scoped_setting one_byte_scan_batch(*con, "scan_task_batch_size", 1);
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto counters = state->physical_counters();
  auto reset    = reset_after_test(counters->parquet_phase_for_testing);
  std::mutex mutex;
  std::condition_variable changed;
  bool held = false, decoded = false, observed = false;
  counters->parquet_phase_for_testing = [&](std::string const& file, bool footer) {
    std::unique_lock lock(mutex);
    if (footer && file.find("z_bad.parquet") != std::string::npos) {
      held = true;
      changed.notify_all();
      if (!changed.wait_for(lock, std::chrono::seconds(20), [&] { return decoded; }))
        throw std::runtime_error(
          "valid Iceberg file did not decode while old-schema footer was held");
    } else if (!footer && file.find("a_good.parquet") != std::string::npos) {
      if (!changed.wait_for(lock, std::chrono::seconds(20), [&] { return held; }))
        throw std::runtime_error("old-schema Iceberg footer was not held");
      observed = decoded = true;
      changed.notify_all();
    }
  };
  // Field-ID mapping resolves the two physical schemas by field ID before
  // visibility/filter/projection, so the later file is a supported GPU evolution case rather than a
  // late schema refusal.
  expect_iceberg_rows(
    query, gpu_route::gpu, {{"1", "old_a"}, {"2", "old_b"}, {"3", "new_c"}, {"4", "new_d"}});
  CHECK(observed);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "A deletion vector whose manifest records a lower-case format applies on the GPU",
                 "[integration][iceberg][deletion_vector]")
{
  // Read as a Parquet position-delete file, the Puffin sidecar fails to open at run time.
  expect_iceberg_rows("SELECT fruit, count FROM " +
                        pinned_scan(inventory_fixture("dv_lowercase_format")) + " ORDER BY count",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Qualifying DV work starts on workers after lowering and before decode",
                 "[integration][scan_preparation][iceberg][deferred]")
{
  auto table    = inventory_fixture("dv_bounded");
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto owner    = std::this_thread::get_id();
  bool lowered  = false;
  std::atomic<bool> dv_finished = false, order_ok = true;
  std::atomic<size_t> reads = 0, decodes = 0;
  std::thread::id reader;
  auto reset = reset_after_test(counters->iceberg_preparation_route_for_testing,
                                counters->iceberg_dv_phase_for_testing,
                                counters->parquet_phase_for_testing);
  counters->iceberg_preparation_route_for_testing = [&](auto, bool deferred) {
    CHECK(std::this_thread::get_id() == owner);
    REQUIRE(deferred);
    CHECK(reads == 0);
    lowered = true;
  };
  counters->iceberg_dv_phase_for_testing = [&](auto const&, bool start) {
    if (start) {
      if (!lowered) order_ok = false;
      ++reads;
      reader = std::this_thread::get_id();
    } else
      dv_finished = true;
  };
  counters->parquet_phase_for_testing = [&](auto const&, bool footer) {
    if (!footer) {
      if (!dv_finished) order_ok = false;
      ++decodes;
    }
  };
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(table),
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  CHECK(reads == 1);
  CHECK(order_ok);
  CHECK(decodes > 0);
  CHECK(reader != owner);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "A deletion vector larger than one host block is applied on the GPU",
                 "[integration][scan_preparation][iceberg][deferred]")
{
  // 140,000 deleted positions take 1.12 MB: two blocks of the 1 MiB host pool, which stop being
  // neighbours once the pool has been used. `scattered` supplies 4 KiB blocks with gaps instead,
  // so the 21 KB Puffin blob spans several blocks too.
  auto scattered = GENERATE(false, true);
  auto table     = inventory_fixture("dv_two_blocks");
  auto counters  = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  preparation_test_state observed(counters, scattered ? std::optional<bool>(true) : std::nullopt);
  if (scattered) {
    observed.provider->grant_bytes          = 8 * 1024 * 1024;
    observed.provider->quantum              = 4096;
    observed.provider->seen->scatter_blocks = true;
  }
  // Two statements: a fresh pool hands the first one adjacent blocks. The second reads the
  // deletes through row lineage. Applying only the first block of positions leaves 18,928 rows.
  for (auto const* column : {"count", "file_row_number"}) {
    auto const value = std::string(column);
    expect_iceberg_rows("SELECT count(*), sum(" + value + "), min(" + value + "), max(" + value +
                          ") FROM " + pinned_scan(table),
                        gpu_route::gpu,
                        {{"10000", "749925000", "0", "149985"}});
  }
  REQUIRE(observed.routes.size() == 2);
  CHECK(observed.routes.front().second);
  CHECK(observed.routes.back().second);
  CHECK(observed.reads_started.size() == 2);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Unsuccessful HOST admission selects legacy without rejecting the scan",
                 "[integration][scan_preparation][iceberg][admission]")
{
  auto fault            = GENERATE(0, 1, 2);
  auto provider         = std::make_shared<sirius::scan_manager::test::test_reservation_provider>();
  provider->grant_bytes = fault == 1 ? 1 : 1024 * 1024;
  provider->return_null = fault == 0;
  provider->seen->fail_allocation = fault == 2;
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset    = reset_after_test(counters->preparation_provider_for_testing,
                                counters->iceberg_preparation_route_for_testing);
  size_t legacy = 0;
  counters->preparation_provider_for_testing      = provider;
  counters->iceberg_preparation_route_for_testing = [&](auto, bool deferred) {
    CHECK_FALSE(deferred);
    ++legacy;
    CHECK(provider->outstanding() == 0);
  };
  auto table = inventory_fixture("dv_bounded");
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(table),
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  CHECK(legacy > 0);

  CHECK(provider->seen->requests == legacy);
  CHECK(provider->outstanding() == 0);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Execution allocation failure keeps its resource cause and existing replay policy",
                 "[integration][scan_preparation][iceberg][resource]")
{
  auto fallback = GENERATE(false, true);
  sirius::test::scoped_setting fallback_setting(*con, "enable_duckdb_fallback", fallback);
  auto provider         = std::make_shared<sirius::scan_manager::test::test_reservation_provider>();
  provider->grant_bytes = 1024 * 1024;
  auto counters         = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset            = reset_after_test(counters->preparation_provider_for_testing,
                                counters->iceberg_dv_phase_for_testing);
  counters->preparation_provider_for_testing = provider;
  counters->iceberg_dv_phase_for_testing     = [&](auto const&, bool start) {
    if (start) provider->seen->fail_allocation = true;
  };
  auto table  = inventory_fixture("dv_bounded");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table));
  REQUIRE(result);
  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto cause = static_cast<size_t>(sirius::transparent::late_failure_cause::resource);
  CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
  CHECK(after.late_replays[cause] == before.late_replays[cause] + (fallback ? 1 : 0));
  if (fallback) {
    REQUIRE_FALSE(result->HasError());
    CHECK(result->RowCount() == 3);
  } else {
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("preparation backing allocation failed") != std::string::npos);
  }
  CHECK(provider->outstanding() == 0);
  CHECK(provider->seen->allocated_bytes == 0);
  provider->seen->fail_allocation        = false;
  counters->iceberg_dv_phase_for_testing = {};
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(table),
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "First files decode while the third DV is still being prepared",
                 "[integration][scan_preparation][iceberg][overlap]")
{
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  sirius::test::scoped_setting one_byte_scan_batch(*con, "scan_task_batch_size", 1);
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  std::mutex mutex;
  std::condition_variable changed;
  std::set<std::string> earlier_files;
  bool overlapped = false;
  auto reset =
    reset_after_test(counters->iceberg_dv_phase_for_testing, counters->parquet_phase_for_testing);
  counters->iceberg_dv_phase_for_testing = [&](std::string const& file, bool start) {
    if (!start || !file.ends_with("c.puffin")) return;
    std::unique_lock lock(mutex);
    if (!changed.wait_for(
          lock, std::chrono::seconds(20), [&] { return earlier_files.size() >= 2; }))
      throw std::runtime_error("earlier files did not decode before the third DV resumed");
    overlapped = true;
  };
  counters->parquet_phase_for_testing = [&](std::string const& file, bool footer) {
    if (footer || file.ends_with("c.parquet")) return;
    std::lock_guard lock(mutex);
    earlier_files.insert(file);
    changed.notify_all();
  };
  std::vector<std::vector<std::string>> expected;
  for (int i = 0; i < 3; ++i)
    for (auto row : std::vector<std::vector<std::string>>{
           {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}})
      expected.push_back(std::move(row));
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_three")),
                      gpu_route::gpu,
                      expected);
  CHECK(overlapped);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Default preparation coalesces files while a later footer is delayed",
                 "[integration][scan_preparation][iceberg][default_residence]")
{
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  preparation_test_state observed(counters);
  std::mutex mutex;
  std::condition_variable changed;
  bool earlier_decoded = false, decoded_while_held = false, held_footer = false;
  auto reset                          = reset_after_test(counters->parquet_phase_for_testing);
  counters->parquet_phase_for_testing = [&](std::string const& file, bool footer) {
    std::unique_lock lock(mutex);
    if (footer && file.ends_with("c.parquet")) {
      held_footer = true;
      decoded_while_held =
        changed.wait_for(lock, std::chrono::milliseconds(50), [&] { return earlier_decoded; });
    } else if (!footer && !file.ends_with("c.parquet")) {
      earlier_decoded = true;
      changed.notify_all();
    }
  };
  std::vector<std::vector<std::string>> expected;
  for (int i = 0; i < 3; ++i)
    for (auto row : std::vector<std::vector<std::string>>{
           {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}})
      expected.push_back(std::move(row));
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_three")),
                      gpu_route::gpu,
                      expected);
  CHECK(held_footer);
  CHECK_FALSE(decoded_while_held);
  REQUIRE(observed.routes.size() == 1);
  CHECK(observed.routes.front().second);
  auto publication = observed.publication();
  CHECK(publication.partial_emissions == 0);
  auto policy = sirius::scan_manager::preparation_config{}.resolve(1).partial_batch;
  REQUIRE(policy);
  CHECK(policy->max_residence == std::chrono::seconds(2));
  CHECK(publication.max_residence == std::chrono::microseconds(0));
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "A statement admits all DV scans once or keeps all legacy and releases idle plans",
                 "[integration][scan_preparation][iceberg][statement_admission]")
{
  auto limit            = GENERATE(7u, 8u);
  auto provider         = std::make_shared<sirius::scan_manager::test::test_reservation_provider>();
  provider->grant_bytes = 1024 * 1024;
  auto counters         = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto reset            = reset_after_test(counters->preparation_provider_for_testing,
                                counters->statement_dv_limit_for_testing);
  counters->preparation_provider_for_testing = provider;
  counters->statement_dv_limit_for_testing   = limit;
  auto first                                 = inventory_fixture("dv_bounded");
  REQUIRE_FALSE(con->Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
  auto second = inventory_fixture("dv_three");
  struct probe_generator : sirius::planner::sirius_physical_plan_generator {
    using sirius_physical_plan_generator::create_plan;
    using sirius_physical_plan_generator::sirius_physical_plan_generator;
  } generator(*con->context, sirius::planner::scan_contract_provenance{std::nullopt, 19});
  auto before = sirius::test::get_transparent_execution_stats(*con);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> root;
  for (auto const& table : {first, second}) {
    auto logical = con->ExtractPlan("SELECT fruit, count FROM " + pinned_scan(table));
    auto* get    = logical.get();
    while (get->type != duckdb::LogicalOperatorType::LOGICAL_GET)
      get = get->children.front().get();
    auto node  = generator.create_plan(get->Cast<duckdb::LogicalGet>());
    auto* scan = node.get();
    while (scan->type != sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN)
      scan = scan->children.front().get();
    auto& source = scan->Cast<sirius::op::sirius_physical_table_scan>();
    REQUIRE(source.delete_inventory);
    REQUIRE_FALSE(source.delete_inventory->entries.empty());
    REQUIRE_FALSE(source.pre_declined);
    if (!root) root = duckdb::make_uniq<sirius::op::sirius_physical_union>(node->types, 10);
    root->children.push_back(std::move(node));
  }
  CHECK(sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks ==
        before.iceberg_manifest_walks + 2);
  generator.insert_gpu_pipeline_operators(root);

  size_t found = 0;
  std::shared_ptr<sirius::scan_manager::preparation_admission> admission;
  std::function<void(sirius::op::sirius_physical_operator&)> visit = [&](auto& node) {
    if (node.type == sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) {
      auto const& info = dynamic_cast<sirius::op::scan::iceberg_ingestible_table_info const&>(
        node.template Cast<sirius::op::scan::sirius_gpu_scan_operator>()
          .get_ingestible()
          .table_info());
      ++found;
      CHECK(bool(info.deferred) == (limit == 8));
      if (info.deferred) {
        if (!admission) admission = info.deferred->admission();
        CHECK(info.deferred->admission() == admission);
      } else {
        REQUIRE(info.delete_data);
        CHECK_FALSE(info.delete_data->positional_deletes.empty());
      }
    }
    for (auto& child : node.children)
      visit(*child);
  };
  visit(*root);
  CHECK(found == 2);

  CHECK(provider->seen->requests == (limit == 8 ? 1 : 0));
  CHECK(provider->outstanding() == (limit == 8 ? 1 : 0));
  admission.reset();
  root.reset();
  CHECK(provider->outstanding() == 0);
  CHECK(provider->seen->allocated_bytes == 0);
  REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
}

TEST_CASE_METHOD(
  GPUExecutionIcebergFixture,
  "A later DV attempt installation failure releases the consumed statement admission",
  "[integration][scan_preparation][iceberg]")
{
  using namespace sirius::op::scan;
  using namespace sirius::scan_manager;
  auto first  = inventory_fixture("dv_bounded");
  auto second = inventory_fixture("dv_three");
  sirius::test::scoped_setting disable_gpu(*con, "gpu_execution", false);
  auto state = sirius::test::get_registered_sirius_context(*con);
  preparation_test_state observed(state->physical_counters(), true);
  sirius::scan_manager::test::test_reservation_provider installed_provider;
  installed_provider.grant_bytes = 64 * 1024;
  auto const sql                 = "SELECT fruit,count FROM " + pinned_scan(first) +
                   " UNION ALL SELECT fruit,count FROM " + pinned_scan(second);
  {
    duckdb::SiriusContext::StandaloneQueryScope window(
      *state, *con->context, "dv_partial_installation");
    sirius::test::with_initialized_engine(
      *con,
      sql,
      [&](sirius::sirius_engine& engine) {
        std::vector<iceberg_gpu_ingestible*> scans;
        for (auto const& pipeline : engine.new_scheduled) {
          auto* scan = dynamic_cast<sirius_gpu_scan_operator*>(pipeline->get_source().get());
          if (!scan) continue;
          if (auto* iceberg = dynamic_cast<iceberg_gpu_ingestible*>(&scan->get_ingestible()))
            scans.push_back(iceberg);
        }
        REQUIRE(scans.size() == 2);
        REQUIRE(scans.front() != scans.back());
        auto first_plan =
          dynamic_cast<iceberg_ingestible_table_info const&>(scans.front()->table_info()).deferred;
        auto second_plan =
          dynamic_cast<iceberg_ingestible_table_info const&>(scans.back()->table_info()).deferred;
        REQUIRE(first_plan);
        REQUIRE(second_plan);
        REQUIRE_FALSE(first_plan->files().empty());
        REQUIRE_FALSE(second_plan->files().empty());
        REQUIRE(first_plan->admission() == second_plan->admission());
        auto admission = first_plan->admission();
        REQUIRE(admission);
        REQUIRE(observed.provider->seen->requests == 1);
        REQUIRE(observed.provider->outstanding() == 1);
        auto installed_ledger = std::make_shared<preparation_ledger>(installed_provider);
        auto envelope         = scan_envelope{{{{8, 8, 16}, 20}}, {}, true};
        REQUIRE(installed_ledger
                  ->admit(std::array{envelope}, memory_space_id(cucascade::memory::Tier::HOST, 0))
                  .deferred);
        REQUIRE_NOTHROW(scans.back()->attach_preparation_ledger(installed_ledger));
        CHECK_THROWS_WITH(engine.execute(), "DV preparation attempt already started");
        CHECK_THROWS_AS(admission->consume(), std::logic_error);
        CHECK(installed_ledger.use_count() == 1);
        CHECK(observed.reads_started.empty());
        CHECK(first_plan->files().empty());
        CHECK(second_plan->files().empty());
        CHECK(observed.provider->seen->allocated_bytes == 0);
        CHECK(observed.provider->outstanding() == 0);
      },
      window.query_id());
    std::move(window).finish();
  }
  CHECK(state->get_scan_manager().num_active_queries() == 0);
  CHECK(observed.provider->seen->allocated_bytes == 0);
  CHECK(observed.provider->outstanding() == 0);
  CHECK(installed_provider.outstanding() == 0);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "DV failure drains queued GPU users before releasing binding inputs",
                 "[integration][scan_preparation][iceberg][drain]")
{
  sirius::test::scoped_setting fallback(*con, "enable_duckdb_fallback", false);
  sirius::test::scoped_setting small_batch(*con, "scan_task_batch_size", 1);
  auto state                             = sirius::test::get_registered_sirius_context(*con);
  auto counters                          = state->physical_counters();
  auto reset                             = reset_after_test(counters->iceberg_dv_phase_for_testing);
  counters->iceberg_dv_phase_for_testing = [](std::string const& file, bool start) {
    if (start && file.ends_with("c.puffin"))
      throw sirius::transparent::classified_execution_error(
        sirius::transparent::late_failure_cause::reader_io, "injected DV reader failure");
  };
  auto table  = inventory_fixture("dv_three");
  auto before = sirius::test::get_transparent_execution_stats(*con);
  {
    sirius::test::scoped_recording_log_sink logs;
    auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table));
    REQUIRE(result);
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("injected DV reader failure") != std::string::npos);
    for (auto const& entry : logs.records())
      CHECK(entry.message.find("incomplete or misbound delete set") == std::string::npos);
  }
  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto cause = static_cast<size_t>(sirius::transparent::late_failure_cause::reader_io);
  CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
  CHECK(after.late_replays[cause] == before.late_replays[cause]);
  CHECK(state->get_scan_manager().num_active_queries() == 0);
  counters->iceberg_dv_phase_for_testing = {};
  auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table));
  REQUIRE(result);
  REQUIRE_FALSE(result->HasError());
  CHECK(result->RowCount() == 9);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "GPU prepared statements own and renew deferred reservations",
                 "[integration][scan_preparation][iceberg][prepared_statement]")
{
  // Submit schedules tasks immediately; keep its plan idle until Complete().
  // Restore through a separate connection because one section releases con first.
  duckdb::Connection settings(duckdb::DatabaseInstance::GetDatabase(*con->context));
  sirius::test::scoped_setting single_duckdb_thread(settings, "threads", 1);
  REQUIRE_FALSE(con->Query("SET gpu_execution=true")->HasError());
  REQUIRE_FALSE(con->Query("SET enable_duckdb_fallback=false")->HasError());
  auto provider         = std::make_shared<sirius::scan_manager::test::test_reservation_provider>();
  provider->grant_bytes = 1024 * 1024;
  auto counters         = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  std::atomic<unsigned> dv_reads{0};
  auto reset = reset_after_test(counters->preparation_provider_for_testing,
                                counters->iceberg_dv_phase_for_testing);
  counters->preparation_provider_for_testing = provider;
  counters->iceberg_dv_phase_for_testing     = [&](auto const&, bool start) {
    if (start) ++dv_reads;
  };
  auto table    = inventory_fixture("dv_bounded");
  auto sql      = "SELECT fruit, count FROM " + pinned_scan(table);
  auto before   = sirius::test::get_transparent_execution_stats(*con);
  auto prepared = con->Prepare(sql);
  REQUIRE(prepared);
  INFO((prepared->HasError() ? prepared->GetError() : ""));
  REQUIRE_FALSE(prepared->HasError());
  // Iceberg bind data is not copyable; bind through the real pending execution
  // entry so finalize can re-plan the SQL inside the statement's query context.
  duckdb::vector<duckdb::Value> parameters;
  auto pending = prepared->Submit(parameters);
  REQUIRE(pending);
  INFO((pending->HasError() ? pending->GetError() : ""));
  REQUIRE_FALSE(pending->HasError());
  auto after = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::require_transparent_execution_delta(before, after, 1, 0, 0, 0);
  REQUIRE(provider->seen->requests == 1);
  REQUIRE(provider->outstanding() == 1);
  CHECK(dv_reads == 0);

  SECTION("abandon a pending GPU plan before the next statement")
  {
    pending.reset();
    prepared.reset();
    // Closing the pending result must leave the connection ready for another statement.
    REQUIRE_FALSE(con->Query("SET gpu_execution=true")->HasError());
  }
  SECTION("rebind and execute repeatedly on GPU")
  {
    for (int i = 0; i < 2; ++i) {
      auto result = i == 0 ? std::move(pending) : prepared->Execute(parameters);
      REQUIRE(result);
      result->Complete();
      INFO((result->HasError() ? result->GetError() : ""));
      REQUIRE_FALSE(result->HasError());
      require_route(before, sirius::test::get_transparent_execution_stats(*con), gpu_route::gpu);
      CHECK(collect_rows(*result) == std::vector<std::vector<std::string>>{
                                       {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
      CHECK(provider->seen->requests == i + 1);
      CHECK(dv_reads == i + 1);
      CHECK(provider->outstanding() == 0);
      CHECK(provider->seen->allocated_bytes == 0);
      before = sirius::test::get_transparent_execution_stats(*con);
    }
    prepared.reset();
  }
  SECTION("release the final prepared handle after its connection wrapper")
  {
    con.reset();
    pending.reset();
    prepared.reset();
  }
  SECTION("abandoned materialized GPU collector does not retain its client context")
  {
    duckdb::weak_ptr<duckdb::ClientContext> weak_context = con->context;
    // Let DuckDB's executor finish initializing its collector before dropping
    // the handles; this used to expose the collector -> ClientContext cycle.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    con.reset();
    pending.reset();
    prepared.reset();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!weak_context.expired() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(weak_context.expired());
  }
  CHECK(provider->outstanding() == 0);
  CHECK(provider->seen->allocated_bytes == 0);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Connection interruption preserves cancellation and drains owned DV reads",
                 "[integration][scan_preparation][iceberg][interrupt]")
{
  auto fallback = GENERATE(false, true);
  auto deferred = GENERATE(false, true);
  sirius::test::scoped_setting fallback_setting(*con, "enable_duckdb_fallback", fallback);
  struct exact_provider : sirius::scan_manager::reservation_provider {
    sirius::scan_manager::test::test_reservation_provider provider;
    uint64_t allocation_granularity(sirius::scan_manager::memory_space_id) const override
    {
      return 1;
    }
    std::optional<sirius::scan_manager::reservation_grant> request(
      sirius::scan_manager::memory_space_id space, uint64_t bytes) override
    {
      provider.grant_bytes = bytes;
      return provider.request(space, bytes);
    }
  };
  auto provider                  = std::make_shared<exact_provider>();
  provider->provider.return_null = !deferred;
  auto state                     = sirius::test::get_registered_sirius_context(*con);
  auto counters                  = state->physical_counters();
  auto reset                     = reset_after_test(counters->preparation_provider_for_testing,
                                counters->iceberg_dv_phase_for_testing,
                                counters->parquet_phase_for_testing,
                                counters->iceberg_statement_route_for_testing,
                                counters->iceberg_preparation_route_for_testing);
  std::mutex mutex;
  std::condition_variable changed;
  bool release = false;
  std::atomic<unsigned> expected_reads{1};
  std::atomic<unsigned> started{0}, finished{0}, footers{0}, decoded{0};
  std::atomic<unsigned> routes{0};
  std::atomic<bool> actual_route_matches{true};
  counters->iceberg_statement_route_for_testing = [&](auto, auto const& decision) {
    expected_reads = deferred ? decision.n_permits : 1;
  };
  counters->iceberg_preparation_route_for_testing = [&](auto, bool actual) {
    if (actual != deferred) actual_route_matches = false;
    ++routes;
  };
  counters->preparation_provider_for_testing = provider;
  counters->iceberg_dv_phase_for_testing     = [&](auto const&, bool start) {
    if (!start) {
      ++finished;
      return;
    }
    ++started;
    std::unique_lock lock(mutex);
    changed.notify_all();
    if (!changed.wait_for(lock, std::chrono::seconds(10), [&] { return release; }))
      throw std::runtime_error("held DV read was not released");
  };
  counters->parquet_phase_for_testing = [&](auto const&, bool footer) {
    if (footer)
      ++footers;
    else
      ++decoded;
  };
  auto sql     = "SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_three"));
  auto before  = sirius::test::get_transparent_execution_stats(*con);
  auto query   = std::async(std::launch::async, [&] { return con->Query(sql); });
  auto cleanup = std::shared_ptr<void>(nullptr, [&](void*) {
    std::lock_guard lock(mutex);
    release = true;
    changed.notify_all();
  });
  {
    std::unique_lock lock(mutex);
    REQUIRE(changed.wait_for(
      lock, std::chrono::seconds(2), [&] { return started == expected_reads && started > 0; }));
  }
  con->Interrupt();
  CHECK(routes > 0);
  CHECK(actual_route_matches);
  if (deferred)
    CHECK(
      state->get_scan_manager().wait_for_preparation_error_for_testing(std::chrono::seconds(1)));
  CHECK(query.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
  CHECK(provider->provider.outstanding() == (deferred ? 1 : 0));
  CHECK(state->get_scan_manager().num_active_queries() == (deferred ? 1 : 0));
  CHECK(started == expected_reads);
  cleanup.reset();
  REQUIRE(query.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  auto result = query.get();
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(result->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
  CHECK(started == (deferred ? expected_reads.load() : 3));
  CHECK(finished == (deferred ? expected_reads.load() : 3));
  CHECK(footers == (deferred ? expected_reads.load() : 0));
  CHECK(decoded == 0);
  CHECK(provider->provider.outstanding() == 0);
  CHECK(provider->provider.seen->allocated_bytes == 0);
  CHECK(state->get_scan_manager().num_active_queries() == 0);
  auto after = sirius::test::get_transparent_execution_stats(*con);
  if (deferred) CHECK(after.executions == before.executions + 1);

  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(after.fallbacks == before.fallbacks);
  for (size_t cause = 0; cause < before.late_replays.size(); ++cause)
    CHECK(after.late_replays[cause] == before.late_replays[cause]);
  counters->iceberg_dv_phase_for_testing = {};
  counters->parquet_phase_for_testing    = {};
  expect_iceberg_rows(sql,
                      gpu_route::gpu,
                      {{"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"},
                       {"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"},
                       {"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"}});
}

TEST_CASE_METHOD(
  GPUExecutionIcebergFixture,
  "Core scan cancellation returns a DuckDB interrupt without replay and permits reuse",
  "[integration][scan_preparation][iceberg][core_interrupt]")
{
  auto fallback      = GENERATE(false, true);
  auto explicit_call = GENERATE(false, true);
  sirius::test::scoped_setting fallback_setting(*con, "enable_duckdb_fallback", fallback);
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto counters = state->physical_counters();
  preparation_test_state preparation(counters, true);
  auto reset = reset_after_test(counters->parquet_phase_for_testing);
  std::atomic<unsigned> observed{0};
  counters->parquet_phase_for_testing = [&](auto const&, bool footer) {
    if (footer) {
      ++observed;
      throw sirius::query_interrupted{};
    }
  };
  auto sql    = "SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_three"));
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query(explicit_call ? "CALL gpu_execution('" +
                                             duckdb::StringUtil::Replace(sql, "'", "''") + "')"
                                         : sql);
  REQUIRE(observed > 0);
  REQUIRE(preparation.routes.size() == 1);
  CHECK(preparation.routes.front().second);
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(result->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
  CHECK(state->get_scan_manager().num_active_queries() == 0);
  auto after = sirius::test::get_transparent_execution_stats(*con);
  if (!explicit_call) CHECK(after.executions == before.executions + 1);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(after.fallbacks == before.fallbacks);
  for (size_t cause = 0; cause < before.late_replays.size(); ++cause)
    CHECK(after.late_replays[cause] == before.late_replays[cause]);
  counters->parquet_phase_for_testing = {};
  expect_iceberg_rows(sql,
                      gpu_route::gpu,
                      {{"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"},
                       {"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"},
                       {"apple", "1"},
                       {"cherry", "3"},
                       {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Corrupt and missing DV inputs preserve diagnostics across preparation routes",
                 "[integration][scan_preparation][iceberg][route_parity]")
{
  auto missing  = GENERATE(false, true);
  auto fallback = GENERATE(false, true);
  auto table    = inventory_fixture(missing ? "dv_missing_payload" : "dv_corrupt_crc");
  auto sidecar  = table + "/data/a.puffin";
  std::string diagnostic;
  try {
    (void)sirius::op::scan::read_deletion_vector({.puffin_path           = sidecar,
                                                  .content_offset        = 4,
                                                  .content_size_in_bytes = 44,
                                                  .referenced_data_file = table + "/data/a.parquet",
                                                  .record_count         = 2});
  } catch (std::exception const& error) {
    diagnostic = error.what();
  }
  REQUIRE_FALSE(diagnostic.empty());
  CHECK(diagnostic.find(missing ? "Cannot open file" : "CRC-32 mismatch") != std::string::npos);
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto sql      = "SELECT fruit, count FROM " + pinned_scan(table);
  std::optional<std::string> cpu_error;
  std::vector<std::vector<std::string>> cpu_rows;
  if (fallback) {
    sirius::test::scoped_setting cpu(*con, "gpu_execution", false);
    auto reference = con->Query(sql);
    REQUIRE(reference);
    if (reference->HasError())
      cpu_error = reference->GetError();
    else
      cpu_rows = collect_rows(*reference);
  }
  for (bool deferred : {false, true}) {
    preparation_test_state observed(counters, deferred);
    sirius::test::scoped_setting fallback_setting(*con, "enable_duckdb_fallback", fallback);
    auto before = sirius::test::get_transparent_execution_stats(*con);
    sirius::test::scoped_recording_log_sink logs;
    auto result = con->Query(sql);
    REQUIRE(result);
    REQUIRE(observed.routes.size() == 1);
    CHECK(observed.routes.front().second == deferred);
    if (!fallback) {
      REQUIRE(result->HasError());
      CHECK(result->GetError().find(diagnostic) != std::string::npos);
    } else {
      REQUIRE(result->HasError() == bool(cpu_error));
      if (cpu_error) {
        CAPTURE(missing, fallback, deferred, result->GetError(), *cpu_error);
        // The CPU reader error, not the interrupt the failed replay raised (#2145).
        CHECK(result->GetError().find(*cpu_error) != std::string::npos);
      } else
        CHECK(observed.fetch(*result) == cpu_rows);
      bool retained = false;
      for (auto const& log : logs.records())
        retained |= log.message.find(diagnostic) != std::string::npos;
      CHECK(retained);
    }
    REQUIRE(observed.reads_started.size() == 1);
    CHECK(observed.reads_started.front() == sidecar);
    auto after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.iceberg_delete_corrupt_inputs ==
          before.iceberg_delete_corrupt_inputs + (deferred && !missing ? 1 : 0));
    CHECK(after.iceberg_delete_reader_io_failures ==
          before.iceberg_delete_reader_io_failures + (deferred && missing ? 1 : 0));
    auto cause =
      static_cast<size_t>(missing ? sirius::transparent::late_failure_cause::reader_io
                                  : sirius::transparent::late_failure_cause::physical_input);

    CHECK(after.late_failures[cause] == before.late_failures[cause] + (deferred ? 1 : 0));
    CHECK(after.late_replays[cause] == before.late_replays[cause] + (deferred && fallback ? 1 : 0));
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + (deferred && fallback ? 1 : 0));
    CHECK(after.fallbacks == before.fallbacks + (!deferred && fallback ? 1 : 0));
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Unsupported remote Puffin is declined before planning opens the sidecar",
                 "[integration][scan_preparation][iceberg][planning]")
{
  // Only the Puffin URI is remote; metadata, manifests, and data stay local so
  // discovery can complete without any network access. The unsupported scheme
  // must be rejected by the planning-only backend lookup.
  auto table    = inventory_fixture("dv_unsupported_uri");
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  size_t routes = 0;
  size_t opens  = 0;
  auto reset    = reset_after_test(counters->iceberg_preparation_route_for_testing,
                                counters->iceberg_dv_phase_for_testing);
  counters->iceberg_preparation_route_for_testing = [&](auto, bool) { ++routes; };
  counters->iceberg_dv_phase_for_testing          = [&](auto const&, bool start) {
    if (start) ++opens;
  };

  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table));
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(result->GetError().find("no planning-capable remote backend") != std::string::npos);
  CHECK(routes == 0);
  CHECK(opens == 0);

  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto reason =
    static_cast<size_t>(sirius::op::scan::verdict_reason::iceberg_puffin_uri_unsupported);
  CHECK(after.semantic_declines[reason] == before.semantic_declines[reason] + 1);
  CHECK(after.iceberg_delete_payload_loads == before.iceberg_delete_payload_loads);
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Unsupported remote Puffin for an unselected data file is ignored",
                 "[integration][scan_preparation][iceberg][planning]")
{
  auto table = inventory_fixture("dv_unused_unsupported_uri");
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  auto result = con->Query("SELECT fruit, count FROM " + pinned_scan(table));
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : ""));
  REQUIRE_FALSE(result->HasError());
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "A Puffin for an unselected data file needs no S3 credential",
                 "[integration][scan_preparation][iceberg][planning]")
{
  // The vector for an unselected data file sits under s3://, and the only secret that covers
  // it is one Sirius cannot use. The scan never opens that file, so resolving a credential
  // for it must not be what fails the statement.
  auto table = inventory_fixture("dv_unused_s3_uri");
  REQUIRE_FALSE(
    con
      ->Query("CREATE OR REPLACE SECRET unused_puffin (TYPE SIRIUS_S3, SCOPE "
              "'s3://sirius-unused-puffin/', KEY_ID 'k', SECRET 's', URL_STYLE 'vhost')")
      ->HasError());
  absl::Cleanup drop_secret = [&] { con->Query("DROP SECRET IF EXISTS unused_puffin"); };
  // The secret is the unusable one: resolving that path by itself is refused.
  CHECK_THROWS_WITH(sirius::io::s3::resolve_duckdb_s3_secret(
                      *con->context, "s3://sirius-unused-puffin/unused-sidecar.puffin", {}),
                    Catch::Matchers::ContainsSubstring("url_style='path'"));
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(table) + " ORDER BY count",
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Preparation routes preserve rows and delete payload loading",
                 "[integration][scan_preparation][iceberg][route_parity]")
{
  auto three    = GENERATE(false, true);
  auto empty    = GENERATE(false, true);
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  auto table    = inventory_fixture(three ? "dv_three" : "dv_bounded");
  auto sql = "SELECT fruit, count FROM " + pinned_scan(table) + (empty ? " WHERE count%2=0" : "");
  std::vector<std::vector<std::string>> expected;
  if (!empty)
    for (int i = 0; i < (three ? 3 : 1); ++i)
      for (auto const& row : std::vector<std::vector<std::string>>{
             {"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}})
        expected.push_back(row);
  std::sort(expected.begin(), expected.end());
  for (bool deferred : {false, true}) {
    preparation_test_state observed(counters, deferred);
    sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Submit(sql);
    REQUIRE(result);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    CHECK(observed.fetch(*result) == expected);
    REQUIRE(observed.routes.size() == 1);
    CHECK(observed.routes.front().second == deferred);
    REQUIRE(observed.admissions.size() == 1);
    CHECK(observed.admissions.front().route_reason == (deferred ? "deferred" : "host_admission"));
    CHECK(observed.reads_started.size() == (three ? 3 : 1));
    auto after = sirius::test::get_transparent_execution_stats(*con);
    require_route(before, after, gpu_route::gpu);

    CHECK(after.iceberg_manifest_walks == before.iceberg_manifest_walks + 1);
    CHECK(after.iceberg_dv_manifest_reads > before.iceberg_dv_manifest_reads);
    CHECK(after.iceberg_delete_payload_loads ==
          before.iceberg_delete_payload_loads + (three ? 3 : 1));
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Production preparation admission reports its HOST grant and scan route",
                 "[integration][scan_preparation][iceberg][prepared_admission]")
{
  auto scarce   = GENERATE(false, true);
  auto three    = GENERATE(false, true);
  auto context  = sirius::test::get_registered_sirius_context(*con);
  auto counters = context->physical_counters();
  auto dv_limit = GENERATE(std::optional<size_t>{},
                           std::optional<size_t>{0},
                           std::optional<size_t>{1},
                           std::optional<size_t>{8});
  struct config_restore {
    sirius::sirius_config& config;
    sirius::scan_manager::scan_manager_config saved;
    ~config_restore() { config.set_scan_manager_config(saved); }
  } restore{context->get_config(), context->get_config().get_scan_manager_config()};
  auto scan_config                             = restore.saved;
  scan_config.preparation.max_inflight_dv_jobs = dv_limit;
  context->get_config().set_scan_manager_config(scan_config);
  REQUIRE_FALSE(counters->preparation_provider_for_testing);
  auto spaces =
    context->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE_FALSE(spaces.empty());
  auto* space = context->get_memory_manager().get_memory_space(cucascade::memory::Tier::HOST,
                                                               spaces.front()->get_id().device_id);
  auto block  = space->get_memory_resource_of<cucascade::memory::Tier::HOST>()->get_block_size();
  auto held   = scarce ? space->make_reservation_upto(space->get_max_memory())
                       : space->make_reservation_or_null(4 * block);
  REQUIRE(held);
  REQUIRE(held->size() >= 4 * block);
  if (!scarce) held.reset();
  preparation_test_state observed(counters);
  counters->iceberg_statement_route_for_testing =
    [&, report = counters->iceberg_statement_route_for_testing](auto reason, auto const& decision) {
      held.reset();  // Restrict admission, not the subsequent GPU execution.
      report(reason, decision);
    };
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result = con->Query("SELECT count(*) FROM " +
                           pinned_scan(inventory_fixture(three ? "dv_three" : "dv_bounded")));
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : ""));
  REQUIRE_FALSE(result->HasError());
  CHECK(observed.fetch(*result) == std::vector<std::vector<std::string>>{{three ? "9" : "3"}});
  auto after = sirius::test::get_transparent_execution_stats(*con);
  require_route(before, after, gpu_route::gpu);
  REQUIRE(observed.admissions.size() == 1);
  auto const& record = observed.admissions.front();
  auto const& d      = record.decision;
  CHECK(record.route_reason == (scarce ? "host_admission" : "deferred"));
  CHECK(d.deferred == !scarce);
  CHECK(d.allocation_granularity == block);
  auto const& config    = context->get_config().get_scan_manager_config();
  auto limits           = config.preparation.resolve(config.thread_pool.num_threads);
  auto expected_permits = std::min<size_t>(three ? 3u : 1u, config.thread_pool.num_threads);
  if (limits.max_inflight_dv_jobs)
    expected_permits = std::min(expected_permits, limits.max_inflight_dv_jobs);
  CHECK(d.c_requested == d.sigma_retained + (scarce ? 1 : expected_permits) * d.w);
  CHECK(d.c_requested % d.allocation_granularity == 0);
  REQUIRE(observed.routes.size() == 1);
  CHECK(observed.routes.front().second == !scarce);

  if (!scarce) {
    CHECK(d.n_permits == expected_permits);
    CHECK(d.c_obtained == d.c_requested);
    REQUIRE(d.w > 0);
    CHECK(d.n_permits == (d.c_obtained - d.sigma_retained) / d.w);
  } else {
    CHECK(d.reason == sirius::scan_manager::admission_reason::no_grant);
    CHECK(d.c_obtained == 0);
    CHECK(d.n_permits == 0);
  }
}

TEST_CASE_METHOD(GPUExecutionIcebergFixture,
                 "Understated DV envelopes fail during parsing after successful admission",
                 "[integration][scan_preparation][iceberg][understated_envelope]")
{
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  preparation_test_state observed(counters, true);
  auto reset      = reset_after_test(counters->preparation_envelope_for_testing);
  size_t injected = 0;
  counters->preparation_envelope_for_testing = [&](auto& envelope) {
    for (auto& unit : envelope.units) {
      unit.temporary = {1, 1};
      ++injected;
    }
  };
  sirius::test::scoped_setting no_fallback(*con, "enable_duckdb_fallback", false);
  auto before = sirius::test::get_transparent_execution_stats(*con);
  auto result =
    con->Query("SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_bounded")));
  REQUIRE(result);
  REQUIRE(result->HasError());
  CHECK(injected == 1);
  REQUIRE(observed.admissions.size() == 1);
  CHECK(observed.admissions.front().decision.deferred);
  CHECK(result->GetError().find("preparation allocation exceeds proved envelope") !=
        std::string::npos);
  auto after = sirius::test::get_transparent_execution_stats(*con);
  auto cause = static_cast<size_t>(sirius::transparent::late_failure_cause::resource);
  CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
  CHECK(after.late_replays[cause] == before.late_replays[cause]);

  REQUIRE(observed.reads_started.size() == 1);
  CHECK(observed.publication().preparation_publisher == std::thread::id{});
  CHECK(observed.provider->outstanding() == 0);
  CHECK(observed.provider->seen->allocated_bytes == 0);

  counters->preparation_envelope_for_testing = {};
  expect_iceberg_rows("SELECT fruit, count FROM " + pinned_scan(inventory_fixture("dv_bounded")),
                      gpu_route::gpu,
                      {{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
}
