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

/**
 * @file test_early_probe_memory_refusal.cpp
 * @brief Early Probe Activation in a running engine when its Memory Admission refuses the join.
 *
 * Each test starts its own single-GPU `SiriusContext` from a generated configuration and joins two
 * generated parquet tables. Memory Admission compares the GPU's used bytes plus the build's demand
 * with the GPU's downgrade stop threshold, so the configuration's `downgrade_stop_fraction` alone
 * decides the verdict: a threshold of a few kilobytes is exceeded by the first resident batch, and
 * the default threshold is never approached by tables of this size. The downgrade trigger keeps
 * its default, so nothing is spilled in either configuration.
 */

#include "log/sink.hpp"
#include "mgpu_test_utils.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

namespace {

namespace fs = std::filesystem;
using sirius::test::mgpu::generate_parquet_surface;
using sirius::test::mgpu::parquet_glob;
using sirius::test::mgpu::require_gpu_matches_cpu;
using sirius::test::mgpu::scoped_log_dir;
using sirius::test::mgpu::scoped_mgpu_env;

/// The verdict `early_probe_activation` logs when it closes a join that Memory Admission refused.
constexpr std::string_view refusal_log_marker = "verdict=memory_refused";

/// A stop threshold of about one millionth of the GPU's capacity: below any resident batch.
constexpr double refusing_stop_fraction = 0.000001;

constexpr std::uint64_t build_rows = 400'000;
constexpr std::uint64_t probe_rows = 8'000'000;
constexpr int probe_files          = 8;

/**
 * @brief Writes a single-GPU configuration whose GPU downgrade stop threshold is @p stop_fraction
 * of the capacity, or the engine default when @p stop_fraction is empty
 */
void write_config(fs::path const& yaml_path, std::optional<double> stop_fraction)
{
  std::ofstream yaml(yaml_path);
  yaml << "sirius:\n"
          "  topology:\n"
          "    num_gpus: 1\n"
          "  memory:\n"
          "    gpu:\n"
          "      usage_limit_fraction: 0.4\n"
          "      reservation_limit_fraction: 1.0\n";
  if (stop_fraction) {
    yaml << "      downgrade_stop_fraction: " << std::fixed << *stop_fraction << "\n";
  }
  yaml << "    host:\n"
          "      capacity_bytes: 32000000000\n"
          "      initial_number_pools: 10\n"
          "      pool_size: 512\n"
          "      block_size: 1048576\n"
          "  executor:\n"
          "    scan_manager:\n"
          "      backend: sirius\n"
          "    pipeline:\n"
          "      num_threads: 4\n"
          "    task_creator:\n"
          "      num_threads: 4\n"
          "    downgrade:\n"
          "      num_threads: 1\n"
          "      monitor_period: 10ms\n"
          "  operator_params:\n"
          "    scan_task_batch_size: 8000000\n"
          "    max_sort_partition_bytes: 0\n"
          "    hash_partition_bytes: 10000000\n"
          "    concat_batch_bytes: 100000000\n"
          "    max_build_hash_table_bytes: 90000000\n";
}

/**
 * @brief Returns whether any Sirius log file under @p log_dir contains @p needle
 */
[[nodiscard]] bool log_dir_contains(fs::path const& log_dir, std::string_view needle)
{
  (void)sirius::log::get_sink()->flush();
  std::error_code ec;
  for (auto const& entry : fs::recursive_directory_iterator(log_dir, ec)) {
    if (!entry.is_regular_file()) { continue; }
    std::ifstream in(entry.path());
    std::stringstream contents;
    contents << in.rdbuf();
    if (contents.view().find(needle) != std::string_view::npos) { return true; }
  }
  return false;
}

void set_early_probe_mode(duckdb::Connection& con, std::string_view mode)
{
  auto result = con.Query("SET sirius_test_early_probe_activation = '" + std::string{mode} + "';");
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
  REQUIRE_FALSE(result->HasError());
}

/// What one execution of the join under `all_joins` added to the Early Probe Activation counters.
struct early_probe_outcome {
  std::uint64_t activated = 0;
  std::uint64_t closed    = 0;
  bool refusal_logged     = false;
};

/**
 * @brief Runs a small-build, large-probe inner join in an engine configured with @p stop_fraction
 *
 * The join runs under `all_joins` and again under `off`; both results must equal DuckDB's CPU
 * result of the same query.
 *
 * @return The counters added by the `all_joins` execution, and whether the refusal was logged
 */
[[nodiscard]] early_probe_outcome run_join(std::string const& tag,
                                           std::optional<double> stop_fraction)
{
  auto const tmp =
    fs::temp_directory_path() / ("sirius-early-probe-" + tag + "-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  auto const build_dir = tmp / "build";
  auto const probe_dir = tmp / "probe";
  generate_parquet_surface(
    build_dir,
    "SELECT range AS k, range % 1000 AS v FROM range(" + std::to_string(build_rows) + ")",
    /*num_files=*/1);
  // Every probe row matches one build row, and each file repeats the same rows.
  generate_parquet_surface(probe_dir,
                           "SELECT range % " + std::to_string(build_rows) +
                             " AS fk, range % 1000 AS v FROM range(" +
                             std::to_string(probe_rows / probe_files) + ")",
                           probe_files);
  auto const query = "SELECT COUNT(*) AS c, SUM(f.v) AS sf, SUM(d.v) AS sd FROM read_parquet('" +
                     parquet_glob(probe_dir) + "') f JOIN read_parquet('" +
                     parquet_glob(build_dir) + "') d ON f.fk = d.k";

  auto const yaml_path = tmp / "early-probe.yaml";
  write_config(yaml_path, stop_fraction);

  early_probe_outcome outcome;
  {
    // The log directory must be set before the context is created.
    scoped_log_dir const logs(tmp / "logs", "info");
    scoped_mgpu_env env(yaml_path);
    auto con = env.make_connection();
    auto const sirius_ctx =
      con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(sirius_ctx != nullptr);

    set_early_probe_mode(con, "all_joins");
    auto const before = sirius_ctx->get_dynamic_filter_stats_snapshot();
    require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
    auto const after = sirius_ctx->get_dynamic_filter_stats_snapshot();
    outcome          = {
               .activated = after.early_probe_activations - before.early_probe_activations,
               .closed    = after.early_probe_activations_closed - before.early_probe_activations_closed,
               .refusal_logged = log_dir_contains(logs.path(), refusal_log_marker)};

    set_early_probe_mode(con, "off");
    require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
  }
  fs::remove_all(tmp, ec);
  return outcome;
}

}  // namespace

TEST_CASE("a join refused by Memory Admission is not activated early and keeps its result",
          "[early_probe][hash_join][gpu_execution]")
{
  auto const outcome = run_join("refused", refusing_stop_fraction);
  INFO("activated=" << outcome.activated << " closed=" << outcome.closed);
  CHECK(outcome.activated == 0);
  CHECK(outcome.closed >= 1);
  CHECK(outcome.refusal_logged);
}

// The control for the test above: the same join and data, with only the stop threshold changed.
TEST_CASE("the same join is activated early under the default downgrade stop threshold",
          "[early_probe][hash_join][gpu_execution]")
{
  auto const outcome = run_join("admitted", std::nullopt);
  INFO("activated=" << outcome.activated << " closed=" << outcome.closed);
  CHECK(outcome.activated >= 1);
  CHECK_FALSE(outcome.refusal_logged);
}
