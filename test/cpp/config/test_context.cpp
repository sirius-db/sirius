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

#include "catch.hpp"
#include "compression/spill_compression.hpp"
#include "cuda/device_health.hpp"
#include "log/level.hpp"
#include "log/sink.hpp"
#include "op/sirius_physical_streaming_sink.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "sirius/ffi.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "util/env_guard.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <cudf/contiguous_split.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <cucascade/memory/topology_discovery.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <duckdb/execution/execution_context.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/settings.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <utils/utils.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>  // for setenv/putenv
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <set>
#include <source_location>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {
// Data integrity guard: FNV-1a checksum over a packed batch payload.
// Duplicated here because the
// equivalent helper in test/cpp/downgrade/test_downgrade_executor.cpp lives
// in an anonymous namespace and is not reachable from this TU.
// The batch is mutable because to_read_only acquires its shared lock.
uint64_t compute_batch_checksum_fnv1a64(cucascade::data_batch& batch, ::cuda::stream_ref stream)
{
  // Hold a scoped read-only accessor for the lifetime
  // of gpu_rep, packed, and host_buf — released at function exit.
  auto ro             = batch.to_read_only();
  auto const& gpu_rep = ro.get_data()->cast<cucascade::gpu_table_representation>();
  auto packed         = cudf::pack(gpu_rep.get_table_view(), stream);
  stream.sync();

  auto const bytes = packed.gpu_data->size();
  std::vector<uint8_t> host_buf(bytes);
  cudaMemcpyAsync(
    host_buf.data(), packed.gpu_data->data(), bytes, cudaMemcpyDeviceToHost, stream.get());
  stream.sync();

  uint64_t h = 0xcbf29ce484222325ULL;
  for (auto b : host_buf) {
    h ^= static_cast<uint64_t>(b);
    h *= 0x100000001b3ULL;
  }
  return h;
}
}  // namespace

namespace fs = std::filesystem;

struct finally {
  std::function<void()> func;
  ~finally()
  {
    if (func) { func(); }
  }
};

TEST_CASE("Sirius settings are registered", "[sirius][config][isolated_context]")
{
  sirius::util::env_guard const disable_sirius{"SIRIUS_DISABLE", "1"};

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  constexpr std::array settings{"expression_evaluator_strategy",
                                "enable_regex_jit_impl",
                                "nvrtc_jit_fuse_multiply_add",
                                "enable_duckdb_fallback",
                                "like_swar_fastpath"};
  for (auto const* name : settings) {
    CAPTURE(name);
    auto result =
      con.Query("SELECT count(*) FROM duckdb_settings() WHERE name = '" + std::string(name) + "'");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->Collection().GetValue(0, 0).GetValue<int64_t>() == 1);
  }
}

TEST_CASE("like_swar_fastpath is isolated between connections",
          "[sirius][config][like-swar][isolated_context]")
{
  sirius::util::env_guard const disable_sirius{"SIRIUS_DISABLE", "1"};

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con_a(db);
  duckdb::Connection con_b(db);

  REQUIRE(duckdb::like_swar_fastpath_enabled(*con_a.context));
  REQUIRE(duckdb::like_swar_fastpath_enabled(*con_b.context));

  auto set_result = con_a.Query("SET like_swar_fastpath = false");
  REQUIRE(set_result != nullptr);
  REQUIRE_FALSE(set_result->HasError());
  REQUIRE_FALSE(duckdb::like_swar_fastpath_enabled(*con_a.context));
  REQUIRE(duckdb::like_swar_fastpath_enabled(*con_b.context));

  auto reset_result = con_a.Query("RESET like_swar_fastpath");
  REQUIRE(reset_result != nullptr);
  REQUIRE_FALSE(reset_result->HasError());
  REQUIRE(duckdb::like_swar_fastpath_enabled(*con_a.context));
}

TEST_CASE("optimization switches default on and remain connection-local query snapshots",
          "[sirius][config][optimization_settings][isolated_context]")
{
  sirius::util::env_guard const disable_sirius{"SIRIUS_DISABLE", "1"};
  sirius::util::env_guard const normal_settings{"SIRIUS_ENABLE_TEST_OPTIONS", "0"};
  // Retired environment gates must not override either the default or a session SET.
  sirius::util::env_guard const old_late{"SIRIUS_EXP_LATE_MAT", "0"};
  sirius::util::env_guard const old_fused{"SIRIUS_EXP_FUSED_SCAN_FILTER", "0"};
  sirius::util::env_guard const old_groupby{"SIRIUS_EXP_LOWCARD_GROUPBY", "0"};
  duckdb::DuckDB db(nullptr);
  duckdb::Connection a(db), b(db);
  using params = sirius::operator_params;
  std::array const settings{
    std::pair{"enable_late_materialization", &params::enable_late_materialization},
    std::pair{"enable_fused_scan_filter", &params::enable_fused_scan_filter},
    std::pair{"enable_low_cardinality_groupby", &params::enable_low_cardinality_groupby}};
  for (auto const& [name, member] : settings) {
    CAPTURE(name);
    auto const before = duckdb::query_operator_options(*a.context);
    REQUIRE(before.get()->*member);
    auto result = a.Query("SELECT current_setting('" + std::string(name) + "')");
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->Collection().GetValue(0, 0).GetValue<bool>());
    REQUIRE_FALSE(a.Query("SET " + std::string(name) + " = false")->HasError());
    REQUIRE_FALSE(duckdb::query_operator_options(*a.context).get()->*member);
    REQUIRE(duckdb::query_operator_options(*b.context).get()->*member);
    REQUIRE(before.get()->*member);
    // Reject NULL without changing either DuckDB's value or the next query's snapshot.
    auto const disabled = duckdb::query_operator_options(*a.context);
    REQUIRE(a.Query("SET " + std::string(name) + " = NULL")->HasError());
    auto unchanged = a.Query("SELECT current_setting('" + std::string(name) + "')");
    REQUIRE_FALSE(unchanged->HasError());
    REQUIRE_FALSE(unchanged->Collection().GetValue(0, 0).IsNull());
    REQUIRE_FALSE(unchanged->Collection().GetValue(0, 0).GetValue<bool>());
    REQUIRE_FALSE(duckdb::query_operator_options(*a.context).get()->*member);
    REQUIRE_FALSE(disabled.get()->*member);
    REQUIRE(a.Query("SET GLOBAL " + std::string(name) + " = false")->HasError());
    REQUIRE_FALSE(a.Query("RESET " + std::string(name))->HasError());
    REQUIRE(duckdb::query_operator_options(*a.context).get()->*member);
    REQUIRE(a.Query("SET " + std::string(name) + " = NULL")->HasError());
    REQUIRE(duckdb::query_operator_options(*a.context).get()->*member);
    auto restored = a.Query("SELECT current_setting('" + std::string(name) + "')");
    REQUIRE_FALSE(restored->HasError());
    REQUIRE_FALSE(restored->Collection().GetValue(0, 0).IsNull());
    REQUIRE(restored->Collection().GetValue(0, 0).GetValue<bool>());
  }
}

TEST_CASE("experimental thresholds are ordinary connection-local immutable settings",
          "[sirius][config][optimization_settings][isolated_context]")
{
  sirius::util::env_guard const disable_sirius{"SIRIUS_DISABLE", "1"};
  sirius::util::env_guard const normal_settings{"SIRIUS_ENABLE_TEST_OPTIONS", "0"};
  sirius::util::env_guard const retired_boundaries{"SIRIUS_EXP_LATE_MAT_MIN_BOUNDARIES", "99"};
  sirius::util::env_guard const retired_value{"SIRIUS_EXP_LATE_MAT_MIN_VALUE_X_BOUNDARIES", "99"};
  sirius::util::env_guard const retired_count{"SIRIUS_EXP_LATE_MAT_COUNT_DEFER", "1"};
  sirius::util::env_guard const retired_compressed{"SIRIUS_EXP_LATE_MAT_MIN_VALUE_COMPRESSED",
                                                   "99"};
  sirius::util::env_guard const retired_diag{"SIRIUS_EXP_FUSED_SCAN_DIAG", "1"};
  sirius::util::env_guard const retired_selectivity{"SIRIUS_EXP_FUSED_SCAN_MAX_SEL", "0.99"};
  sirius::util::env_guard const retired_full{"SIRIUS_EXP_FUSED_SCAN_TIERB_MAX_SEL", "0.99"};
  sirius::util::env_guard const retired_index{"SIRIUS_EXP_FUSED_SCAN_K4_MAX_SEL", "0.99"};
  sirius::util::env_guard const retired_members{"SIRIUS_EXP_FUSED_SCAN_MAX_MEMBER", "99"};
  duckdb::DuckDB db(nullptr);
  duckdb::Connection a(db), b(db);
  auto check = [&](char const* name, auto default_value, auto changed_value, auto getter) {
    using value_type = decltype(default_value);
    CAPTURE(name);
    auto const before = duckdb::query_operator_options(*a.context);
    REQUIRE(getter(*before) == default_value);
    auto read = [&](duckdb::Connection& connection) {
      auto result = connection.Query("SELECT current_setting('" + std::string(name) + "')");
      REQUIRE_FALSE(result->HasError());
      return result->Collection().GetValue(0, 0).template GetValue<value_type>();
    };
    REQUIRE(read(a) == default_value);
    auto const changed_sql = std::to_string(changed_value);
    REQUIRE_FALSE(a.Query("SET " + std::string(name) + " = " + changed_sql)->HasError());
    REQUIRE(read(a) == changed_value);
    REQUIRE(getter(*duckdb::query_operator_options(*a.context)) == changed_value);
    REQUIRE(read(b) == default_value);
    REQUIRE(getter(*duckdb::query_operator_options(*b.context)) == default_value);
    REQUIRE(getter(*before) == default_value);
    REQUIRE(a.Query("SET GLOBAL " + std::string(name) + " = " + changed_sql)->HasError());
    REQUIRE(a.Query("SET " + std::string(name) + " = NULL")->HasError());
    REQUIRE(read(a) == changed_value);
    REQUIRE_FALSE(a.Query("RESET " + std::string(name))->HasError());
    REQUIRE(read(a) == default_value);
    REQUIRE(getter(*duckdb::query_operator_options(*a.context)) == default_value);
  };
  check("late_materialization_min_boundaries", int64_t{4}, int64_t{0}, [](auto const& p) {
    return p.late_materialization_min_boundaries;
  });
  check("late_materialization_min_value_x_boundaries", int64_t{128}, int64_t{0}, [](auto const& p) {
    return p.late_materialization_min_value_x_boundaries;
  });
  check("late_materialization_count_defer", false, true, [](auto const& p) {
    return p.late_materialization_count_defer;
  });
  check("late_materialization_min_value_compressed", int64_t{1}, int64_t{0}, [](auto const& p) {
    return p.late_materialization_min_value_compressed;
  });
  check(
    "fused_scan_diagnostics", false, true, [](auto const& p) { return p.fused_scan.diagnostics; });
  check("fused_scan_max_selectivity", 0.35, 1.5, [](auto const& p) {
    return p.fused_scan.max_selectivity;
  });
  check("fused_scan_full_route_max_selectivity", 0.10, 1.5, [](auto const& p) {
    return p.fused_scan.full_route_max_selectivity;
  });
  check("fused_scan_index_walk_max_selectivity", 0.15, 1.5, [](auto const& p) {
    return p.fused_scan.index_walk_max_selectivity;
  });
  check("fused_scan_max_membership_sources", uint64_t{1}, uint64_t{0}, [](auto const& p) {
    return p.fused_scan.max_membership_sources;
  });

  for (auto const* name : {"late_materialization_min_boundaries",
                           "late_materialization_min_value_x_boundaries",
                           "late_materialization_min_value_compressed",
                           "fused_scan_max_membership_sources"}) {
    CAPTURE(name);
    REQUIRE(a.Query("SET " + std::string(name) + " = -1")->HasError());
  }
  for (auto const* name : {"fused_scan_max_selectivity",
                           "fused_scan_full_route_max_selectivity",
                           "fused_scan_index_walk_max_selectivity"}) {
    for (auto const* invalid : {"0", "-0.1", "'NaN'", "'Infinity'", "'-Infinity'"}) {
      CAPTURE(name, invalid);
      REQUIRE(a.Query("SET " + std::string(name) + " = " + invalid)->HasError());
    }
  }
}

TEST_CASE("YAML accepts optimization policy overrides before hardware resolution",
          "[sirius][config][optimization_settings]")
{
  auto const config = sirius::parsed_sirius_config::from_node(YAML::Load(R"(
sirius:
  operator_params:
    enable_late_materialization: false
    enable_fused_scan_filter: false
    enable_low_cardinality_groupby: false
    late_materialization_min_boundaries: 2
    late_materialization_min_value_x_boundaries: 64
    late_materialization_count_defer: true
    late_materialization_min_value_compressed: 3
    fused_scan_diagnostics: true
    fused_scan_max_selectivity: 0.25
    fused_scan_full_route_max_selectivity: 0.05
    fused_scan_index_walk_max_selectivity: 0.08
    fused_scan_max_membership_sources: 4
)"));
  REQUIRE_FALSE(config.get_operator_params().enable_late_materialization);
  REQUIRE_FALSE(config.get_operator_params().enable_fused_scan_filter);
  REQUIRE_FALSE(config.get_operator_params().enable_low_cardinality_groupby);
  auto const& p = config.get_operator_params();
  CHECK(p.late_materialization_min_boundaries == 2);
  CHECK(p.late_materialization_min_value_x_boundaries == 64);
  CHECK(p.late_materialization_count_defer);
  CHECK(p.late_materialization_min_value_compressed == 3);
  CHECK(p.fused_scan.diagnostics);
  CHECK(p.fused_scan.max_selectivity == 0.25);
  CHECK(p.fused_scan.full_route_max_selectivity == 0.05);
  CHECK(p.fused_scan.index_walk_max_selectivity == 0.08);
  CHECK(p.fused_scan.max_membership_sources == 4);
  for (auto const* invalid : {"late_materialization_min_boundaries: -1",
                              "late_materialization_min_value_x_boundaries: -1",
                              "late_materialization_min_value_compressed: -1",
                              "fused_scan_max_membership_sources: -1",
                              "fused_scan_max_selectivity: 0",
                              "fused_scan_full_route_max_selectivity: -0.1",
                              "fused_scan_index_walk_max_selectivity: .nan",
                              "fused_scan_max_selectivity: .inf"}) {
    CAPTURE(invalid);
    REQUIRE_THROWS(sirius::parsed_sirius_config::from_node(
      YAML::Load("sirius:\n  operator_params:\n    " + std::string(invalid))));
  }
}

TEST_CASE("Test-only settings require explicit process opt-in",
          "[sirius][config][test-settings][isolated_context]")
{
  std::optional<std::string> original_test_options;
  if (auto const* value = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS")) {
    original_test_options = value;
  }
  finally restore_env{[original_test_options]() {
    if (original_test_options) {
      setenv("SIRIUS_ENABLE_TEST_OPTIONS", original_test_options->c_str(), 1);
    } else {
      unsetenv("SIRIUS_ENABLE_TEST_OPTIONS");
    }
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  auto setting_count = [](duckdb::Connection& con, std::string const& name) {
    auto result = con.Query("SELECT count(*) FROM duckdb_settings() WHERE name = '" + name + "'");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    return result->Collection().GetValue(0, 0).GetValue<int64_t>();
  };

  setenv("SIRIUS_DISABLE", "1", 1);
  unsetenv("SIRIUS_ENABLE_TEST_OPTIONS");
  {
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    REQUIRE(setting_count(con, "sirius_test_inject_scan_verdict") == 0);
    REQUIRE(setting_count(con, "sirius_test_budget_declines") == 0);
    REQUIRE(setting_count(con, "sirius_test_inject_transparent_gpu_error") == 0);
    REQUIRE(setting_count(con, "sirius_test_sync_native_checkpoint") == 0);
    REQUIRE(setting_count(con, "sirius_test_internal_start_mode") == 0);
    REQUIRE(setting_count(con, "enable_pinned_zone_map_pruning") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter_multi_partition") == 0);
    REQUIRE(setting_count(con, "max_dynamic_filter_bloom_bytes_per_gpu") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_zone_map_filter") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter_row_group_pruning") == 0);
    REQUIRE(setting_count(con, "scan_task_batch_size") == 0);
    REQUIRE(setting_count(con, "fuse_merge_pipelines") == 0);
    REQUIRE(setting_count(con, "enable_runtime_distinct_build_probe") == 0);
    REQUIRE(setting_count(con, "enable_dense_count_join") == 0);
    REQUIRE(setting_count(con, "dense_count_join_max_bytes") == 0);
    REQUIRE(setting_count(con, "dense_count_join_memory_fraction") == 0);
    REQUIRE(setting_count(con, "concat_batch_bytes") == 0);
    REQUIRE(setting_count(con, "cross_join_task_bytes") == 0);
    REQUIRE(setting_count(con, "enable_decimal_sum_stats_bound") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_min_kept_share") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_max_extra_keys") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_min_rows_per_key") == 0);
    REQUIRE(con.Query("SET partial_aggregate_min_kept_share = 0.5")->HasError());
    REQUIRE(con.Query("SET partial_aggregate_max_extra_keys = 2")->HasError());
    REQUIRE(con.Query("SET partial_aggregate_min_rows_per_key = 4")->HasError());
    REQUIRE(con.Query("SET enable_dynamic_filter_multi_partition = true")->HasError());
    REQUIRE(con.Query("SET max_dynamic_filter_bloom_bytes_per_gpu = 1024")->HasError());
    auto native_option = con.Query("SET sirius_test_sync_native_checkpoint = true");
    REQUIRE(native_option);
    REQUIRE(native_option->HasError());
    auto result = con.Query("SET sirius_test_inject_transparent_gpu_error = 'boom'");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_pinned_zone_map_pruning = false");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_dynamic_filter = false");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_dynamic_zone_map_filter = true");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET scan_task_batch_size = 1048576");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET fuse_merge_pipelines = false");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_runtime_distinct_build_probe = true");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_dense_count_join = false");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET dense_count_join_max_bytes = 1024");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET dense_count_join_memory_fraction = 0.25");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET concat_batch_bytes = 1048576");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    result = con.Query("SET enable_decimal_sum_stats_bound = false");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
  }

  setenv("SIRIUS_ENABLE_TEST_OPTIONS", "true", 1);
  {
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    REQUIRE(setting_count(con, "sirius_test_inject_scan_verdict") == 0);
    REQUIRE(setting_count(con, "sirius_test_budget_declines") == 0);
    REQUIRE(setting_count(con, "sirius_test_inject_transparent_gpu_error") == 0);
    REQUIRE(setting_count(con, "sirius_test_sync_native_checkpoint") == 0);
    REQUIRE(setting_count(con, "sirius_test_internal_start_mode") == 0);
    REQUIRE(setting_count(con, "enable_pinned_zone_map_pruning") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter_multi_partition") == 0);
    REQUIRE(setting_count(con, "max_dynamic_filter_bloom_bytes_per_gpu") == 0);
    REQUIRE(con.Query("SET enable_dynamic_filter_multi_partition = true")->HasError());
    REQUIRE(con.Query("SET max_dynamic_filter_bloom_bytes_per_gpu = 1024")->HasError());
    REQUIRE(setting_count(con, "enable_dynamic_zone_map_filter") == 0);
    REQUIRE(setting_count(con, "enable_dynamic_filter_row_group_pruning") == 0);
    REQUIRE(con.Query("SET enable_dynamic_filter_row_group_pruning = false")->HasError());
    REQUIRE(setting_count(con, "scan_task_batch_size") == 0);
    REQUIRE(setting_count(con, "fuse_merge_pipelines") == 0);
    REQUIRE(setting_count(con, "enable_runtime_distinct_build_probe") == 0);
    REQUIRE(setting_count(con, "enable_dense_count_join") == 0);
    REQUIRE(setting_count(con, "dense_count_join_max_bytes") == 0);
    REQUIRE(setting_count(con, "dense_count_join_memory_fraction") == 0);
    REQUIRE(setting_count(con, "concat_batch_bytes") == 0);
    REQUIRE(setting_count(con, "cross_join_task_bytes") == 0);
    REQUIRE(setting_count(con, "enable_decimal_sum_stats_bound") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_min_kept_share") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_max_extra_keys") == 0);
    REQUIRE(setting_count(con, "partial_aggregate_min_rows_per_key") == 0);
  }

  setenv("SIRIUS_ENABLE_TEST_OPTIONS", "1", 1);
  {
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    REQUIRE(setting_count(con, "sirius_test_inject_transparent_gpu_error") == 1);
    REQUIRE(setting_count(con, "sirius_test_sync_native_checkpoint") == 1);
    REQUIRE(setting_count(con, "sirius_test_internal_start_mode") == 1);
    REQUIRE(setting_count(con, "enable_pinned_zone_map_pruning") == 1);
    REQUIRE(setting_count(con, "enable_dynamic_filter") == 1);
    REQUIRE(setting_count(con, "enable_dynamic_filter_multi_partition") == 1);
    REQUIRE(setting_count(con, "max_dynamic_filter_bloom_bytes_per_gpu") == 0);
    REQUIRE(con.Query("SET max_dynamic_filter_bloom_bytes_per_gpu = 1024")->HasError());
    REQUIRE(setting_count(con, "enable_dynamic_zone_map_filter") == 1);
    REQUIRE(setting_count(con, "enable_dynamic_filter_row_group_pruning") == 1);
    REQUIRE(setting_count(con, "scan_task_batch_size") == 1);
    REQUIRE(setting_count(con, "fuse_merge_pipelines") == 1);
    REQUIRE(setting_count(con, "enable_runtime_distinct_build_probe") == 1);
    REQUIRE(setting_count(con, "enable_dense_count_join") == 1);
    REQUIRE(setting_count(con, "dense_count_join_max_bytes") == 1);
    REQUIRE(setting_count(con, "dense_count_join_memory_fraction") == 1);
    REQUIRE(setting_count(con, "concat_batch_bytes") == 1);
    REQUIRE(setting_count(con, "cross_join_task_bytes") == 1);
    REQUIRE(setting_count(con, "enable_decimal_sum_stats_bound") == 1);
    REQUIRE(setting_count(con, "partial_aggregate_min_kept_share") == 1);
    REQUIRE(setting_count(con, "partial_aggregate_max_extra_keys") == 1);
    REQUIRE(setting_count(con, "partial_aggregate_min_rows_per_key") == 1);
    duckdb::Value native_enabled;
    auto native_setting =
      con.context->TryGetCurrentSetting("sirius_test_sync_native_checkpoint", native_enabled);
    REQUIRE(static_cast<bool>(native_setting));
    REQUIRE_FALSE(native_enabled.GetValue<bool>());
    auto result = con.Query("SET sirius_test_inject_transparent_gpu_error = 'boom'");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_pinned_zone_map_pruning = false");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_pinned_zone_map_pruning");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_dynamic_filter = false");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_dynamic_filter");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_dynamic_zone_map_filter = true");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_dynamic_zone_map_filter");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET scan_task_batch_size = 1048576");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET scan_task_batch_size");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET fuse_merge_pipelines = false");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET fuse_merge_pipelines");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_runtime_distinct_build_probe = true");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_runtime_distinct_build_probe");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_dense_count_join = false");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_dense_count_join");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET dense_count_join_max_bytes = 1024");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    // 0 selects the derived budget rather than being rejected.
    result = con.Query("SET dense_count_join_max_bytes = 0");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET dense_count_join_max_bytes");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET dense_count_join_memory_fraction = 0.25");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET dense_count_join_memory_fraction = 2.0");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    REQUIRE_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("must be in (0.0, 1.0]"));
    result = con.Query("RESET dense_count_join_memory_fraction");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    // 0 turns the gate off rather than being rejected.
    result = con.Query("SET partial_aggregate_min_kept_share = 0");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET partial_aggregate_min_kept_share = 1.5");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    REQUIRE_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("must be in [0.0, 1.0]"));
    result = con.Query("RESET partial_aggregate_min_kept_share");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET partial_aggregate_max_extra_keys = 2");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET partial_aggregate_max_extra_keys");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    // 0 leaves the statistics out rather than being rejected.
    result = con.Query("SET partial_aggregate_min_rows_per_key = 0");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET partial_aggregate_min_rows_per_key = -1");
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    REQUIRE_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("must be 0 or more"));
    result = con.Query("RESET partial_aggregate_min_rows_per_key");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET concat_batch_bytes = 1048576");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET concat_batch_bytes");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("SET enable_decimal_sum_stats_bound = false");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    result = con.Query("RESET enable_decimal_sum_stats_bound");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
  }
}

TEST_CASE("Sirius configuration keeps runtime distinct-build probing internal", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(config.load_from_file(data_dir / "invalid_runtime_distinct_build_probe.yaml"),
                      Catch::Matchers::ContainsSubstring(
                        "sirius.operator_params.enable_runtime_distinct_build_probe") &&
                        Catch::Matchers::ContainsSubstring("removed") &&
                        Catch::Matchers::ContainsSubstring("remove this key"));
}

TEST_CASE("DuckDB setting preserves the Sirius log backend when sink construction fails",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_log_dir = duckdb::Config::LOG_DIR;
  auto const previous_sink    = sirius::log::get_sink();
  auto const test_root        = fs::temp_directory_path() / "sirius-log-backend-rollback-test";
  finally restore_logging{[&]() {
    duckdb::Config::LOG_BACKEND = previous_backend;
    duckdb::Config::LOG_DIR     = previous_log_dir;
    sirius::log::set_sink(previous_sink);
    std::error_code cleanup_error;
    fs::remove_all(test_root, cleanup_error);
  }};

  fs::remove_all(test_root);
  fs::create_directories(test_root);
  auto const blocker = test_root / "not-a-directory";
  std::ofstream(blocker) << "file";
  auto const invalid_dir = blocker / "child";
  auto const valid_dir   = test_root / "valid";

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto noop = con.Query("SET sirius_log_backend = 'noop'");
  REQUIRE(noop != nullptr);
  REQUIRE_FALSE(noop->HasError());
  auto const noop_sink = sirius::log::get_sink();

  auto stage_invalid_dir = con.Query("SET sirius_log_dir = '" + invalid_dir.string() + "'");
  REQUIRE(stage_invalid_dir != nullptr);
  REQUIRE_FALSE(stage_invalid_dir->HasError());

  auto invalid_spdlog = con.Query("SET sirius_log_backend = 'spdlog'");
  REQUIRE(invalid_spdlog != nullptr);
  REQUIRE(invalid_spdlog->HasError());

  auto after_invalid = con.Query("SELECT current_setting('sirius_log_backend')::VARCHAR");
  REQUIRE(after_invalid != nullptr);
  REQUIRE_FALSE(after_invalid->HasError());
  REQUIRE(after_invalid->Collection().GetValue(0, 0).GetValue<std::string>() == "noop");
  REQUIRE(duckdb::Config::LOG_BACKEND == "noop");
  REQUIRE(sirius::log::get_sink() == noop_sink);

  auto repair_dir = con.Query("SET sirius_log_dir = '" + valid_dir.string() + "'");
  REQUIRE(repair_dir != nullptr);
  REQUIRE_FALSE(repair_dir->HasError());

  auto valid_spdlog = con.Query("SET sirius_log_backend = 'spdlog'");
  REQUIRE(valid_spdlog != nullptr);
  REQUIRE_FALSE(valid_spdlog->HasError());
  REQUIRE(duckdb::Config::LOG_BACKEND == "spdlog");
}

TEST_CASE("Sirius startup rejects unknown environment log backends before mutation",
          "[sirius][context][config][isolated_context]")
{
  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_sink    = sirius::log::get_sink();
  std::optional<std::string> previous_env_backend;
  if (auto const* value = std::getenv("SIRIUS_LOG_BACKEND")) { previous_env_backend = value; }
  finally restore_logging{[&]() {
    duckdb::Config::LOG_BACKEND = previous_backend;
    sirius::log::set_sink(previous_sink);
    if (previous_env_backend) {
      setenv("SIRIUS_LOG_BACKEND", previous_env_backend->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_BACKEND");
    }
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  setenv("SIRIUS_DISABLE", "1", 1);
  duckdb::Config::LOG_BACKEND = "noop";
  setenv("SIRIUS_LOG_BACKEND", "syslog", 1);

  REQUIRE_THROWS_WITH(duckdb::SiriusContextExtensionCallback{},
                      Catch::Matchers::ContainsSubstring(
                        "SIRIUS_LOG_BACKEND must be one of: duckdb, spdlog, noop; got 'syslog'"));
  REQUIRE(duckdb::Config::LOG_BACKEND == "noop");

  setenv("SIRIUS_LOG_BACKEND", "duckdb", 1);
  duckdb::SiriusContextExtensionCallback valid_callback;
  REQUIRE(duckdb::Config::LOG_BACKEND == "duckdb");
}

TEST_CASE("DuckDB setting rejects unknown Sirius log levels without mutation",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  sirius::test::scoped_recording_log_sink scoped_sink;
  auto const previous_level = duckdb::Config::LOG_LEVEL;
  finally restore_level{[&]() { duckdb::Config::LOG_LEVEL = previous_level; }};

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto warn = con.Query("SET sirius_log_level = 'warn'");
  REQUIRE(warn != nullptr);
  REQUIRE_FALSE(warn->HasError());
  REQUIRE(duckdb::Config::LOG_LEVEL == "warn");
  REQUIRE_FALSE(sirius::log::get_sink()->should_log(sirius::log::level::info));
  REQUIRE(sirius::log::get_sink()->should_log(sirius::log::level::warn));

  auto invalid = con.Query("SET sirius_log_level = 'verbose'");
  REQUIRE(invalid != nullptr);
  REQUIRE(invalid->HasError());
  REQUIRE_THAT(
    invalid->GetError(),
    Catch::Matchers::ContainsSubstring(
      "sirius_log_level must be one of: trace, debug, info, warn, error, critical, off"));

  auto after_invalid = con.Query("SELECT current_setting('sirius_log_level')::VARCHAR");
  REQUIRE(after_invalid != nullptr);
  REQUIRE_FALSE(after_invalid->HasError());
  REQUIRE(after_invalid->Collection().GetValue(0, 0).GetValue<std::string>() == "warn");
  REQUIRE(duckdb::Config::LOG_LEVEL == "warn");
  REQUIRE_FALSE(sirius::log::get_sink()->should_log(sirius::log::level::info));
  REQUIRE(sirius::log::get_sink()->should_log(sirius::log::level::warn));

  auto critical = con.Query("SET sirius_log_level = 'critical'");
  REQUIRE(critical != nullptr);
  REQUIRE_FALSE(critical->HasError());
  REQUIRE(duckdb::Config::LOG_LEVEL == "critical");
  REQUIRE_FALSE(sirius::log::get_sink()->should_log(sirius::log::level::error));
  REQUIRE(sirius::log::get_sink()->should_log(sirius::log::level::critical));

  auto off = con.Query("SET sirius_log_level = 'off'");
  REQUIRE(off != nullptr);
  REQUIRE_FALSE(off->HasError());
  REQUIRE(duckdb::Config::LOG_LEVEL == "off");
  REQUIRE_FALSE(sirius::log::get_sink()->should_log(sirius::log::level::critical));
}

TEST_CASE("Sirius startup rejects unknown environment log levels before mutation",
          "[sirius][context][config][isolated_context]")
{
  auto const previous_level   = duckdb::Config::LOG_LEVEL;
  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_sink    = sirius::log::get_sink();
  std::optional<std::string> previous_env_level;
  std::optional<std::string> previous_env_backend;
  if (auto const* value = std::getenv("SIRIUS_LOG_LEVEL")) { previous_env_level = value; }
  if (auto const* value = std::getenv("SIRIUS_LOG_BACKEND")) { previous_env_backend = value; }
  finally restore_logging{[&]() {
    duckdb::Config::LOG_LEVEL   = previous_level;
    duckdb::Config::LOG_BACKEND = previous_backend;
    sirius::log::set_sink(previous_sink);
    if (previous_env_level) {
      setenv("SIRIUS_LOG_LEVEL", previous_env_level->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_LEVEL");
    }
    if (previous_env_backend) {
      setenv("SIRIUS_LOG_BACKEND", previous_env_backend->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_BACKEND");
    }
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  setenv("SIRIUS_DISABLE", "1", 1);
  setenv("SIRIUS_LOG_BACKEND", "noop", 1);
  duckdb::Config::LOG_LEVEL = "warn";
  setenv("SIRIUS_LOG_LEVEL", "verbose", 1);

  REQUIRE_THROWS_WITH(
    duckdb::SiriusContextExtensionCallback{},
    Catch::Matchers::ContainsSubstring(
      "SIRIUS_LOG_LEVEL must be one of: trace, debug, info, warn, error, critical, off; got "
      "'verbose'"));
  REQUIRE(duckdb::Config::LOG_LEVEL == "warn");
  REQUIRE(duckdb::Config::LOG_BACKEND == previous_backend);

  setenv("SIRIUS_LOG_LEVEL", "critical", 1);
  duckdb::SiriusContextExtensionCallback valid_callback;
  REQUIRE(duckdb::Config::LOG_LEVEL == "critical");
  REQUIRE(duckdb::Config::LOG_BACKEND == "noop");
  REQUIRE_FALSE(sirius::log::get_sink()->should_log(sirius::log::level::critical));
}

TEST_CASE("Sirius configuration loading from file with configurator",
          "[sirius][context][isolated_context]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  std::source_location loc = std::source_location::current();
  fs::path cfg             = fs::path(loc.file_name()).parent_path() / "data" / "configurator.yaml";

  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  // get client context from con
  auto& client_ctx = *con.context;
  // get registered sirius context
  auto sirius_ctx = client_ctx.registered_state->Get<duckdb::SiriusContext>("sirius_state");

  REQUIRE(sirius_ctx != nullptr);

  auto& manager = sirius_ctx->get_memory_manager();
  REQUIRE(manager.get_all_memory_spaces().size() == 3);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU).size() == 1);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).size() == 1);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).size() == 1);

  auto const& spaces = sirius_ctx->get_config().get_memory_space_configs();
  auto const gpu     = std::ranges::find_if(spaces, [](auto const& space) {
    return std::holds_alternative<cucascade::memory::gpu_memory_space_config>(space);
  });
  REQUIRE(gpu != spaces.end());
  REQUIRE_FALSE(std::get<cucascade::memory::gpu_memory_space_config>(*gpu).per_stream_reservation);

  auto const& telemetry = sirius_ctx->get_config().get_telemetry_config();
  REQUIRE_FALSE(telemetry.enable_quent);
  REQUIRE(telemetry.output_directory == "/tmp/sirius_telemetry_config_test");
  REQUIRE(telemetry.engine_name == "sirius_config_test");
}

TEST_CASE("SiriusContext init failure restores the cuDF pinned resource",
          "[sirius][context][config][isolated_context]")
{
  // The [isolated_context] tag makes the Catch2 listener pause (destroy) any
  // shared env, so no live SiriusContext owns cuDF's pinned resource here and
  // the baseline below is cuDF's own default.
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};

  std::source_location loc = std::source_location::current();
  fs::path cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "init_failure_pinned_rollback.yaml";

  // Baseline cuDF pinned state before the failed init.
  auto const prev_threshold = cudf::get_allocate_host_as_pinned_threshold();

  // initialize() installs the cuDF pinned resource, then throws starting the
  // four uring reactors (256 MiB staging) against the config's 160 MB host
  // pool -- the exact path the 1->4 reactor default change exposes.
  REQUIRE_THROWS(sirius::test::open_sirius_db(nullptr, cfg));

  // The rollback must have restored cuDF's threshold. Without the fix it would
  // still be the sirius-installed MAX_SLAB_SIZE, not the pre-init default.
  CHECK(cudf::get_allocate_host_as_pinned_threshold() == prev_threshold);

  // And the pinned resource must not dangle at the freed slab allocator: an
  // allocate/deallocate through whatever cuDF now points at must succeed.
  auto pinned              = cudf::get_pinned_memory_resource();
  constexpr auto alignment = alignof(std::max_align_t);
  void* p                  = pinned.allocate_sync(256, alignment);
  CHECK(p != nullptr);
  pinned.deallocate_sync(p, 256, alignment);
}

TEST_CASE("Sirius configuration rejects zero hash partition bytes", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  fs::path cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "invalid_hash_partition_zero.yaml";

  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(config.load_from_file(cfg),
                      Catch::Matchers::ContainsSubstring("hash_partition_bytes") &&
                        Catch::Matchers::ContainsSubstring("greater than zero"));
}

TEST_CASE("Sirius configuration rejects zero scan task batch bytes", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  fs::path cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "invalid_scan_task_batch_zero.yaml";

  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(config.load_from_file(cfg),
                      Catch::Matchers::ContainsSubstring("operator_params.scan_task_batch_size") &&
                        Catch::Matchers::ContainsSubstring("greater than zero"));
}

TEST_CASE("Sirius configuration keeps NVTX capture off unless telemetry.enable_nvtx is set",
          "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config config;
  REQUIRE_FALSE(config.get_telemetry_config().enable_nvtx);
  REQUIRE_NOTHROW(config.load_from_file(data_dir / "valid_telemetry_quent_disabled.yaml"));
  REQUIRE_FALSE(config.get_telemetry_config().enable_nvtx);

  sirius::sirius_config enabled;
  REQUIRE_NOTHROW(enabled.load_from_file(data_dir / "valid_telemetry_enable_nvtx.yaml"));
  REQUIRE(enabled.get_telemetry_config().enable_nvtx);
}

TEST_CASE("Sirius configuration rejects empty telemetry destination and identity",
          "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  for (auto const& [field, fixture] : std::array<std::pair<const char*, const char*>, 2>{{
         {"output_directory", "invalid_telemetry_output_directory_empty.yaml"},
         {"engine_name", "invalid_telemetry_engine_name_empty.yaml"},
       }}) {
    sirius::sirius_config config;
    auto const default_output_directory = config.get_telemetry_config().output_directory;
    auto const default_engine_name      = config.get_telemetry_config().engine_name;
    REQUIRE_THROWS_WITH(config.load_from_file(data_dir / fixture),
                        Catch::Matchers::ContainsSubstring("telemetry." + std::string(field)) &&
                          Catch::Matchers::ContainsSubstring("must not be empty"));
    REQUIRE(config.get_telemetry_config().output_directory == default_output_directory);
    REQUIRE(config.get_telemetry_config().engine_name == default_engine_name);
  }
}

TEST_CASE("Sirius configuration rejects negative host capacity bytes", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  fs::path cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "invalid_memory_host_capacity_negative.yaml";

  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(config.load_from_file(cfg),
                      Catch::Matchers::ContainsSubstring("memory.host.capacity_bytes") &&
                        Catch::Matchers::ContainsSubstring("byte value must be non-negative"));
}

TEST_CASE("Sirius configuration validates MARK join build switch ratio", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config config;
  auto const default_ratio = config.get_operator_params().mark_join_build_switch_ratio;
  REQUIRE_THROWS_WITH(config.load_from_file(data_dir / "invalid_mark_join_switch_negative.yaml"),
                      Catch::Matchers::ContainsSubstring("mark_join_build_switch_ratio") &&
                        Catch::Matchers::ContainsSubstring("value out of range"));
  REQUIRE(config.get_operator_params().mark_join_build_switch_ratio == Approx(default_ratio));
  REQUIRE_THROWS_WITH(config.load_from_file(data_dir / "invalid_mark_join_switch_nan.yaml"),
                      Catch::Matchers::ContainsSubstring("mark_join_build_switch_ratio") &&
                        Catch::Matchers::ContainsSubstring("value out of range"));
  REQUIRE(config.get_operator_params().mark_join_build_switch_ratio == Approx(default_ratio));
  REQUIRE_NOTHROW(config.load_from_file(data_dir / "valid_mark_join_switch_zero.yaml"));
  REQUIRE(config.get_operator_params().mark_join_build_switch_ratio == Approx(0.0));
}

TEST_CASE("Sirius YAML rejects invalid dynamic-filter thresholds", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  struct invalid_config {
    const char* fixture;
    const char* setting;
  };
  const invalid_config cases[] = {
    {"invalid_dynamic_filter_domain_coverage_threshold.yaml",
     "dynamic_filter_domain_coverage_threshold"},
    {"invalid_dynamic_filter_domain_coverage_threshold_nan.yaml",
     "dynamic_filter_domain_coverage_threshold"},
    {"invalid_dynamic_filter_keep_threshold_negative.yaml", "dynamic_filter_keep_threshold"},
    {"invalid_dynamic_filter_keep_threshold_above_one.yaml", "dynamic_filter_keep_threshold"},
    {"invalid_dynamic_filter_keep_threshold_nan.yaml", "dynamic_filter_keep_threshold"},
    {"invalid_dynamic_filter_inlist_max_l2_fraction_negative.yaml",
     "dynamic_filter_inlist_max_l2_fraction"},
    {"invalid_dynamic_filter_inlist_max_l2_fraction_above_one.yaml",
     "dynamic_filter_inlist_max_l2_fraction"},
    {"invalid_dynamic_filter_inlist_max_l2_fraction_nan.yaml",
     "dynamic_filter_inlist_max_l2_fraction"},
  };

  for (auto const& invalid : cases) {
    INFO("fixture=" << invalid.fixture << " setting=" << invalid.setting);
    auto const path = data_dir / invalid.fixture;
    REQUIRE(fs::is_regular_file(path));

    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(config.load_from_file(path),
                        Catch::Matchers::ContainsSubstring(invalid.setting) &&
                          Catch::Matchers::ContainsSubstring("value out of range"));
  }

  sirius::sirius_config config;
  REQUIRE_NOTHROW(
    config.load_from_file(data_dir / "valid_dynamic_filter_threshold_boundaries.yaml"));
  REQUIRE(config.get_operator_params().dynamic_filter_domain_coverage_threshold == Approx(1.5));
  REQUIRE(config.get_operator_params().dynamic_filter_keep_threshold == Approx(0.0));
  REQUIRE(config.get_operator_params().dynamic_filter_inlist_max_l2_fraction == Approx(0.0));
}

TEST_CASE("Sirius configuration rejects invalid GPU topology selections", "[sirius][config]")
{
  struct invalid_config {
    const char* fixture;
    const char* expected;
  };
  const invalid_config cases[] = {
    {"invalid_topology_empty_gpu_ids.yaml", "at least one device id"},
    {"invalid_topology_negative_gpu_id.yaml", "only non-negative device ids"},
    {"invalid_topology_duplicate_gpu_ids.yaml", "duplicate device ids"},
    {"invalid_topology_gpu_ids_and_num_gpus.yaml", "mutually exclusive"},
    {"invalid_topology_negative_num_gpus.yaml", "num_gpus': must be a nonnegative integer"},
  };

  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";
  for (auto const& invalid : cases) {
    INFO("fixture=" << invalid.fixture);
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(config.load_from_file(data_dir / invalid.fixture),
                        Catch::Matchers::ContainsSubstring("'sirius.topology") &&
                          Catch::Matchers::ContainsSubstring(invalid.expected));
  }
}

TEST_CASE("Sirius configuration rejects invalid compression retention fractions",
          "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";
  sirius::sirius_config config;
  for (auto const* fixture : {"invalid_compression_fraction_negative.yaml",
                              "invalid_compression_fraction_nan.yaml",
                              "invalid_compression_fraction_infinity.yaml"}) {
    INFO("fixture=" << fixture);
    REQUIRE_THROWS_WITH(config.load_from_file(data_dir / fixture),
                        Catch::Matchers::ContainsSubstring("max_compressed_fraction"));
  }
}

TEST_CASE("Sirius configuration accepts intentional compression retention fraction boundaries",
          "[sirius][config]")
{
  std::source_location loc    = std::source_location::current();
  auto const data_dir         = fs::path(loc.file_name()).parent_path() / "data";
  auto const require_fraction = [&data_dir](char const* fixture, double expected) {
    INFO("fixture=" << fixture);
    sirius::sirius_config config;
    REQUIRE_NOTHROW(config.load_from_file(data_dir / fixture));
    REQUIRE(config.get_compression_config().max_compressed_fraction == Approx(expected));
  };

  require_fraction("valid_compression_fraction_zero.yaml", 0.0);
  require_fraction("valid_compression_fraction_above_one.yaml", 1.5);
}

TEST_CASE("Sirius configuration loads the pin compression table size gate", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config config;
  REQUIRE_NOTHROW(config.load_from_file(data_dir / "valid_pin_min_table_device_fraction.yaml"));
  REQUIRE(config.get_compression_config().min_table_device_fraction == Approx(0.05));

  sirius::sirius_config negative;
  REQUIRE_THROWS_WITH(
    negative.load_from_file(data_dir / "invalid_pin_min_table_device_fraction.yaml"),
    Catch::Matchers::ContainsSubstring("min_table_device_fraction"));
}

TEST_CASE("Sirius configuration loads spill compression settings", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config config;
  REQUIRE_NOTHROW(config.load_from_file(data_dir / "valid_spill_compression.yaml"));
  auto const& compression = config.get_compression_config();
  REQUIRE(compression.enable_spill_compression);
  REQUIRE(compression.spill_min_batch_bytes == 32ULL * 1024 * 1024);
  REQUIRE(compression.spill_max_compressed_fraction == Approx(0.5));
  REQUIRE(compression.max_compressed_fraction ==
          Approx(sirius::compression_config{}.max_compressed_fraction));
  REQUIRE(compression.spill_encode_reserve_fraction == Approx(0.25));
  REQUIRE(compression.spill_read_cache_max_bytes == 4ULL * 1024 * 1024);
  REQUIRE(sirius::compression_config{}.spill_read_cache_max_bytes == 64ULL * 1024 * 1024);
  REQUIRE(compression.spill_whole_decode_max_bytes == 8ULL * 1024 * 1024);
  REQUIRE(sirius::compression_config{}.spill_whole_decode_max_bytes == 256ULL * 1024 * 1024);

  sirius::sirius_config negative_fraction;
  REQUIRE_THROWS_WITH(negative_fraction.load_from_file(
                        data_dir / "invalid_spill_max_compressed_fraction_negative.yaml"),
                      Catch::Matchers::ContainsSubstring("spill_max_compressed_fraction"));

  for (auto const* fixture : {"invalid_spill_encode_reserve_fraction_above_one.yaml",
                              "invalid_spill_encode_reserve_fraction_negative.yaml",
                              "invalid_spill_encode_reserve_fraction_nan.yaml"}) {
    INFO("fixture=" << fixture);
    sirius::sirius_config rejected;
    REQUIRE_THROWS_WITH(rejected.load_from_file(data_dir / fixture),
                        Catch::Matchers::ContainsSubstring("spill_encode_reserve_fraction"));
  }
}

TEST_CASE("Sirius configuration keeps task creation policy internal", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  SECTION("explicit strategy is rejected with removal guidance")
  {
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(
      config.load_from_file(data_dir / "invalid_task_creator_strategy.yaml"),
      Catch::Matchers::ContainsSubstring("sirius.executor.task_creator.strategy") &&
        Catch::Matchers::ContainsSubstring("removed") &&
        Catch::Matchers::ContainsSubstring("remove this key"));
    CHECK(config.get_task_creator_config().strategy == sirius::creator::request_type::active);
  }

  SECTION("omitted strategy retains the active demand-driven default")
  {
    sirius::sirius_config config;
    REQUIRE_NOTHROW(config.load_from_file(data_dir / "valid_task_creator_strategy_omitted.yaml"));
    CHECK(config.get_task_creator_config().strategy == sirius::creator::request_type::active);
    CHECK(config.get_task_creator_config().priority == sirius::creator::priority_order::source);
  }

  SECTION("explicit priority order is rejected with removal guidance")
  {
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(
      config.load_from_file(data_dir / "invalid_task_creator_priority_order.yaml"),
      Catch::Matchers::ContainsSubstring("sirius.executor.task_creator.priority_order") &&
        Catch::Matchers::ContainsSubstring("removed") &&
        Catch::Matchers::ContainsSubstring("remove this key"));
    CHECK(config.get_task_creator_config().priority == sirius::creator::priority_order::source);
  }
}

namespace {

void require_shared_operator_defaults(const sirius::operator_params& params, uint64_t batch)
{
  REQUIRE(params.scan_task_batch_size == batch);
  REQUIRE(params.hash_partition_bytes == batch);
  REQUIRE(params.concat_batch_bytes == batch);
  REQUIRE(params.cross_join_task_bytes == batch);
  REQUIRE(params.sort_sample_bytes == 0);
  REQUIRE(params.max_build_hash_table_bytes == 8 * batch);
  REQUIRE(params.max_build_probe_resident_bytes == 8 * batch);
  REQUIRE(params.max_dynamic_filter_bloom_bytes_per_gpu() == 4 * batch);
}

fs::path config_fixture(std::string const& name)
{
  std::source_location loc = std::source_location::current();
  return fs::path(loc.file_name()).parent_path() / "data" / name;
}

uint64_t expected_effective_batch(const sirius::sirius_config& config)
{
  std::optional<uint64_t> min_capacity;
  for (auto const& space : config.get_memory_space_configs()) {
    auto const* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space);
    if (gpu == nullptr || gpu->memory_capacity == 0) { continue; }
    auto const capacity = static_cast<uint64_t>(gpu->memory_capacity);
    min_capacity        = min_capacity ? std::min(*min_capacity, capacity) : capacity;
  }
  REQUIRE(min_capacity.has_value());
  return std::min(sirius::config::derived_default_batch_size(),
                  std::max<uint64_t>(1, *min_capacity / 40));
}

}  // namespace

TEST_CASE("Sirius derives GPU pipeline affinity from hardware topology", "[sirius][config]")
{
  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(config.load_from_file(config_fixture("invalid_pipeline_cpu_affinity.yaml")),
                      Catch::Matchers::ContainsSubstring(
                        "unknown config key: 'cpu_affinity' in sirius.executor.pipeline"));
}

TEST_CASE("operator batch defaults use the smallest low-level GPU capacity",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  config.load_from_file(config_fixture("effective_operator_defaults_low_level.yaml"));

  constexpr uint64_t effective_capacity = 256ULL * 1024 * 1024;
  constexpr uint64_t expected_batch     = effective_capacity / 40;
  require_shared_operator_defaults(config.get_operator_params(), expected_batch);
}

TEST_CASE("operator batch defaults use the high-level GPU usage limit",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  config.load_from_file(config_fixture("effective_operator_defaults_high_level.yaml"));

  constexpr uint64_t effective_capacity = 256ULL * 1024 * 1024;
  constexpr uint64_t expected_batch     = effective_capacity / 40;
  require_shared_operator_defaults(config.get_operator_params(), expected_batch);
}

TEST_CASE("operator batch defaults use an explicit high-level GPU usage fraction",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  config.load_from_file(config_fixture("minimal.yaml"));

  require_shared_operator_defaults(config.get_operator_params(), expected_effective_batch(config));
  REQUIRE(config.get_task_creator_config().thread_pool.thread_name_prefix == "task_creator");
  REQUIRE(config.get_gpu_pipeline_executor_config().thread_name_prefix == "gpu_pipeline");
  REQUIRE(config.get_downgrade_executor_config().thread_pool.thread_name_prefix == "downgrade");
  REQUIRE(config.get_scan_manager_config().thread_pool.thread_name_prefix == "scan_manager");
}

TEST_CASE("Sirius keeps executor thread-name prefixes internal", "[sirius][config]")
{
  struct invalid_prefix {
    const char* fixture;
    const char* context;
  };
  constexpr std::array cases{
    invalid_prefix{"invalid_task_creator_thread_name_prefix.yaml",
                   "in sirius.executor.task_creator"},
    invalid_prefix{"invalid_pipeline_thread_name_prefix.yaml", "in sirius.executor.pipeline"},
    invalid_prefix{"invalid_downgrade_thread_name_prefix.yaml", "in sirius.executor.downgrade"},
    invalid_prefix{"invalid_scan_manager_thread_name_prefix.yaml",
                   "in sirius.executor.scan_manager"},
  };

  for (auto const& test : cases) {
    INFO("fixture=" << test.fixture);
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(
      config.load_from_file(config_fixture(test.fixture)),
      Catch::Matchers::ContainsSubstring("unknown config key: 'thread_name_prefix'") &&
        Catch::Matchers::ContainsSubstring(test.context));
  }
}

TEST_CASE("explicit operator batch values override effective-capacity defaults",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  config.load_from_file(config_fixture("effective_operator_defaults_explicit.yaml"));

  constexpr uint64_t mib = 1024ULL * 1024;
  auto const& params     = config.get_operator_params();
  REQUIRE(params.scan_task_batch_size == 1 * mib);
  REQUIRE(params.hash_partition_bytes == 2 * mib);
  REQUIRE(params.concat_batch_bytes == 3 * mib);
  REQUIRE(params.sort_sample_bytes == 4 * mib);
  REQUIRE(params.max_build_hash_table_bytes == 5 * mib);
  REQUIRE(params.cross_join_task_bytes == 6 * mib);
  REQUIRE(params.max_build_probe_resident_bytes == 7 * mib);
}

TEST_CASE(
  "BUILD_PROBE index budget follows startup hash partitions and residency stays batch-derived",
  "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  config.load_from_file(config_fixture("operator_defaults_hash_partition_only.yaml"));

  constexpr uint64_t mib = 1024ULL * 1024;
  auto const& params     = config.get_operator_params();
  REQUIRE(params.hash_partition_bytes == 3 * mib);
  REQUIRE(params.max_build_hash_table_bytes == 24 * mib);
  REQUIRE(params.max_build_probe_resident_bytes == 8 * expected_effective_batch(config));
}

TEST_CASE("startup BUILD_PROBE budgets remain independent through SET and RESET",
          "[sirius][config][operator_defaults][isolated_context]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};
  auto const cfg = config_fixture("operator_defaults_hash_partition_only.yaml");
  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  constexpr uint64_t mib              = 1024ULL * 1024;
  constexpr uint64_t index_default    = 24 * mib;
  constexpr uint64_t resident_default = 8 * ((256 * mib) / 40);
  auto execute                        = [&](char const* sql) {
    auto result = con.Query(sql);
    REQUIRE(result != nullptr);
    if (result->HasError()) { INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
  };
  auto require_budgets = [&](uint64_t index, uint64_t resident) {
    auto result = con.Query(R"(
      SELECT current_setting('max_build_hash_table_bytes')::UBIGINT,
             current_setting('max_build_probe_resident_bytes')::UBIGINT
    )");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->Collection().GetValue(0, 0).GetValue<uint64_t>() == index);
    REQUIRE(result->Collection().GetValue(1, 0).GetValue<uint64_t>() == resident);
    auto const& params = duckdb::session_operator_params(*con.context);
    REQUIRE(params.max_build_hash_table_bytes == index);
    REQUIRE(params.max_build_probe_resident_bytes == resident);
  };

  require_budgets(index_default, resident_default);
  execute("SET hash_partition_bytes = 99");
  require_budgets(index_default, resident_default);
  execute("SET max_build_hash_table_bytes = 123");
  execute("SET max_build_probe_resident_bytes = 456");
  require_budgets(123, 456);
  execute("RESET max_build_hash_table_bytes");
  execute("RESET max_build_probe_resident_bytes");
  require_budgets(index_default, resident_default);
  REQUIRE(duckdb::session_operator_params(*con.context).hash_partition_bytes == 99);
  execute("RESET hash_partition_bytes");
  REQUIRE(duckdb::session_operator_params(*con.context).hash_partition_bytes == 3 * mib);
  require_budgets(index_default, resident_default);
}

TEST_CASE("dynamic-filter Bloom budget follows scan size through SET and RESET",
          "[sirius][config][operator_defaults][dynamic_filter][isolated_context]")
{
  std::optional<std::string> original_test_options;
  if (auto const* value = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS")) {
    original_test_options = value;
  }
  finally cleanup_env{[&]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
    if (original_test_options) {
      setenv("SIRIUS_ENABLE_TEST_OPTIONS", original_test_options->c_str(), 1);
    } else {
      unsetenv("SIRIUS_ENABLE_TEST_OPTIONS");
    }
  }};
  auto const cfg = config_fixture("operator_defaults_scan_only.yaml");
  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);
  setenv("SIRIUS_ENABLE_TEST_OPTIONS", "1", 1);
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto execute = [&](char const* sql) {
    auto result = con.Query(sql);
    REQUIRE(result != nullptr);
    if (result->HasError()) { INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
  };
  auto require_budget = [&](uint64_t expected) {
    CHECK(duckdb::session_operator_params(*con.context).max_dynamic_filter_bloom_bytes_per_gpu() ==
          expected);
  };
  constexpr uint64_t startup_budget = 32ULL << 20;
  require_budget(startup_budget);
  execute("SET scan_task_batch_size = 99");
  require_budget(4 * 99);
  REQUIRE(con.Query("SET max_dynamic_filter_bloom_bytes_per_gpu = 123")->HasError());
  REQUIRE(con.Query("RESET max_dynamic_filter_bloom_bytes_per_gpu")->HasError());
  execute("RESET scan_task_batch_size");
  require_budget(startup_budget);
  CHECK(duckdb::session_operator_params(*con.context).scan_task_batch_size == (8ULL << 20));
}

TEST_CASE("ordinary defaults stay physical-memory-derived without an explicit GPU cap",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  auto const physical_default = sirius::config::derived_default_batch_size();
  config.load_from_file(config_fixture("effective_operator_defaults_high_level.yaml"));
  config.apply_defaults();

  require_shared_operator_defaults(config.get_operator_params(), physical_default);
}

TEST_CASE("null GPU usage limits do not enable effective-capacity defaults",
          "[sirius][config][operator_defaults]")
{
  const char* fixtures[] = {"effective_operator_defaults_null_bytes.yaml",
                            "effective_operator_defaults_null_fraction.yaml"};

  for (auto const* fixture : fixtures) {
    INFO("fixture=" << fixture);
    sirius::sirius_config config;
    auto const physical_default = sirius::config::derived_default_batch_size();

    config.load_from_file(config_fixture(fixture));
    require_shared_operator_defaults(config.get_operator_params(), physical_default);
  }
}

TEST_CASE("repeated loads clear explicit and cap-derived operator values",
          "[sirius][config][operator_defaults]")
{
  sirius::sirius_config config;
  auto const physical_default = sirius::config::derived_default_batch_size();

  config.load_from_file(config_fixture("effective_operator_defaults_explicit.yaml"));
  REQUIRE(config.get_operator_params().scan_task_batch_size == 1ULL * 1024 * 1024);

  config.load_from_file(config_fixture("effective_operator_defaults_high_level.yaml"));
  constexpr uint64_t capped_default = (256ULL * 1024 * 1024) / 40;
  require_shared_operator_defaults(config.get_operator_params(), capped_default);

  config.load_from_file(config_fixture("effective_operator_defaults_uncapped.yaml"));
  require_shared_operator_defaults(config.get_operator_params(), physical_default);
}

TEST_CASE("effective-capacity defaults seed DuckDB SET and RESET",
          "[sirius][context][config][operator_defaults][isolated_context]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  auto const cfg = config_fixture("effective_operator_defaults_high_level.yaml");
  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  constexpr uint64_t expected_batch = (256ULL * 1024 * 1024) / 40;

  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  auto gpu_only = con.Query("SET enable_duckdb_fallback = false");
  REQUIRE(gpu_only != nullptr);
  REQUIRE_FALSE(gpu_only->HasError());
  auto const before = sirius_ctx->get_transparent_execution_stats();

  auto settings = con.Query(R"(
    SELECT current_setting('scan_task_batch_size')::UBIGINT,
           current_setting('hash_partition_bytes')::UBIGINT,
           current_setting('concat_batch_bytes')::UBIGINT,
           current_setting('sort_sample_bytes')::UBIGINT,
           current_setting('max_build_hash_table_bytes')::UBIGINT,
           current_setting('max_build_probe_resident_bytes')::UBIGINT
  )");
  REQUIRE(settings != nullptr);
  REQUIRE_FALSE(settings->HasError());
  REQUIRE(settings->Collection().GetValue(0, 0).GetValue<uint64_t>() == expected_batch);
  REQUIRE(settings->Collection().GetValue(1, 0).GetValue<uint64_t>() == expected_batch);
  REQUIRE(settings->Collection().GetValue(2, 0).GetValue<uint64_t>() == expected_batch);
  REQUIRE(settings->Collection().GetValue(3, 0).GetValue<uint64_t>() == 0);
  REQUIRE(settings->Collection().GetValue(4, 0).GetValue<uint64_t>() == 8 * expected_batch);
  REQUIRE(settings->Collection().GetValue(5, 0).GetValue<uint64_t>() == 8 * expected_batch);

  require_shared_operator_defaults(duckdb::session_operator_params(*con.context), expected_batch);

  auto set = con.Query("SET scan_task_batch_size = 99");
  REQUIRE(set != nullptr);
  REQUIRE_FALSE(set->HasError());
  auto set_readback = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(set_readback != nullptr);
  REQUIRE_FALSE(set_readback->HasError());
  REQUIRE(set_readback->Collection().GetValue(0, 0).GetValue<uint64_t>() == 99);
  REQUIRE(duckdb::session_operator_params(*con.context).scan_task_batch_size == 99);

  auto reset_setting = con.Query("RESET scan_task_batch_size");
  REQUIRE(reset_setting != nullptr);
  REQUIRE_FALSE(reset_setting->HasError());
  auto reset = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(reset != nullptr);
  REQUIRE_FALSE(reset->HasError());
  REQUIRE(reset->Collection().GetValue(0, 0).GetValue<uint64_t>() == expected_batch);
  REQUIRE(duckdb::session_operator_params(*con.context).scan_task_batch_size == expected_batch);

  // All three settings queries must execute on GPU without a hidden CPU replay.
  auto const after = sirius_ctx->get_transparent_execution_stats();
  REQUIRE(after.successful_rebinds == before.successful_rebinds + 3);
  REQUIRE(after.executions == before.executions + 3);
  REQUIRE(after.fallbacks == before.fallbacks);
  REQUIRE(after.runtime_fallbacks == before.runtime_fallbacks);
}

TEST_CASE("Sirius configuration rejects invalid downgrade hysteresis", "[sirius][config]")
{
  struct invalid_config {
    const char* fixture;
    const char* scope;
    const char* constraint;
  };

  const invalid_config cases[] = {
    {"invalid_memory_gpu_downgrade_zero.yaml", "sirius.memory.gpu", "greater than zero"},
    {"invalid_memory_gpu_downgrade_equal.yaml",
     "sirius.memory.gpu",
     "less than downgrade_trigger_fraction"},
    {"invalid_memory_gpu_downgrade_reversed.yaml",
     "sirius.memory.gpu",
     "less than downgrade_trigger_fraction"},
    {"invalid_memory_host_downgrade_zero.yaml", "sirius.memory.host", "greater than zero"},
    {"invalid_memory_host_downgrade_equal.yaml",
     "sirius.memory.host",
     "less than downgrade_trigger_fraction"},
    {"invalid_memory_host_downgrade_reversed.yaml",
     "sirius.memory.host",
     "less than downgrade_trigger_fraction"},
    {"invalid_space_gpu_downgrade_zero.yaml", "sirius.space.gpu", "greater than zero"},
    {"invalid_space_gpu_downgrade_equal.yaml",
     "sirius.space.gpu",
     "less than downgrade_trigger_fraction"},
    {"invalid_space_gpu_downgrade_reversed.yaml",
     "sirius.space.gpu",
     "less than downgrade_trigger_fraction"},
    {"invalid_space_host_downgrade_zero.yaml", "sirius.space.host", "greater than zero"},
    {"invalid_space_host_downgrade_equal.yaml",
     "sirius.space.host",
     "less than downgrade_trigger_fraction"},
    {"invalid_space_host_downgrade_reversed.yaml",
     "sirius.space.host",
     "less than downgrade_trigger_fraction"},
  };

  for (auto const& invalid : cases) {
    INFO("fixture=" << invalid.fixture << " surface=" << invalid.scope
                    << " constraint=" << invalid.constraint);
    std::source_location loc = std::source_location::current();
    auto const path          = fs::path(loc.file_name()).parent_path() / "data" / invalid.fixture;
    REQUIRE(fs::is_regular_file(path));

    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(config.load_from_file(path),
                        Catch::Matchers::ContainsSubstring(invalid.scope) &&
                          Catch::Matchers::ContainsSubstring("downgrade_stop_fraction") &&
                          Catch::Matchers::ContainsSubstring(invalid.constraint));
  }
}

TEST_CASE("Sirius downgrade hysteresis accepts omitted, null, and one-sided defaults",
          "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";
  const char* fixtures[]   = {"valid_memory_downgrade_omitted.yaml",
                              "valid_memory_downgrade_partial_defaults.yaml",
                              "valid_space_downgrade_omitted.yaml",
                              "valid_space_downgrade_partial_defaults.yaml"};

  for (auto const* fixture : fixtures) {
    INFO("fixture=" << fixture);
    auto const path = data_dir / fixture;
    REQUIRE(fs::is_regular_file(path));

    sirius::sirius_config config;
    REQUIRE_NOTHROW(config.load_from_file(path));
  }
}

TEST_CASE("Sirius high-level GPU config keeps per-stream tracking internal", "[sirius][config]")
{
  sirius::sirius_config config;
  REQUIRE_THROWS_WITH(
    config.load_from_file(config_fixture("invalid_memory_gpu_per_stream_reservation.yaml")),
    Catch::Matchers::ContainsSubstring(
      "unknown config key: 'track_per_stream_reservation' in sirius.memory.gpu"));
}

TEST_CASE("Sirius configuration rejects conflicting memory budget forms", "[sirius][config]")
{
  struct invalid_config {
    const char* filename;
    const char* context;
    const char* first;
    const char* second;
  };
  const invalid_config cases[] = {
    {"invalid_memory_gpu_usage_limit_both.yaml",
     "memory.gpu",
     "usage_limit_bytes",
     "usage_limit_fraction"},
    {"invalid_memory_gpu_reservation_limit_both.yaml",
     "memory.gpu",
     "reservation_limit_bytes",
     "reservation_limit_fraction"},
    {"invalid_memory_host_capacity_both.yaml",
     "memory.host",
     "capacity_bytes",
     "capacity_fraction"},
    {"invalid_memory_host_reservation_limit_both.yaml",
     "memory.host",
     "reservation_limit_bytes",
     "reservation_limit_fraction"},
  };

  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";
  for (auto const& test : cases) {
    INFO(test.filename);
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(config.load_from_file(data_dir / test.filename),
                        Catch::Matchers::ContainsSubstring(test.context) &&
                          Catch::Matchers::ContainsSubstring(test.first) &&
                          Catch::Matchers::ContainsSubstring(test.second) &&
                          Catch::Matchers::ContainsSubstring("mutually exclusive"));
  }
}

TEST_CASE("Sirius configuration accepts one form of each memory budget", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "valid_memory_budget_single_forms.yaml";

  sirius::sirius_config config;
  REQUIRE_NOTHROW(config.load_from_file(cfg));
}

TEST_CASE("Sirius configuration treats null memory budget forms as absent", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const cfg =
    fs::path(loc.file_name()).parent_path() / "data" / "valid_memory_budget_null_alternates.yaml";

  sirius::sirius_config config;
  REQUIRE_NOTHROW(config.load_from_file(cfg));
  require_shared_operator_defaults(config.get_operator_params(), expected_effective_batch(config));
}

TEST_CASE("DuckDB setting rejects zero hash partition bytes without a Sirius context",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto result = con.Query("SET hash_partition_bytes = 0");
  REQUIRE(result != nullptr);
  REQUIRE(result->HasError());
  REQUIRE_THAT(
    result->GetError(),
    Catch::Matchers::ContainsSubstring("hash_partition_bytes must be greater than zero"));
}

TEST_CASE("DuckDB setting rejects zero scan task batch bytes without a Sirius context",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto before = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(before != nullptr);
  REQUIRE_FALSE(before->HasError());
  auto const expected = before->Collection().GetValue(0, 0).GetValue<uint64_t>();

  auto zero = con.Query("SET scan_task_batch_size = 0");
  REQUIRE(zero != nullptr);
  REQUIRE(zero->HasError());
  REQUIRE_THAT(
    zero->GetError(),
    Catch::Matchers::ContainsSubstring("scan_task_batch_size must be greater than zero"));

  auto after = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(after != nullptr);
  REQUIRE_FALSE(after->HasError());
  REQUIRE(after->Collection().GetValue(0, 0).GetValue<uint64_t>() == expected);
}

TEST_CASE("DuckDB setting rejects negative byte values without mutation",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto before = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(before != nullptr);
  REQUIRE_FALSE(before->HasError());
  auto const expected = before->Collection().GetValue(0, 0).GetValue<uint64_t>();

  auto negative = con.Query("SET scan_task_batch_size = -1");
  REQUIRE(negative != nullptr);
  REQUIRE(negative->HasError());

  auto after = con.Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE(after != nullptr);
  REQUIRE_FALSE(after->HasError());
  REQUIRE(after->Collection().GetValue(0, 0).GetValue<uint64_t>() == expected);
}

TEST_CASE("DuckDB setting rejects invalid compression retention fractions without a Sirius context",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  for (auto const* value : {"-0.1", "'NaN'", "'Infinity'"}) {
    INFO("value=" << value);
    auto result =
      con.Query("SET pin_table_compression_max_compressed_fraction = " + std::string(value));
    REQUIRE(result != nullptr);
    REQUIRE(result->HasError());
    REQUIRE_THAT(
      result->GetError(),
      Catch::Matchers::ContainsSubstring(
        "pin_table_compression_max_compressed_fraction must be finite and non-negative"));
  }

  for (auto const* value : {"0", "1.5"}) {
    INFO("value=" << value);
    auto result =
      con.Query("SET pin_table_compression_max_compressed_fraction = " + std::string(value));
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
  }
}

TEST_CASE("YAML-backed operator and compression settings are DuckDB defaults",
          "[sirius][context][config][isolated_context]")
{
  // The fixture turns spill compression on, which applies to the whole process.
  auto const saved_spill_settings = sirius::compression::get_spill_compression_settings();
  finally cleanup_env{[saved_spill_settings]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
    sirius::compression::set_spill_compression_settings(saved_spill_settings);
  }};

  std::source_location loc = std::source_location::current();
  fs::path cfg = fs::path(loc.file_name()).parent_path() / "data" / "setting_defaults.yaml";

  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);

  auto settings = con.Query(R"(
    SELECT
      current_setting('scan_task_batch_size')::UBIGINT,
      current_setting('max_sort_partition_bytes')::UBIGINT,
      current_setting('max_sort_partition_memory_fraction')::DOUBLE,
      current_setting('hash_partition_bytes')::UBIGINT,
      current_setting('concat_batch_bytes')::UBIGINT,
      current_setting('sort_sample_bytes')::UBIGINT,
      current_setting('max_build_hash_table_bytes')::UBIGINT,
      current_setting('max_broadcast_join_size')::UBIGINT,
      current_setting('mark_join_build_switch_ratio')::DOUBLE,
      current_setting('enable_dynamic_filter')::BOOLEAN,
      current_setting('enable_dynamic_zone_map_filter')::BOOLEAN,
      current_setting('dynamic_filter_domain_coverage_threshold')::DOUBLE,
      current_setting('dynamic_filter_keep_threshold')::DOUBLE,
      current_setting('enable_pinned_zone_map_pruning')::BOOLEAN,
      current_setting('enable_compressed_materialization')::BOOLEAN,
      current_setting('pin_table_compression')::BOOLEAN,
      current_setting('pin_table_input_compression_plan_dir')::VARCHAR,
      current_setting('pin_table_compression_min_batch_size_bytes')::UBIGINT,
      current_setting('pin_table_compression_max_compressed_fraction')::DOUBLE,
      current_setting('dynamic_filter_inlist_max_l2_fraction')::DOUBLE,
      current_setting('enable_dynamic_filter_multi_partition')::BOOLEAN,
      current_setting('max_build_probe_resident_bytes')::UBIGINT,
      current_setting('spill_compression')::BOOLEAN,
      current_setting('pin_table_prove_unique_keys')::BOOLEAN,
      current_setting('pin_table_unique_exact_max_bytes')::UBIGINT,
      current_setting('enable_dictionary_carrier')::BOOLEAN,
      current_setting('iceberg_equality_key_bounds_max_bytes')::UBIGINT,
      current_setting('iceberg_equality_key_bounds_max_comparisons')::UBIGINT,
      current_setting('iceberg_equality_key_bound_max_length')::UBIGINT,
      current_setting('enable_dynamic_filter_row_group_pruning')::BOOLEAN
  )");
  REQUIRE(settings != nullptr);
  REQUIRE_FALSE(settings->HasError());
  REQUIRE_FALSE(settings->Collection().GetValue(29, 0).GetValue<bool>());

  constexpr uint64_t mib = 1024ULL * 1024;
  REQUIRE(settings->Collection().GetValue(0, 0).GetValue<uint64_t>() == 1 * mib);
  REQUIRE(settings->Collection().GetValue(1, 0).GetValue<uint64_t>() == 2 * mib);
  REQUIRE(settings->Collection().GetValue(2, 0).GetValue<double>() == Approx(0.25));
  REQUIRE(settings->Collection().GetValue(3, 0).GetValue<uint64_t>() == 3 * mib);
  REQUIRE(settings->Collection().GetValue(4, 0).GetValue<uint64_t>() == 4 * mib);
  REQUIRE(settings->Collection().GetValue(5, 0).GetValue<uint64_t>() == 5 * mib);
  REQUIRE(settings->Collection().GetValue(6, 0).GetValue<uint64_t>() == 6 * mib);
  REQUIRE(settings->Collection().GetValue(7, 0).GetValue<uint64_t>() == 7 * mib);
  REQUIRE(settings->Collection().GetValue(8, 0).GetValue<double>() == Approx(3.0));
  REQUIRE_FALSE(settings->Collection().GetValue(9, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(10, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(11, 0).GetValue<double>() == Approx(0.8));
  REQUIRE(settings->Collection().GetValue(12, 0).GetValue<double>() == Approx(0.7));
  REQUIRE_FALSE(settings->Collection().GetValue(13, 0).GetValue<bool>());
  REQUIRE_FALSE(settings->Collection().GetValue(14, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(15, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(16, 0).GetValue<std::string>() ==
          "/tmp/sirius-compression-plans");
  REQUIRE(settings->Collection().GetValue(17, 0).GetValue<uint64_t>() == 8 * mib);
  REQUIRE(settings->Collection().GetValue(18, 0).GetValue<double>() == Approx(0.6));
  REQUIRE(settings->Collection().GetValue(19, 0).GetValue<double>() == Approx(0.4));
  REQUIRE(settings->Collection().GetValue(20, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(21, 0).GetValue<uint64_t>() == 9 * mib);
  REQUIRE(settings->Collection().GetValue(26, 0).GetValue<uint64_t>() == 10 * mib);
  REQUIRE(settings->Collection().GetValue(27, 0).GetValue<uint64_t>() == 1234);
  REQUIRE(settings->Collection().GetValue(28, 0).GetValue<uint64_t>() == 48);
  // The three limits have no NULL, and a refused SET leaves the value as it was.
  for (auto const* name : {"iceberg_equality_key_bounds_max_bytes",
                           "iceberg_equality_key_bounds_max_comparisons",
                           "iceberg_equality_key_bound_max_length"}) {
    CAPTURE(name);
    REQUIRE(con.Query("SET " + std::string(name) + " = NULL")->HasError());
  }
  REQUIRE(duckdb::session_operator_params(*con.context).iceberg_equality_key_bound_max_length ==
          48);
  auto check_delete_limit = [&](uint64_t expected) {
    auto value = con.Query("SELECT current_setting('iceberg_position_delete_max_files')");
    REQUIRE_FALSE(value->HasError());
    REQUIRE(value->Collection().GetValue(0, 0).GetValue<uint64_t>() == expected);
    REQUIRE(duckdb::session_operator_params(*con.context).iceberg_position_delete_max_files ==
            expected);
  };
  check_delete_limit(8);
  REQUIRE_FALSE(con.Query("SET iceberg_position_delete_max_files = 1")->HasError());
  for (auto const* invalid : {"0", "-1", "NULL"})
    REQUIRE(
      con.Query(std::string("SET iceberg_position_delete_max_files = ") + invalid)->HasError());
  check_delete_limit(1);
  REQUIRE_FALSE(con.Query("RESET iceberg_position_delete_max_files")->HasError());
  check_delete_limit(8);
  REQUIRE(duckdb::session_operator_params(*con.context).max_dynamic_filter_bloom_bytes_per_gpu() ==
          4 * mib);
  for (auto const* name : {"enable_late_materialization",
                           "enable_fused_scan_filter",
                           "enable_low_cardinality_groupby"}) {
    CAPTURE(name);
    auto check = [&] {
      auto value = con.Query("SELECT current_setting('" + std::string(name) + "')");
      REQUIRE_FALSE(value->HasError());
      REQUIRE_FALSE(value->Collection().GetValue(0, 0).GetValue<bool>());
    };
    check();
    REQUIRE_FALSE(con.Query("SET " + std::string(name) + " = true")->HasError());
    REQUIRE_FALSE(con.Query("RESET " + std::string(name))->HasError());
    check();
  }
  // A YAML override is the registered default restored by RESET for every new threshold.
  for (auto const& [name, initial] :
       {std::pair{"late_materialization_min_boundaries", "2"},
        std::pair{"late_materialization_min_value_x_boundaries", "64"},
        std::pair{"late_materialization_count_defer", "true"},
        std::pair{"late_materialization_min_value_compressed", "3"},
        std::pair{"fused_scan_diagnostics", "true"},
        std::pair{"fused_scan_max_selectivity", "0.25"},
        std::pair{"fused_scan_full_route_max_selectivity", "0.05"},
        std::pair{"fused_scan_index_walk_max_selectivity", "0.08"},
        std::pair{"fused_scan_max_membership_sources", "4"}}) {
    CAPTURE(name);
    auto check = [&] {
      auto result = con.Query("SELECT current_setting('" + std::string(name) + "') = " + initial);
      REQUIRE_FALSE(result->HasError());
      REQUIRE(result->Collection().GetValue(0, 0).GetValue<bool>());
    };
    check();
    REQUIRE_FALSE(con.Query("SET " + std::string(name) + " = 1")->HasError());
    REQUIRE_FALSE(con.Query("RESET " + std::string(name))->HasError());
    check();
  }
  auto require_resident_budget = [&](uint64_t value) {
    auto result = con.Query("SELECT current_setting('max_build_probe_resident_bytes')::UBIGINT");
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->Collection().GetValue(0, 0).GetValue<uint64_t>() == value);
    REQUIRE(duckdb::session_operator_params(*con.context).max_build_probe_resident_bytes == value);
  };
  auto resident_set = con.Query("SET max_build_probe_resident_bytes = 99");
  REQUIRE(resident_set != nullptr);
  REQUIRE_FALSE(resident_set->HasError());
  require_resident_budget(99);
  auto resident_reset = con.Query("RESET max_build_probe_resident_bytes");
  REQUIRE(resident_reset != nullptr);
  REQUIRE_FALSE(resident_reset->HasError());
  require_resident_budget(9 * mib);
  REQUIRE(settings->Collection().GetValue(22, 0).GetValue<bool>());
  REQUIRE_FALSE(settings->Collection().GetValue(23, 0).GetValue<bool>());
  REQUIRE(settings->Collection().GetValue(24, 0).GetValue<uint64_t>() == 9 * mib);
  REQUIRE(settings->Collection().GetValue(25, 0).GetValue<bool>());

  for (auto const* invalid_budget : {"-1", "0", "18446744073709551616"}) {
    auto rejected =
      con.Query(std::string{"SET max_dynamic_filter_bloom_bytes_per_gpu = "} + invalid_budget);
    REQUIRE(rejected != nullptr);
    REQUIRE(rejected->HasError());
    REQUIRE(
      duckdb::session_operator_params(*con.context).max_dynamic_filter_bloom_bytes_per_gpu() ==
      4 * mib);
  }

  auto zero_partition = con.Query("SET hash_partition_bytes = 0");
  REQUIRE(zero_partition != nullptr);
  REQUIRE(zero_partition->HasError());
  REQUIRE(duckdb::session_operator_params(*con.context).hash_partition_bytes == 3 * mib);

  auto negative_mark_join_ratio = con.Query("SET mark_join_build_switch_ratio = -1.0");
  REQUIRE(negative_mark_join_ratio != nullptr);
  REQUIRE(negative_mark_join_ratio->HasError());
  REQUIRE_THAT(negative_mark_join_ratio->GetError(),
               Catch::Matchers::ContainsSubstring("mark_join_build_switch_ratio must be >= 0.0"));
  REQUIRE(duckdb::session_operator_params(*con.context).mark_join_build_switch_ratio ==
          Approx(3.0));

  auto invalid_domain_threshold = con.Query("SET dynamic_filter_domain_coverage_threshold = 'NaN'");
  REQUIRE(invalid_domain_threshold != nullptr);
  REQUIRE(invalid_domain_threshold->HasError());
  REQUIRE_THAT(invalid_domain_threshold->GetError(),
               Catch::Matchers::ContainsSubstring(
                 "dynamic_filter_domain_coverage_threshold must be finite and greater than 0.0"));
  REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_domain_coverage_threshold ==
          Approx(0.8));

  auto invalid_keep_threshold = con.Query("SET dynamic_filter_keep_threshold = 'NaN'");
  REQUIRE(invalid_keep_threshold != nullptr);
  REQUIRE(invalid_keep_threshold->HasError());
  REQUIRE_THAT(
    invalid_keep_threshold->GetError(),
    Catch::Matchers::ContainsSubstring("dynamic_filter_keep_threshold must be in [0.0, 1.0]"));
  REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_keep_threshold ==
          Approx(0.7));

  for (auto const* bad_fraction : {"SET dynamic_filter_inlist_max_l2_fraction = -0.5",
                                   "SET dynamic_filter_inlist_max_l2_fraction = 1.5",
                                   "SET dynamic_filter_inlist_max_l2_fraction = 'NaN'"}) {
    auto invalid_inlist_fraction = con.Query(bad_fraction);
    REQUIRE(invalid_inlist_fraction != nullptr);
    REQUIRE(invalid_inlist_fraction->HasError());
    REQUIRE_THAT(invalid_inlist_fraction->GetError(),
                 Catch::Matchers::ContainsSubstring(
                   "dynamic_filter_inlist_max_l2_fraction must be in [0.0, 1.0]"));
    REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_inlist_max_l2_fraction ==
            Approx(0.4));
  }

  auto nan_mark_join_ratio = con.Query("SET mark_join_build_switch_ratio = 'NaN'");
  REQUIRE(nan_mark_join_ratio != nullptr);
  REQUIRE(nan_mark_join_ratio->HasError());
  REQUIRE_THAT(nan_mark_join_ratio->GetError(),
               Catch::Matchers::ContainsSubstring("mark_join_build_switch_ratio must be >= 0.0"));
  REQUIRE(duckdb::session_operator_params(*con.context).mark_join_build_switch_ratio ==
          Approx(3.0));

  auto zero_mark_join_ratio = con.Query("SET mark_join_build_switch_ratio = 0.0");
  REQUIRE(zero_mark_join_ratio != nullptr);
  REQUIRE_FALSE(zero_mark_join_ratio->HasError());
  REQUIRE(duckdb::session_operator_params(*con.context).mark_join_build_switch_ratio ==
          Approx(0.0));

  auto reset_mark_join_ratio = con.Query("RESET mark_join_build_switch_ratio");
  REQUIRE(reset_mark_join_ratio != nullptr);
  REQUIRE_FALSE(reset_mark_join_ratio->HasError());
  REQUIRE(duckdb::session_operator_params(*con.context).mark_join_build_switch_ratio ==
          Approx(3.0));

  for (auto const* value : {"-0.1", "'NaN'", "'Infinity'"}) {
    INFO("value=" << value);
    auto invalid_fraction =
      con.Query("SET pin_table_compression_max_compressed_fraction = " + std::string(value));
    REQUIRE(invalid_fraction != nullptr);
    REQUIRE(invalid_fraction->HasError());
    REQUIRE_THAT(
      invalid_fraction->GetError(),
      Catch::Matchers::ContainsSubstring(
        "pin_table_compression_max_compressed_fraction must be finite and non-negative"));

    auto retained =
      con.Query("SELECT current_setting('pin_table_compression_max_compressed_fraction')::DOUBLE");
    REQUIRE(retained != nullptr);
    REQUIRE_FALSE(retained->HasError());
    REQUIRE(retained->Collection().GetValue(0, 0).GetValue<double>() == Approx(0.6));
    REQUIRE(duckdb::session_compression_config(*con.context).max_compressed_fraction ==
            Approx(0.6));
  }

  auto const require_ok = [&con](std::string const& sql) {
    auto result = con.Query(sql);
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
  };

  require_ok("SET scan_task_batch_size = 99");
  require_ok("RESET scan_task_batch_size");
  require_ok("SET max_sort_partition_memory_fraction = 0.9");
  require_ok("RESET max_sort_partition_memory_fraction");
  require_ok("SET enable_dynamic_filter = true");
  require_ok("RESET enable_dynamic_filter");
  require_ok("SET enable_dynamic_filter_multi_partition = false");
  REQUIRE_FALSE(
    duckdb::session_operator_params(*con.context).enable_dynamic_filter_multi_partition);
  // Session overrides must leave the shared YAML defaults unchanged.
  REQUIRE(sirius_ctx->get_config().get_operator_params().enable_dynamic_filter_multi_partition);
  require_ok("RESET enable_dynamic_filter_multi_partition");
  REQUIRE(duckdb::session_operator_params(*con.context).enable_dynamic_filter_multi_partition);
  REQUIRE(con.Query("SET max_dynamic_filter_bloom_bytes_per_gpu = 1024")->HasError());
  REQUIRE(duckdb::session_operator_params(*con.context).max_dynamic_filter_bloom_bytes_per_gpu() ==
          4 * mib);
  auto multi_reset =
    con.Query("SELECT current_setting('enable_dynamic_filter_multi_partition')::BOOLEAN");
  REQUIRE(multi_reset != nullptr);
  REQUIRE_FALSE(multi_reset->HasError());
  REQUIRE(multi_reset->Collection().GetValue(0, 0).GetValue<bool>());
  require_ok("SET dynamic_filter_domain_coverage_threshold = 1.5");
  require_ok("RESET dynamic_filter_domain_coverage_threshold");
  require_ok("SET dynamic_filter_keep_threshold = 0.0");
  require_ok("SET dynamic_filter_keep_threshold = 1.0");
  require_ok("RESET dynamic_filter_keep_threshold");
  require_ok("SET dynamic_filter_inlist_max_l2_fraction = 0.0");
  REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_inlist_max_l2_fraction ==
          Approx(0.0));
  require_ok("SET dynamic_filter_inlist_max_l2_fraction = 1.0");
  REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_inlist_max_l2_fraction ==
          Approx(1.0));
  require_ok("RESET dynamic_filter_inlist_max_l2_fraction");
  // RESET restores the registered default, which this context's YAML set to 0.4.
  REQUIRE(duckdb::session_operator_params(*con.context).dynamic_filter_inlist_max_l2_fraction ==
          Approx(0.4));
  require_ok("SET pin_table_compression = false");
  require_ok("RESET pin_table_compression");
  require_ok("SET pin_table_compression_max_compressed_fraction = 0.9");
  require_ok("RESET pin_table_compression_max_compressed_fraction");

  auto reset = con.Query(R"(
    SELECT
      current_setting('scan_task_batch_size')::UBIGINT,
      current_setting('max_sort_partition_memory_fraction')::DOUBLE,
      current_setting('enable_dynamic_filter')::BOOLEAN,
      current_setting('pin_table_compression')::BOOLEAN,
      current_setting('pin_table_compression_max_compressed_fraction')::DOUBLE
  )");
  REQUIRE(reset != nullptr);
  REQUIRE_FALSE(reset->HasError());
  REQUIRE(reset->Collection().GetValue(0, 0).GetValue<uint64_t>() == 1 * mib);
  REQUIRE(reset->Collection().GetValue(1, 0).GetValue<double>() == Approx(0.25));
  REQUIRE_FALSE(reset->Collection().GetValue(2, 0).GetValue<bool>());
  REQUIRE(reset->Collection().GetValue(3, 0).GetValue<bool>());
  REQUIRE(reset->Collection().GetValue(4, 0).GetValue<double>() == Approx(0.6));

  auto const& params = duckdb::session_operator_params(*con.context);
  REQUIRE(params.scan_task_batch_size == 1 * mib);
  REQUIRE(params.max_build_probe_resident_bytes == 9 * mib);
  REQUIRE(params.max_sort_partition_memory_fraction == Approx(0.25));
  REQUIRE_FALSE(params.enable_dynamic_filter);
  auto const& compression = duckdb::session_compression_config(*con.context);
  REQUIRE(compression.enable_pin_table_compression);
  REQUIRE(compression.max_compressed_fraction == Approx(0.6));
}

TEST_CASE("DuckDB setting preserves the Sirius log directory when sink construction fails",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_log_dir = duckdb::Config::LOG_DIR;
  auto const previous_sink    = sirius::log::get_sink();
  auto const test_root        = fs::temp_directory_path() / "sirius-log-dir-rollback-test";
  finally restore_logging{[&]() {
    duckdb::Config::LOG_BACKEND = previous_backend;
    duckdb::Config::LOG_DIR     = previous_log_dir;
    sirius::log::set_sink(previous_sink);
    std::error_code cleanup_error;
    fs::remove_all(test_root, cleanup_error);
  }};

  fs::remove_all(test_root);
  fs::create_directories(test_root);
  auto const valid_dir = test_root / "valid";
  auto const blocker   = test_root / "not-a-directory";
  std::ofstream(blocker) << "file";
  auto const invalid_dir = blocker / "child";

  duckdb::Config::LOG_BACKEND = "spdlog";
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto valid = con.Query("SET sirius_log_dir = '" + valid_dir.string() + "'");
  REQUIRE(valid != nullptr);
  REQUIRE_FALSE(valid->HasError());
  REQUIRE(duckdb::Config::LOG_DIR == valid_dir.string());
  auto const valid_sink = sirius::log::get_sink();

  auto invalid = con.Query("SET sirius_log_dir = '" + invalid_dir.string() + "'");
  REQUIRE(invalid != nullptr);
  REQUIRE(invalid->HasError());

  auto after_invalid = con.Query("SELECT current_setting('sirius_log_dir')::VARCHAR");
  REQUIRE(after_invalid != nullptr);
  REQUIRE_FALSE(after_invalid->HasError());
  REQUIRE(after_invalid->Collection().GetValue(0, 0).GetValue<std::string>() == valid_dir.string());
  REQUIRE(duckdb::Config::LOG_DIR == valid_dir.string());
  REQUIRE(sirius::log::get_sink() == valid_sink);
}

TEST_CASE("Sirius startup preserves logging settings when sink construction fails",
          "[sirius][context][config][isolated_context]")
{
  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_log_dir = duckdb::Config::LOG_DIR;
  auto const previous_level   = duckdb::Config::LOG_LEVEL;
  auto const previous_sink    = sirius::log::get_sink();
  std::optional<std::string> previous_env_backend;
  std::optional<std::string> previous_env_log_dir;
  std::optional<std::string> previous_env_level;
  std::optional<std::string> previous_env_disable;
  if (auto const* value = std::getenv("SIRIUS_LOG_BACKEND")) { previous_env_backend = value; }
  if (auto const* value = std::getenv("SIRIUS_LOG_DIR")) { previous_env_log_dir = value; }
  if (auto const* value = std::getenv("SIRIUS_LOG_LEVEL")) { previous_env_level = value; }
  if (auto const* value = std::getenv("SIRIUS_DISABLE")) { previous_env_disable = value; }

  auto const test_root = fs::temp_directory_path() / "sirius-startup-log-dir-rollback-test";
  finally restore_logging{[&]() {
    duckdb::Config::LOG_BACKEND = previous_backend;
    duckdb::Config::LOG_DIR     = previous_log_dir;
    duckdb::Config::LOG_LEVEL   = previous_level;
    sirius::log::set_sink(previous_sink);
    if (previous_env_backend) {
      setenv("SIRIUS_LOG_BACKEND", previous_env_backend->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_BACKEND");
    }
    if (previous_env_log_dir) {
      setenv("SIRIUS_LOG_DIR", previous_env_log_dir->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_DIR");
    }
    if (previous_env_level) {
      setenv("SIRIUS_LOG_LEVEL", previous_env_level->c_str(), 1);
    } else {
      unsetenv("SIRIUS_LOG_LEVEL");
    }
    if (previous_env_disable) {
      setenv("SIRIUS_DISABLE", previous_env_disable->c_str(), 1);
    } else {
      unsetenv("SIRIUS_DISABLE");
    }
    std::error_code cleanup_error;
    fs::remove_all(test_root, cleanup_error);
  }};

  fs::remove_all(test_root);
  fs::create_directories(test_root);
  auto const valid_dir = test_root / "valid";
  auto const blocker   = test_root / "not-a-directory";
  std::ofstream(blocker) << "file";
  auto const invalid_dir = blocker / "child";

  duckdb::Config::LOG_BACKEND = "noop";
  duckdb::Config::LOG_DIR     = valid_dir.string();
  duckdb::Config::LOG_LEVEL   = "warn";
  setenv("SIRIUS_LOG_BACKEND", "spdlog", 1);
  setenv("SIRIUS_LOG_DIR", invalid_dir.string().c_str(), 1);
  setenv("SIRIUS_LOG_LEVEL", "debug", 1);
  setenv("SIRIUS_DISABLE", "1", 1);

  REQUIRE_THROWS(duckdb::SiriusContextExtensionCallback{});
  REQUIRE(duckdb::Config::LOG_BACKEND == "noop");
  REQUIRE(duckdb::Config::LOG_DIR == valid_dir.string());
  REQUIRE(duckdb::Config::LOG_LEVEL == "warn");
  REQUIRE(sirius::log::get_sink() == previous_sink);

  setenv("SIRIUS_LOG_DIR", valid_dir.string().c_str(), 1);
  duckdb::SiriusContextExtensionCallback valid_callback;
  REQUIRE(duckdb::Config::LOG_BACKEND == "spdlog");
  REQUIRE(duckdb::Config::LOG_DIR == valid_dir.string());
  REQUIRE(duckdb::Config::LOG_LEVEL == "debug");
}

TEST_CASE("FFI startup serializes logging settings and restores them on sink failure",
          "[sirius][context][config][sirius_ffi][isolated_context]")
{
  auto const test_root = fs::temp_directory_path() / "sirius-ffi-log-rollback-test";
  std::unique_lock log_lock(duckdb::Config::logging_mutex);
  auto const previous_backend = duckdb::Config::LOG_BACKEND;
  auto const previous_log_dir = duckdb::Config::LOG_DIR;
  auto const previous_level   = duckdb::Config::LOG_LEVEL;
  auto const previous_sink    = sirius::log::get_sink();
  finally restore_logging{[&]() {
    std::lock_guard lock(duckdb::Config::logging_mutex);
    duckdb::Config::LOG_BACKEND = previous_backend;
    duckdb::Config::LOG_DIR     = previous_log_dir;
    duckdb::Config::LOG_LEVEL   = previous_level;
    sirius::log::set_sink(previous_sink);
    std::error_code ec;
    fs::remove_all(test_root, ec);
  }};

  fs::remove_all(test_root);
  fs::create_directories(test_root);
  auto const blocker = test_root / "not-a-directory";
  std::ofstream(blocker) << "file";
  // Fail sink creation before FFI startup reaches GPU initialization.
  sirius::util::env_guard backend_env{"SIRIUS_LOG_BACKEND", "spdlog"};
  sirius::util::env_guard dir_env{"SIRIUS_LOG_DIR", (blocker / "child").string()};
  sirius::util::env_guard level_env{"SIRIUS_LOG_LEVEL", "debug"};

  SECTION("failed initialization restores all settings and the sink")
  {
    REQUIRE_THROWS_WITH(sirius::ffi::Context{},
                        Catch::Matchers::ContainsSubstring(blocker.string()));
    REQUIRE(duckdb::Config::LOG_BACKEND == previous_backend);
    REQUIRE(duckdb::Config::LOG_DIR == previous_log_dir);
    REQUIRE(duckdb::Config::LOG_LEVEL == previous_level);
    REQUIRE(sirius::log::get_sink() == previous_sink);
  }

  SECTION("a waiting initialization cannot overwrite a serialized settings update")
  {
    std::promise<void> started;
    auto started_future = started.get_future();
    auto startup        = std::async(std::launch::async, [&]() {
      started.set_value();
      try {
        sirius::ffi::Context context;
      } catch (...) {
        return std::current_exception();
      }
      return std::exception_ptr{};
    });
    started_future.wait();
    // Give startup a chance to reach the logging lock while we hold it. Keep the
    // environment unchanged until the worker joins, and unlock before assertions.
    auto const status    = startup.wait_for(std::chrono::milliseconds(100));
    bool const unchanged = duckdb::Config::LOG_BACKEND == previous_backend &&
                           duckdb::Config::LOG_DIR == previous_log_dir &&
                           duckdb::Config::LOG_LEVEL == previous_level;
    auto const updated_dir      = (test_root / "updated").string();
    duckdb::Config::LOG_BACKEND = "noop";
    duckdb::Config::LOG_DIR     = updated_dir;
    duckdb::Config::LOG_LEVEL   = "warn";
    log_lock.unlock();
    auto error = startup.get();
    log_lock.lock();

    REQUIRE(status == std::future_status::timeout);
    REQUIRE(unchanged);
    REQUIRE(error != nullptr);
    REQUIRE_THROWS_WITH(std::rethrow_exception(error),
                        Catch::Matchers::ContainsSubstring(blocker.string()));
    REQUIRE(duckdb::Config::LOG_BACKEND == "noop");
    REQUIRE(duckdb::Config::LOG_DIR == updated_dir);
    REQUIRE(duckdb::Config::LOG_LEVEL == "warn");
    REQUIRE(sirius::log::get_sink() == previous_sink);
  }
}

TEST_CASE("DuckDB setting rejects negative Sirius log flush intervals without mutation",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  auto const previous_seconds = duckdb::Config::LOG_FLUSH_SECONDS;
  finally restore_seconds{[&]() {
    duckdb::Config::LOG_FLUSH_SECONDS = previous_seconds;
    duckdb::install_configured_log_sink(nullptr);
  }};

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto positive = con.Query("SET sirius_log_flush_seconds = 7");
  REQUIRE(positive != nullptr);
  REQUIRE_FALSE(positive->HasError());
  REQUIRE(duckdb::Config::LOG_FLUSH_SECONDS == 7);

  auto negative = con.Query("SET sirius_log_flush_seconds = -1");
  REQUIRE(negative != nullptr);
  REQUIRE(negative->HasError());
  REQUIRE_THAT(negative->GetError(),
               Catch::Matchers::ContainsSubstring(
                 "sirius_log_flush_seconds must be non-negative; zero disables"));

  auto after_negative = con.Query("SELECT current_setting('sirius_log_flush_seconds')::INTEGER");
  REQUIRE(after_negative != nullptr);
  REQUIRE_FALSE(after_negative->HasError());
  REQUIRE(after_negative->Collection().GetValue(0, 0).GetValue<int32_t>() == 7);
  REQUIRE(duckdb::Config::LOG_FLUSH_SECONDS == 7);

  auto disabled = con.Query("SET sirius_log_flush_seconds = 0");
  REQUIRE(disabled != nullptr);
  REQUIRE_FALSE(disabled->HasError());
  REQUIRE(duckdb::Config::LOG_FLUSH_SECONDS == 0);

  auto after_disabled = con.Query("SELECT current_setting('sirius_log_flush_seconds')::INTEGER");
  REQUIRE(after_disabled != nullptr);
  REQUIRE_FALSE(after_disabled->HasError());
  REQUIRE(after_disabled->Collection().GetValue(0, 0).GetValue<int32_t>() == 0);
}

TEST_CASE("DuckDB setting preserves the Sirius log flush interval when sink construction fails",
          "[sirius][context][config][isolated_context]")
{
  finally cleanup_env{[]() { setenv("SIRIUS_DISABLE", "1", 1); }};
  setenv("SIRIUS_DISABLE", "1", 1);

  auto const previous_backend       = duckdb::Config::LOG_BACKEND;
  auto const previous_log_dir       = duckdb::Config::LOG_DIR;
  auto const previous_flush_seconds = duckdb::Config::LOG_FLUSH_SECONDS;
  auto const previous_sink          = sirius::log::get_sink();
  auto const test_root              = fs::temp_directory_path() / "sirius-log-flush-rollback-test";
  finally restore_logging{[&]() {
    duckdb::Config::LOG_BACKEND       = previous_backend;
    duckdb::Config::LOG_DIR           = previous_log_dir;
    duckdb::Config::LOG_FLUSH_SECONDS = previous_flush_seconds;
    sirius::log::set_sink(previous_sink);
    std::error_code cleanup_error;
    fs::remove_all(test_root, cleanup_error);
  }};

  fs::remove_all(test_root);
  fs::create_directories(test_root);
  auto const valid_dir = test_root / "valid";
  auto const blocker   = test_root / "not-a-directory";
  std::ofstream(blocker) << "file";
  auto const invalid_dir = blocker / "child";

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto noop = con.Query("SET sirius_log_backend = 'noop'");
  REQUIRE(noop != nullptr);
  REQUIRE_FALSE(noop->HasError());
  auto set_valid_dir = con.Query("SET sirius_log_dir = '" + valid_dir.string() + "'");
  REQUIRE(set_valid_dir != nullptr);
  REQUIRE_FALSE(set_valid_dir->HasError());
  auto spdlog = con.Query("SET sirius_log_backend = 'spdlog'");
  REQUIRE(spdlog != nullptr);
  REQUIRE_FALSE(spdlog->HasError());
  auto positive = con.Query("SET sirius_log_flush_seconds = 7");
  REQUIRE(positive != nullptr);
  REQUIRE_FALSE(positive->HasError());
  REQUIRE(duckdb::Config::LOG_FLUSH_SECONDS == 7);
  auto const valid_sink = sirius::log::get_sink();

  duckdb::Config::LOG_DIR = invalid_dir.string();
  auto invalid            = con.Query("SET sirius_log_flush_seconds = 11");
  REQUIRE(invalid != nullptr);
  REQUIRE(invalid->HasError());

  auto after_invalid = con.Query("SELECT current_setting('sirius_log_flush_seconds')::INTEGER");
  REQUIRE(after_invalid != nullptr);
  REQUIRE_FALSE(after_invalid->HasError());
  REQUIRE(after_invalid->Collection().GetValue(0, 0).GetValue<int32_t>() == 7);
  REQUIRE(duckdb::Config::LOG_FLUSH_SECONDS == 7);
  REQUIRE(sirius::log::get_sink() == valid_sink);
}

TEST_CASE("Sirius configuration loading from file with spaces",
          "[sirius][context][isolated_context]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  std::source_location loc = std::source_location::current();
  fs::path cfg             = fs::path(loc.file_name()).parent_path() / "data" / "spaces.yaml";

  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto& client_ctx = *con.context;
  auto sirius_ctx  = client_ctx.registered_state->Get<duckdb::SiriusContext>("sirius_state");

  REQUIRE(sirius_ctx != nullptr);

  auto& manager = sirius_ctx->get_memory_manager();
  REQUIRE(manager.get_all_memory_spaces().size() == 4);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU).size() == 1);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).size() == 1);
  REQUIRE(manager.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).size() == 2);
  REQUIRE(manager.get_all_memory_spaces().size() == 4);

  auto const& spaces = sirius_ctx->get_config().get_memory_space_configs();
  auto const gpu     = std::ranges::find_if(spaces, [](auto const& space) {
    return std::holds_alternative<cucascade::memory::gpu_memory_space_config>(space);
  });
  REQUIRE(gpu != spaces.end());
  REQUIRE(std::get<cucascade::memory::gpu_memory_space_config>(*gpu).per_stream_reservation);
}

TEST_CASE("Sirius configuration rejects competing memory configuration paths", "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  const char* fixtures[] = {"invalid_memory_and_space.yaml",
                            "invalid_memory_cross_tier_and_space.yaml",
                            "invalid_memory_empty_subblock_and_space.yaml",
                            "invalid_memory_null_leaf_and_space.yaml"};

  for (auto const* fixture : fixtures) {
    INFO("fixture=" << fixture);
    sirius::sirius_config config;
    REQUIRE_THROWS_WITH(config.load_from_file(data_dir / fixture),
                        Catch::Matchers::ContainsSubstring("sirius.memory") &&
                          Catch::Matchers::ContainsSubstring("sirius.space") &&
                          Catch::Matchers::ContainsSubstring("mutually exclusive"));
  }
}

TEST_CASE("Sirius configuration keeps absent memory paths out of mutual-exclusion checks",
          "[sirius][config]")
{
  std::source_location loc  = std::source_location::current();
  auto const data_dir       = fs::path(loc.file_name()).parent_path() / "data";
  constexpr std::size_t mib = 1024ULL * 1024;

  for (auto const& [fixture, expected_capacity] : std::vector<std::pair<const char*, std::size_t>>{
         {"valid_space_with_null_memory_subblock.yaml", 128 * mib},
         {"valid_memory_with_empty_space.yaml", 256 * mib}}) {
    INFO("fixture=" << fixture);
    sirius::sirius_config config;
    REQUIRE_NOTHROW(config.load_from_file(data_dir / fixture));

    auto const& spaces = config.get_memory_space_configs();
    auto const gpu     = std::ranges::find_if(spaces, [](auto const& space) {
      return std::holds_alternative<cucascade::memory::gpu_memory_space_config>(space);
    });
    REQUIRE(gpu != spaces.end());
    REQUIRE(std::get<cucascade::memory::gpu_memory_space_config>(*gpu).memory_capacity ==
            expected_capacity);
  }
}

// ============================================================================
// Multi-GPU Foundation Validation Tests
// ============================================================================
//
// Device Guard Audit — GPU thread entry points and their cudaSetDevice usage:
//
// 1. gpu_pipeline_executor::get_per_thread_init()
//    File: src/pipeline/gpu_pipeline_executor.cpp
//    Guard: cudaSetDevice(device_id) — called per worker thread before any GPU work.
//    Also: manager_loop() uses rmm::cuda_set_device_raii for the manager thread.
//    Status: VERIFIED — device_id obtained from memory_space->get_device_id().
//
// 2. downgrade_executor::get_per_thread_init()
//    File: src/downgrade/downgrade_executor.cpp
//    Guard: cudaSetDevice(device_id) — called per worker thread.
//    Note: Returns nullptr if _memory_space is null (host-only downgrade).
//    Status: VERIFIED — device_id obtained from memory_space->get_device_id().
//
// 3. sirius_memory_reservation_manager constructor
//    File: src/memory/sirius_memory_reservation_manager.cpp (via parent class)
//    Guard: rmm::cuda_set_device_raii — used during GPU memory resource creation
//           inside cucascade::memory::memory_reservation_manager constructor.
//    Status: VERIFIED — each GPU space is created with the correct device context.
//
// 4. duckdb_scan_executor
//    File: src/op/scan/duckdb_scan_executor.cpp
//    Role: Host-side DuckDB scanning. GPU upload goes through converters which
//          are dispatched in the pipeline executor's GPU context.
//    Status: N/A — no direct GPU operations; data upload handled by converters.
//
// Summary: All GPU thread entry points in the Super Sirius (gpu_execution) path
// correctly set the CUDA device before performing GPU operations. The device_id
// is derived from the memory_space associated with each executor, ensuring
// multi-GPU correctness when multiple executors target different devices.
// ============================================================================

TEST_CASE("topology_discovery populates GPU info", "[multi_gpu_foundation][multi_gpu]")
{
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  REQUIRE(device_count >= 1);

  cucascade::memory::topology_discovery discovery;
  REQUIRE(discovery.discover());

  auto const& topology = discovery.get_topology();
  REQUIRE(topology.num_gpus >= 1);
  REQUIRE(topology.gpus.size() == topology.num_gpus);

  for (unsigned int i = 0; i < topology.num_gpus; ++i) {
    auto const& gpu = topology.gpus[i];
    REQUIRE(gpu.id == i);
    REQUIRE(gpu.numa_node >= -1);
    REQUIRE_FALSE(gpu.name.empty());
  }
}

TEST_CASE("reservation_manager_configurator builds N GPU spaces",
          "[multi_gpu_foundation][multi_gpu]")
{
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  REQUIRE(device_count >= 1);

  cucascade::memory::topology_discovery discovery;
  REQUIRE(discovery.discover());
  auto const& topology = discovery.get_topology();

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(topology.num_gpus).use_numa_id_as_host_id();
  auto configs = builder.build(topology);

  // Count GPU and HOST tier configs (memory_space_config is a variant post-bump f47de0b)
  size_t gpu_count  = 0;
  size_t host_count = 0;
  for (auto const& cfg : configs) {
    if (std::holds_alternative<cucascade::memory::gpu_memory_space_config>(cfg)) { ++gpu_count; }
    if (std::holds_alternative<cucascade::memory::host_memory_space_config>(cfg)) { ++host_count; }
  }

  REQUIRE(gpu_count == topology.num_gpus);
  REQUIRE(host_count >= 1);
}

TEST_CASE("memory_manager creates independent spaces per GPU", "[multi_gpu_foundation][multi_gpu]")
{
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  REQUIRE(device_count >= 1);

  sirius::converter_registry::reset_for_testing();

  cucascade::memory::reservation_manager_configurator builder;
  const size_t gpu_capacity  = 512ull << 20;  // 512 MB for test
  const double limit_ratio   = 0.75;
  const size_t host_capacity = 1ull << 30;  // 1 GB

  builder.set_number_of_gpus(static_cast<size_t>(device_count))
    .set_gpu_usage_limit(gpu_capacity)
    .set_reservation_fraction_per_gpu(limit_ratio)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(std::move(space_configs));

  sirius::converter_registry::initialize();

  auto gpu_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(gpu_spaces.size() == static_cast<size_t>(device_count));

  // Verify each GPU space has a unique device_id
  std::set<int> device_ids;
  for (auto const* space : gpu_spaces) {
    REQUIRE(space != nullptr);
    device_ids.insert(space->get_device_id());
  }
  REQUIRE(device_ids.size() == static_cast<size_t>(device_count));

  auto host_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE(host_spaces.size() >= 1);

  manager->shutdown();
  sirius::converter_registry::shutdown();
}

TEST_CASE("converter_registry has gpu_to_gpu converter (MEM-03)", "[multi_gpu_foundation]")
{
  sirius::converter_registry::reset_for_testing();
  sirius::converter_registry::initialize();

  auto& registry = sirius::converter_registry::get();

  // Validate that GPU-to-GPU converter is registered (prerequisite for MEM-03 cross-GPU transfer)
  bool has_gpu_to_gpu =
    registry
      .has_converter<cucascade::gpu_table_representation, cucascade::gpu_table_representation>();
  REQUIRE(has_gpu_to_gpu);

  sirius::converter_registry::shutdown();
}

// MGPU-04 registration gate: cucascade::register_builtin_converters (called
// by sirius::converter_registry::initialize()) registers a GPU->GPU
// peer-async converter at cucascade/src/data/representation_converter.cpp:1464.
// This test is the grep-verifiable gate that proves the registration
// survives SiriusContext init. See 06-RESEARCH.md Finding 2 for why we do
// not register a second converter here.
TEST_CASE("converter_registry exposes gpu_to_gpu converter after initialize() (MGPU-04)",
          "[multi_gpu_foundation][mgpu_04_registration]")
{
  sirius::converter_registry::reset_for_testing();
  sirius::converter_registry::initialize();

  auto& registry = sirius::converter_registry::get();

  bool has_gpu_to_gpu =
    registry
      .has_converter<cucascade::gpu_table_representation, cucascade::gpu_table_representation>();
  REQUIRE(has_gpu_to_gpu);

  sirius::converter_registry::shutdown();
}

TEST_CASE("multi_gpu_config_two_gpus", "[.][multi_gpu_foundation][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }

  sirius::converter_registry::reset_for_testing();

  cucascade::memory::reservation_manager_configurator builder;
  const size_t gpu_capacity  = 512ull << 20;
  const double limit_ratio   = 0.75;
  const size_t host_capacity = 1ull << 30;

  builder.set_number_of_gpus(2)
    .set_gpu_usage_limit(gpu_capacity)
    .set_reservation_fraction_per_gpu(limit_ratio)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(std::move(space_configs));

  sirius::converter_registry::initialize();

  auto gpu_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(gpu_spaces.size() == 2);

  REQUIRE(gpu_spaces[0]->get_device_id() == 0);
  REQUIRE(gpu_spaces[1]->get_device_id() == 1);
  REQUIRE(gpu_spaces[0]->get_device_id() != gpu_spaces[1]->get_device_id());

  manager->shutdown();
  sirius::converter_registry::shutdown();
}

// MGPU-04 + MGPU-06 full round-trip: GPU0 -> GPU1 -> GPU0 data conversion
// using the built-in cucascade peer-async converter. Phase 7 Plan 07-01's
// peer-access enable loop at SiriusContext::initialize() closes the
// Phase-4-deferred GPU1 -> GPU0 return-leg bug, so this test now exercises
// both legs and gates correctness with an FNV-1a checksum over the batch
// payload (silent-corruption guard per Pitfall 2 in
// .planning/phases/07-*/07-RESEARCH.md — Ada Lovelace + Sapphire Rapids).
// WARN+return on single-GPU hosts (Catch2 skip idiom).
TEST_CASE("gpu_to_gpu round-trip preserves bytes on N>=2 hosts (MGPU-04 + MGPU-06)",
          "[multi_gpu_foundation][mgpu_04_round_trip][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }

  sirius::converter_registry::reset_for_testing();

  cucascade::memory::reservation_manager_configurator builder;
  const size_t gpu_capacity  = 256ull << 20;
  const double limit_ratio   = 0.75;
  const size_t host_capacity = 1ull << 30;

  builder.set_number_of_gpus(2)
    .set_gpu_usage_limit(gpu_capacity)
    .set_reservation_fraction_per_gpu(limit_ratio)
    .set_per_numa_region_capacity(host_capacity)
    .use_numa_id_as_host_id()
    .set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(std::move(space_configs));

  sirius::converter_registry::initialize();
  auto& registry = sirius::converter_registry::get();

  auto gpu_spaces = manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(gpu_spaces.size() == 2);
  auto* gpu0 = const_cast<cucascade::memory::memory_space*>(gpu_spaces[0]);
  auto* gpu1 = const_cast<cucascade::memory::memory_space*>(gpu_spaces[1]);
  REQUIRE(gpu0->get_device_id() == 0);
  REQUIRE(gpu1->get_device_id() == 1);

  // Build a minimal GPU-resident batch on gpu0. The make_gpu_batch helper in
  // test_downgrade_executor.cpp lives in an anonymous namespace and is not
  // reachable from this TU; replicate its body inline using the
  // sirius::create_cudf_table_with_random_data + sirius::make_data_batch
  // primitives (same helpers the downgrade test uses).
  auto build_stream                                      = cudf::get_default_stream();
  auto mr                                                = gpu0->get_default_allocator();
  std::vector<cudf::data_type> col_types                 = {cudf::data_type{cudf::type_id::INT32}};
  std::vector<std::optional<std::pair<int, int>>> ranges = {std::make_pair(0, 100000)};
  auto table = sirius::create_cudf_table_with_random_data(
    /*num_rows=*/1024, col_types, ranges, build_stream, mr);
  auto batch = sirius::make_data_batch(
    std::move(table), *gpu0, build_stream, sirius::telemetry::batch_telemetry_info{});
  REQUIRE(batch != nullptr);
  size_t original_bytes = 0;
  {
    auto __ro_1    = batch->to_read_only();
    original_bytes = __ro_1.get_data()->get_size_in_bytes();
  }
  REQUIRE(original_bytes > 0);
  {
    auto __ro_2 = batch->to_read_only();
    REQUIRE(__ro_2.get_memory_space()->get_device_id() == 0);
  }

  rmm::cuda_stream stream;

  // MGPU-06 Pitfall 2 data integrity guard — Ada Lovelace + Sapphire Rapids
  // silent PCIe P2P write-ordering corruption. Capture the FNV-1a checksum
  // over the batch payload BEFORE any cross-GPU transfer.
  auto checksum_pre = compute_batch_checksum_fnv1a64(*batch, stream);

  // GPU0 -> GPU1 forward leg.
  // Scoped mutable accessor.
  {
    auto mut = batch->to_mutable();
    mut.convert_to<cucascade::gpu_table_representation>(registry, gpu1, stream);
  }

  {
    auto __ro_3 = batch->to_read_only();
    REQUIRE(__ro_3.get_memory_space()->get_device_id() == 1);
    REQUIRE(__ro_3.get_data()->get_size_in_bytes() == original_bytes);
  }

  // MGPU-06 return leg: Phase 7 Plan 07-01's peer-access enable loop at
  // SiriusContext::initialize() closes the Phase-4-deferred GPU1 -> GPU0
  // bug. Checksum integrity guard per RESEARCH.md Pitfall 2 (silent data
  // corruption on Ada Lovelace + Sapphire Rapids).
  // Scoped mutable accessor.
  {
    auto mut = batch->to_mutable();
    mut.convert_to<cucascade::gpu_table_representation>(registry, gpu0, stream);
  }

  {
    auto __ro_4 = batch->to_read_only();
    REQUIRE(__ro_4.get_memory_space()->get_tier() == cucascade::memory::Tier::GPU);
    REQUIRE(__ro_4.get_memory_space()->get_device_id() == gpu0->get_device_id());
    REQUIRE(__ro_4.get_data()->get_size_in_bytes() == original_bytes);
  }

  // Final data-integrity gate: post-round-trip checksum must equal
  // pre-round-trip checksum. Failure here on an Ada Lovelace + Intel Xeon
  // Sapphire Rapids (or later) host = silent data corruption; see Pitfall 2
  // in .planning/phases/07-*/07-RESEARCH.md for the NVIDIA-documented
  // mitigation (disable P2P on affected platforms, or use Hopper/Blackwell).
  auto checksum_post = compute_batch_checksum_fnv1a64(*batch, stream);
  INFO("MGPU-04 + MGPU-06 round-trip checksum: pre=" << checksum_pre << " post=" << checksum_post);
  REQUIRE(checksum_post == checksum_pre);

  manager->shutdown();
  sirius::converter_registry::shutdown();
}

namespace {
// Execute one statement and report success (used by the guard-isolation test).
bool run_ok(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  return result != nullptr && !result->HasError();
}
}  // namespace

// Successor of "Internal query guard preserves transparent execution state":
// the capture lives on per-connection state with a planning generation, so
// the properties to pin are (a) an internal query's lifecycle on ANOTHER
// connection cannot disturb this connection's capture, and (b) a new planning
// attempt on THIS connection structurally invalidates a leftover capture.
// (The old per-query disabled_optimizers save/restore machinery is gone — the
// mask is published once at extension load — so its assertions are retired.)
TEST_CASE("Per-connection state isolates and expires the transparent capture",
          "[sirius][context][isolated_context]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};

  std::source_location loc = std::source_location::current();
  fs::path cfg             = fs::path(loc.file_name()).parent_path() / "data" / "configurator.yaml";

  unsetenv("SIRIUS_DISABLE");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);

  auto& client_ctx = *con.context;
  auto sirius_ctx  = client_ctx.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  auto conn_state = duckdb::get_sirius_connection_state(client_ctx);
  REQUIRE(conn_state != nullptr);

  // (a) InternalQueryGuard isolation, verified through the REAL entry points
  // and in BOTH directions: while guard(B) is alive, B's queries must not be
  // taken over by transparent execution — but an UNRELATED connection A must
  // proceed completely unaffected (the old SiriusContext-wide depth would
  // suppress A too, so an instance-global regression fails this test). After
  // the guard is gone, B's identical query IS taken over — proving the guard
  // (and not some other condition) caused the suppression.
  {
    duckdb::Connection internal_con(db);  // "B", the guarded connection
    REQUIRE(run_ok(internal_con, "SET gpu_execution=true;"));
    REQUIRE(run_ok(con, "SET gpu_execution=true;"));  // "A", unrelated
    auto const before = sirius_ctx->get_transparent_execution_stats();
    {
      duckdb::SiriusContext::InternalQueryGuard guard(*internal_con.context);
      // B guarded: suppressed.
      REQUIRE(run_ok(internal_con, "SELECT 42;"));
      auto const guarded = sirius_ctx->get_transparent_execution_stats();
      REQUIRE(guarded.successful_rebinds == before.successful_rebinds);
      REQUIRE(guarded.executions == before.executions);

      // A while guard(B) is alive: exactly +1 — the guard does NOT leak to
      // other connections.
      REQUIRE(run_ok(con, "SELECT 42;"));
      auto const cross = sirius_ctx->get_transparent_execution_stats();
      REQUIRE(cross.successful_rebinds == before.successful_rebinds + 1);
      REQUIRE(cross.executions == before.executions + 1);

      // B again, still guarded: still suppressed.
      REQUIRE(run_ok(internal_con, "SELECT 42;"));
      auto const still_guarded = sirius_ctx->get_transparent_execution_stats();
      REQUIRE(still_guarded.successful_rebinds == before.successful_rebinds + 1);
      REQUIRE(still_guarded.executions == before.executions + 1);
    }
    // Guard released: B proceeds normally (+1 control).
    REQUIRE(run_ok(internal_con, "SELECT 42;"));
    auto const unguarded = sirius_ctx->get_transparent_execution_stats();
    REQUIRE(unguarded.successful_rebinds == before.successful_rebinds + 2);
  }

  // (b) Planning-generation expiry, driven by the REAL Prepare path (not by
  // calling the generation helper directly): ExtractPlan leaves a capture; a
  // plain Prepare of the SAME SQL with the optimizer disabled bumps the
  // generation via DuckDB's CanRequestRebind loop WITHOUT producing a new
  // capture (the optimizer hooks never run). Oracle: an implementation that
  // WRONGLY consumes the stale capture records a successful rebind (+1) and
  // also nulls the slot, so "capture is null" alone is ambiguous — the
  // zero-rebind delta across the Prepare is the discriminating assertion.
  REQUIRE(run_ok(con, "CREATE TABLE hook_original(original_name INTEGER);"));
  auto const capture_sql =
    "SELECT * FROM hook_original left_side JOIN hook_original right_side USING (original_name);";
  auto plan = con.ExtractPlan(capture_sql);
  REQUIRE(plan != nullptr);

  // The optimizer hook itself (rather than Sirius candidate lowering) captured
  // the registered LogicalGet and read its bound schema from bind data.
  auto original_views = conn_state->take_captured_original_views_if_current();
  REQUIRE(original_views.has_value());
  REQUIRE(original_views->views.size() == 2);
  CHECK(original_views->views[0].table_index != original_views->views[1].table_index);
  for (auto const& original : original_views->views) {
    REQUIRE(original.view.identity != nullptr);
    CHECK(original.view.identity->bound_names == duckdb::vector<std::string>{"original_name"});
  }

  // Taking is consumption, not merely moving from the stored optional. A second
  // take in the same planning generation must not expose an engaged, moved-from
  // capture.
  REQUIRE_FALSE(conn_state->take_captured_original_views_if_current().has_value());

  conn_state->set_captured_plan(std::move(plan));
  conn_state->set_captured_original_views(original_views->views);

  auto const before_prepare = sirius_ctx->get_transparent_execution_stats();
  duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
    client_ctx, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(false));
  auto prepared = con.Prepare(capture_sql);  // SAME SQL as the capture
  duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
    client_ctx, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(true));
  REQUIRE_FALSE(prepared->HasError());
  auto const after_prepare = sirius_ctx->get_transparent_execution_stats();

  REQUIRE(after_prepare.successful_rebinds == before_prepare.successful_rebinds);
  REQUIRE(conn_state->take_captured_plan_if_current() == nullptr);
  REQUIRE_FALSE(conn_state->take_captured_original_views_if_current().has_value());
}

TEST_CASE("Sirius configuration enables dense count join by default and accepts a YAML override",
          "[sirius][config]")
{
  std::source_location loc = std::source_location::current();
  auto const data_dir      = fs::path(loc.file_name()).parent_path() / "data";

  sirius::sirius_config defaults;
  REQUIRE(defaults.get_operator_params().enable_dense_count_join);
  REQUIRE(sirius::config::DEFAULT_ENABLE_DENSE_COUNT_JOIN);

  sirius::sirius_config disabled;
  REQUIRE_NOTHROW(disabled.load_from_file(data_dir / "valid_dense_count_join_disable.yaml"));
  REQUIRE_FALSE(disabled.get_operator_params().enable_dense_count_join);
  REQUIRE(disabled.get_operator_params().dense_count_join_max_bytes ==
          sirius::config::DEFAULT_DENSE_COUNT_JOIN_MAX_BYTES);

  sirius::sirius_config invalid_type;
  REQUIRE_THROWS_WITH(
    invalid_type.load_from_file(data_dir / "invalid_dense_count_join_enable_type.yaml"),
    Catch::Matchers::ContainsSubstring("operator_params.enable_dense_count_join") &&
      Catch::Matchers::ContainsSubstring("expected a scalar, got a sequence"));

  sirius::sirius_config invalid_budget;
  REQUIRE_THROWS_WITH(
    invalid_budget.load_from_file(data_dir / "invalid_dense_count_join_engine_policy.yaml"),
    Catch::Matchers::ContainsSubstring("sirius.operator_params.dense_count_join_max_bytes") &&
      Catch::Matchers::ContainsSubstring("internal engine policy") &&
      Catch::Matchers::ContainsSubstring("remove this key"));
}

TEST_CASE("failed initialization releases a newly installed converter registry",
          "[sirius][context][public_context][isolated_context]")
{
  sirius::converter_registry::reset_for_testing();
  finally restore_registry{[] { sirius::converter_registry::initialize(); }};
  auto root = YAML::LoadFile(
    (fs::path(__FILE__).parent_path() / "data" / "init_failure_pinned_rollback.yaml").string());
  root["sirius"]["executor"]["downgrade"]["copy_chunk_bytes"] = "2Mi";
  auto config = sirius::parsed_sirius_config::from_node(root);
  duckdb::SiriusContext engine;
  REQUIRE_THROWS(engine.initialize(config));
  CHECK_FALSE(sirius::converter_registry::is_initialized());

  // Reuse the same engine object with a different converter configuration.
  root["sirius"]["executor"]["scan_manager"]["uring_n_reactors"] = 1;
  root["sirius"]["executor"]["downgrade"]["copy_chunk_bytes"]    = "1Gi";
  REQUIRE_NOTHROW(engine.initialize(sirius::parsed_sirius_config::from_node(root)));
}

namespace {
template <typename T>
concept HasQueryId = requires(T& value) { value.query_id(); };
template <typename T>
concept HasReleaseOutcome = requires(T& value) { value.lease_release(); };
template <typename T>
concept CanReportFailure =
  requires(T& value, std::exception_ptr error) { value.report_failure(error); };
template <typename T>
concept CanFinish = requires(T&& value) { std::forward<T>(value).finish(); };
template <typename T>
concept CanOpen = requires(T&& value) { std::forward<T>(value).open("fragment"); };

// A closed source runs through the scheduler to EOS without borrowing a host connection.
auto closed_stream_plan()
{
  duckdb::vector<sirius::logical_type> schema{sirius::logical_type::make(sirius::type_id::INTEGER)};
  auto source = duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(
    schema,
    0,
    std::make_shared<cucascade::shared_data_repository>(),
    std::set<sirius::exec::sender_id_t>{0});
  source->close_input(0);
  auto sink = duckdb::make_uniq<sirius::op::sirius_physical_streaming_sink>(
    schema, 0, std::make_shared<cucascade::shared_data_repository>());
  sink->children.push_back(std::move(source));
  return sink;
}

using runtime_type = duckdb::SiriusContext;
static_assert(!std::is_constructible_v<sirius::sirius_engine,
                                       sirius::query_id_t,
                                       sirius::sirius_engine::execution_inputs>);
static_assert(CanOpen<runtime_type::AdmittedQuery> && !CanOpen<runtime_type::AdmittedQuery&>);
static_assert(!HasQueryId<runtime_type::AdmittedQuery>);
static_assert(CanFinish<runtime_type::ActiveQuery> && !CanFinish<runtime_type::ActiveQuery&>);
static_assert(HasQueryId<runtime_type::ActiveQuery> && CanReportFailure<runtime_type::ActiveQuery>);
static_assert(!HasReleaseOutcome<runtime_type::ActiveQuery>);
static_assert(HasReleaseOutcome<runtime_type::RetiredQuery> &&
              !HasQueryId<runtime_type::RetiredQuery>);
static_assert(!CanReportFailure<runtime_type::RetiredQuery> &&
              !CanFinish<runtime_type::RetiredQuery>);
}  // namespace

TEST_CASE("Admission can be abandoned or handed to another execution owner",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  using admission = duckdb::SiriusContext::AdmittedQuery;
  std::optional<duckdb::SiriusContext::RetiredQuery> retired;
  {
    duckdb::SiriusContext runtime;
    runtime.initialize(sirius::parsed_sirius_config::from_file(config_fixture("minimal.yaml")));
    {
      auto unused = admission::acquire(runtime);
      CHECK(runtime.admission_counts().active_queries == 1);
      CHECK(runtime.get_query_lifecycle_registry().size() == 0);
    }
    CHECK(runtime.admission_counts().active_queries == 0);
    std::atomic<bool> cancelled{false};
    auto pending = admission::acquire(runtime, [&] { return cancelled.load(); });
    cancelled    = true;
    REQUIRE_THROWS_AS(std::move(pending).open("cancelled before open"), duckdb::InterruptException);
    CHECK(runtime.admission_counts().active_queries == 0);
    CHECK(runtime.get_query_lifecycle_registry().size() == 0);

    auto active = std::async(std::launch::async, [permit = admission::acquire(runtime)]() mutable {
                    return std::move(permit).open("transferred");
                  }).get();
    active.report_failure(std::make_exception_ptr(std::runtime_error("query failure")));
    retired.emplace(std::move(active).finish());
    CHECK(runtime.admission_counts().active_queries == 0);
  }
  CHECK(retired->lease_release().keys_released == 0);
  REQUIRE(retired->failure());
  CHECK(retired->failure()->detail == "query failure");
}

TEST_CASE("Native execution windows retire and recover on one runtime without a connection",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  using admission = duckdb::SiriusContext::AdmittedQuery;
  duckdb::SiriusContext runtime;
  bool polled = false;
  REQUIRE_THROWS_WITH(admission::acquire(runtime,
                                         [&] {
                                           polled = true;
                                           return true;
                                         }),
                      Catch::Matchers::ContainsSubstring("not initialized"));
  CHECK_FALSE(polled);
  CHECK(runtime.admission_counts().queued_queries == 0);
  CHECK(runtime.admission_counts().active_queries == 0);
  runtime.initialize(sirius::parsed_sirius_config::from_file(config_fixture("minimal.yaml")));
  auto& registry = runtime.get_query_lifecycle_registry();

  // Fail after the gate and repository exist, before task-creator registration.
  std::optional<sirius::query_id_t> failed_id;
  runtime.window_repository_hook_for_testing = [&](sirius::query_id_t id) {
    failed_id = id;
    throw std::runtime_error("partial native begin");
  };
  {
    sirius::test::scoped_recording_log_sink logs;
    REQUIRE_THROWS_WITH(admission::acquire(runtime).open("partial"),
                        Catch::Matchers::ContainsSubstring("partial native begin"));
    auto records = logs.records();
    auto cleanup =
      std::ranges::find(records, "QueryEnd", &sirius::test::recording_log_sink::record::message);
    auto end = std::ranges::find_if(records, [](auto const& record) {
      return record.message.starts_with("[window] end ") &&
             record.message.ends_with("outcome=begin_failed");
    });
    REQUIRE(cleanup != records.end());
    REQUIRE(end != records.end());
    CHECK(cleanup < end);
  }
  REQUIRE(failed_id.has_value());
  CHECK_FALSE(registry.accepts_work(*failed_id));
  CHECK_FALSE(runtime.get_data_repository_manager(*failed_id));
  CHECK_FALSE(runtime.window_completion(*failed_id));
  CHECK(runtime.admission_counts().active_queries == 0);
  runtime.window_repository_hook_for_testing = {};

  REQUIRE_THROWS_AS(admission::acquire(runtime, [] { return true; }), duckdb::InterruptException);
  std::optional<sirius::query_id_t> first_id;
  {
    auto permit = admission::acquire(runtime);
    CHECK(registry.size() == 0);
    auto first = std::move(permit).open("first");
    first_id   = first.query_id();
    CHECK(registry.accepts_work(*first_id));
    REQUIRE(runtime.get_data_repository_manager(*first_id));
    auto completion = runtime.window_completion(*first_id);
    REQUIRE(completion);
    auto retired = std::move(first).finish();
    CHECK(retired.lease_release().keys_released == 0);
    CHECK_FALSE(retired.failure());
    CHECK_FALSE(runtime.get_data_repository_manager(*first_id));
    CHECK_FALSE(registry.accepts_work(*first_id));
    CHECK_FALSE(runtime.window_completion(*first_id));
    REQUIRE(runtime.admission_counts().active_queries == 0);
    std::optional<sirius::query_id_t> second_id;
    std::weak_ptr<std::atomic<unsigned>> observer;
    {
      auto polls  = std::make_shared<std::atomic<unsigned>>(0);
      observer    = polls;
      auto second = admission::acquire(runtime, [counter = std::move(polls)] {
                      ++*counter;
                      return false;
                    }).open("second");
      second_id   = second.query_id();
      REQUIRE(second.query_id() != *first_id);
      auto second_completion = runtime.window_completion(second.query_id());
      REQUIRE(second_completion);
      CHECK(second_completion != completion);
      // Drive an already-closed input to EOS with no connection or DuckDB result collector.
      auto sink = closed_stream_plan();
      auto options =
        std::make_shared<const sirius::operator_params>(runtime.get_config().get_operator_params());
      REQUIRE_THROWS_AS(sirius::sirius_engine(first, {options}), std::logic_error);
      REQUIRE_THROWS_WITH(sirius::sirius_engine(second, {nullptr}),
                          Catch::Matchers::ContainsSubstring("requires operator options"));
      sirius::sirius_engine engine(second, {options});
      auto* observed_sink = sink.get();
      engine.initialize(std::move(sink));
      auto const polls_before_execute = observer.lock()->load();
      engine.execute();
      CHECK(observer.lock()->load() > polls_before_execute);
      CHECK(observed_sink->drained());
      // Destructor-only retirement must also release the sole slot.
    }
    CHECK(observer.expired());
    CHECK_FALSE(runtime.get_data_repository_manager(*second_id));
    CHECK_FALSE(runtime.window_completion(*second_id));
    CHECK_FALSE(registry.state(*second_id).has_value());
    CHECK(runtime.admission_counts().active_queries == 0);
    CHECK_THROWS_AS(std::move(first).finish(), std::logic_error);
  }
  CHECK_FALSE(runtime.window_completion(*first_id));

  // Fail after admission so it is open() that must reject and release the permit.
  auto permit = admission::acquire(runtime);
  REQUIRE(runtime.admission_counts().active_queries == 1);
  runtime.mark_runtime_unavailable();
  REQUIRE_THROWS_AS(std::move(permit).open("unavailable"),
                    duckdb::SiriusRuntimeUnavailableException);
  CHECK(runtime.admission_counts().active_queries == 0);
  CHECK(registry.size() == 0);
}

TEST_CASE("Native execution observes cancellation after open and supports an empty predicate",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  using admission = runtime_type::AdmittedQuery;
  runtime_type runtime;
  runtime.initialize(sirius::parsed_sirius_config::from_file(config_fixture("minimal.yaml")));
  auto options =
    std::make_shared<const sirius::operator_params>(runtime.get_config().get_operator_params());
  std::atomic<bool> interrupted{false};
  {
    auto active = admission::acquire(runtime, [&] { return interrupted.load(); }).open("cancel");
    {
      sirius::sirius_engine engine(active, {options});
      engine.initialize(closed_stream_plan());
      interrupted = true;
      REQUIRE_THROWS_AS(engine.execute(), duckdb::InterruptException);
    }
    CHECK(std::move(active).finish().failure().has_value());
  }
  auto active = admission::acquire(runtime).open("no predicate");
  {
    sirius::sirius_engine engine(active, {options});
    auto plan  = closed_stream_plan();
    auto* sink = plan.get();
    engine.initialize(std::move(plan));
    engine.execute();
    CHECK(sink->drained());
  }
  CHECK_FALSE(std::move(active).finish().failure());
}

TEST_CASE("A late fatal device report closes admission and preserves the terminal outcome",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  bool first_failed = GENERATE(false, true);
  runtime_type runtime;
  runtime.initialize(sirius::parsed_sirius_config::from_file(config_fixture("minimal.yaml")));
  using admission = runtime_type::AdmittedQuery;
  auto active     = admission::acquire(runtime).open("late fatal");
  if (first_failed) {
    active.report_failure(std::make_exception_ptr(std::runtime_error("first failure")));
  } else {
    runtime.window_completion(active.query_id())->mark_completed();
  }
  active.report_failure(
    std::make_exception_ptr(sirius::fatal_device_error(cudaErrorIllegalAddress)));
  auto outcome = std::move(active).finish();
  REQUIRE(outcome.failure().has_value() == first_failed);
  if (first_failed) CHECK(outcome.failure()->detail == "first failure");
  CHECK_THAT(runtime.get_query_lifecycle_registry().runtime_failure_message(),
             Catch::Matchers::ContainsSubstring(cudaGetErrorName(cudaErrorIllegalAddress)));
  REQUIRE_THROWS_AS(admission::acquire(runtime), duckdb::SiriusRuntimeUnavailableException);
}

TEST_CASE("Interrupt a queued native window while its predecessor still holds admission",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  using admission = duckdb::SiriusContext::AdmittedQuery;
  duckdb::SiriusContext runtime;
  runtime.initialize(sirius::parsed_sirius_config::from_file(config_fixture("minimal.yaml")));
  auto holder = admission::acquire(runtime).open("holder");
  // Hold the only permit until the waiter observes cancellation. Release it even on timeout.
  using namespace std::chrono_literals;
  std::atomic<bool> stop{false};
  auto waiter   = std::async(std::launch::async, [&] {
    auto queued = admission::acquire(runtime, [&] { return stop.load(); });
  });
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (runtime.admission_counts().queued_queries == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  CHECK(runtime.admission_counts().queued_queries == 1);
  stop.store(true);
  CHECK(waiter.wait_for(5s) == std::future_status::ready);
  CHECK(runtime.admission_counts().active_queries == 1);
  std::move(holder).finish();
  CHECK_THROWS_AS(waiter.get(), duckdb::InterruptException);
  CHECK(runtime.admission_counts().queued_queries == 0);
  auto next = admission::acquire(runtime).open("next");
  std::move(next).finish();
  CHECK(runtime.admission_counts().active_queries == 0);
}

TEST_CASE("DuckDB connection can execute on the GPU after window setup fails",
          "[sirius][query_lifecycle][native_window][isolated_context]")
{
  sirius::util::env_guard enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::util::env_guard config("SIRIUS_CONFIG_FILE", config_fixture("minimal.yaml").string());
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto runtime = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime);
  REQUIRE_FALSE(con.Query("SET enable_duckdb_fallback = false")->HasError());

  std::optional<sirius::query_id_t> failed_id;
  finally clear_hook{[&] { runtime->window_repository_hook_for_testing = {}; }};
  runtime->window_repository_hook_for_testing = [&](sirius::query_id_t id) {
    failed_id = id;
    throw std::runtime_error("partial DuckDB window begin");
  };
  auto failure = con.Query("SELECT 42");
  REQUIRE(failure->HasError());
  REQUIRE_THAT(failure->GetError(),
               Catch::Matchers::ContainsSubstring("partial DuckDB window begin"));
  REQUIRE(failed_id);
  auto connection = duckdb::get_sirius_connection_state(*con.context);
  REQUIRE(connection);
  CHECK_FALSE(connection->execution_window_active);
  CHECK(connection->active_window == 0);
  CHECK_FALSE(connection->execution_options);
  CHECK_FALSE(runtime->get_query_lifecycle_registry().state(*failed_id));
  CHECK_FALSE(runtime->get_data_repository_manager(*failed_id));
  CHECK_FALSE(runtime->window_completion(*failed_id));
  CHECK(runtime->admission_counts().active_queries == 0);

  std::optional<sirius::query_id_t> next_id;
  runtime->window_repository_hook_for_testing = [&](sirius::query_id_t id) { next_id = id; };
  auto before                                 = runtime->get_transparent_execution_stats();
  auto result                                 = con.Query("SELECT 42");
  REQUIRE_FALSE(result->HasError());
  CHECK(result->Collection().GetValue(0, 0).GetValue<int32_t>() == 42);
  REQUIRE(next_id);
  CHECK(*next_id != *failed_id);
  CHECK(runtime->get_transparent_execution_stats().executions == before.executions + 1);
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE("Sirius query options stay local and snapshots remain immutable",
          "[sirius][config][isolated_context][query_options]")
{
  finally cleanup_env{[]() {
    unsetenv("SIRIUS_CONFIG_FILE");
    setenv("SIRIUS_DISABLE", "1", 1);
  }};
  unsetenv("SIRIUS_DISABLE");
  auto cfg = config_fixture("effective_operator_defaults_high_level.yaml");
  setenv("SIRIUS_CONFIG_FILE", cfg.string().c_str(), 1);
  duckdb::DuckDB db(nullptr);
  duckdb::Connection a(db), b(db);
  auto runtime  = a.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto defaults = runtime->get_config().get_operator_params();
  auto execute  = [](duckdb::Connection& con, const char* sql) {
    auto result = con.Query(sql);
    REQUIRE(result);
    if (result->HasError()) INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
  };
  execute(a, "SET scan_task_batch_size=12345");
  execute(a, "SET expression_evaluator_strategy='materialize'");
  execute(a, "SET enable_regex_jit_impl=false");
  CHECK_FALSE(defaults.nvrtc_jit_fuse_multiply_add);
  execute(a, "SET nvrtc_jit_fuse_multiply_add=true");
  execute(a, "SET pin_table_input_compression_plan_dir='/tmp/a-plans'");
  auto first = duckdb::query_operator_options(*a.context);
  CHECK(first->scan_task_batch_size == 12345);
  CHECK(first->expression_strategy == sirius::expression_evaluator_strategy::MATERIALIZE);
  CHECK_FALSE(first->enable_regex_jit);
  CHECK(first->nvrtc_jit_fuse_multiply_add);
  CHECK(first->expression_policy().nvrtc_jit_fuse_multiply_add);
  auto other = duckdb::query_operator_options(*b.context);
  CHECK(other->scan_task_batch_size == defaults.scan_task_batch_size);
  CHECK(other->expression_strategy == defaults.expression_strategy);
  CHECK(other->enable_regex_jit);
  CHECK_FALSE(other->nvrtc_jit_fuse_multiply_add);
  CHECK(duckdb::session_compression_config(*b.context).input_plan_dir != "/tmp/a-plans");
  execute(a, "SET scan_task_batch_size=67890");
  CHECK(first->scan_task_batch_size == 12345);
  CHECK(duckdb::query_operator_options(*a.context)->scan_task_batch_size == 67890);
  CHECK(runtime->get_config().get_operator_params().scan_task_batch_size ==
        defaults.scan_task_batch_size);
  for (auto sql : {"SET GLOBAL expression_evaluator_strategy='ast_jit'",
                   "SET GLOBAL enable_regex_jit_impl=true",
                   "SET GLOBAL nvrtc_jit_fuse_multiply_add=true"}) {
    auto rejected = a.Query(sql);
    REQUIRE(rejected->HasError());
  }
  execute(a, "RESET expression_evaluator_strategy");
  execute(a, "RESET enable_regex_jit_impl");
  execute(a, "RESET nvrtc_jit_fuse_multiply_add");
  auto reset_policy = duckdb::query_operator_options(*a.context)->expression_policy();
  CHECK(reset_policy.strategy == defaults.expression_strategy);
  CHECK(reset_policy.regex_jit == defaults.enable_regex_jit);
  CHECK(reset_policy.nvrtc_jit_fuse_multiply_add == defaults.nvrtc_jit_fuse_multiply_add);
  // RESET affects future queries, not the snapshot already handed to an evaluator.
  CHECK(first->expression_strategy == sirius::expression_evaluator_strategy::MATERIALIZE);
  CHECK_FALSE(first->enable_regex_jit);
  CHECK(first->nvrtc_jit_fuse_multiply_add);
  auto global = a.Query("SET GLOBAL scan_task_batch_size=1");
  REQUIRE(global->HasError());
  CHECK(duckdb::query_operator_options(*a.context)->scan_task_batch_size == 67890);
  execute(a, "RESET scan_task_batch_size");
  CHECK(duckdb::query_operator_options(*a.context)->scan_task_batch_size ==
        defaults.scan_task_batch_size);
}

TEST_CASE("Sirius admission configuration has one authoritative limit",
          "[sirius][config][query_admission]")
{
  auto path = fs::temp_directory_path() / "sirius_admission_config.yaml";
  finally remove{[&] { fs::remove(path); }};
  auto load = [&](const char* yaml) {
    {
      std::ofstream out(path);
      out << yaml;
    }
    sirius::sirius_config cfg;
    cfg.load_from_file(path);
    return cfg;
  };
  CHECK(load("sirius: {max_concurrent_queries: 4}").max_concurrent_queries() == 4);
  REQUIRE_THROWS_WITH(load("sirius: {executor: {scan_manager: {max_concurrent_queries: 2}}}"),
                      Catch::Matchers::ContainsSubstring("unknown config key"));
  REQUIRE_THROWS(load("sirius: {max_concurrent_queries: 0}"));
  CHECK(load("sirius: {}").max_concurrent_queries() == 1);
}
