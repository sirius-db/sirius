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

// distribute_plan on plans the plan generator built from SQL in one process, each worker's copy
// rewritten on its own thread over a loopback exchange: where the exchanges go, what they route
// on, what it refuses, and a description mismatch between workers.

#include "data/data_batch_utils.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exchange/transport.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_discard_sink.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_window.hpp"
#include "operator/sort_range_test_utils.hpp"
#include "planner/build_side_choice.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "transparent/parquet_footer_statistics.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime.h>

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

namespace {

using sirius::exchange::exchange_service;
using sirius::op::exchange_spec;
using sirius::op::sirius_physical_operator;
using sirius::test::exchange_utils::frame_ring;
using sirius::test::exchange_utils::loopback_hub;
using sirius::test::exchange_utils::worker_t;
using T    = sirius::op::SiriusPhysicalOperatorType;
using plan = duckdb::unique_ptr<sirius_physical_operator>;

constexpr std::size_t KiB = std::size_t{1} << 10;

void write_config(fs::path const& yaml_path)
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_fraction: 0.2\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: 4000000000\n"
       "      initial_number_pools: 2\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    pipeline:\n"
       "      num_threads: 2\n"
       "    task_creator:\n"
       "      num_threads: 1\n"
       "    downgrade:\n"
       "      num_threads: 1\n";
}

void pause_shared_envs()
{
  for (auto* env : {sirius::test::g_shared_env,
                    sirius::test::g_integration_env,
                    sirius::test::g_integration_env_2gpu}) {
    if (env && env->is_active()) { env->pause(); }
  }
}

class physical_planner : public sirius::planner::sirius_physical_plan_generator {
 public:
  using sirius_physical_plan_generator::sirius_physical_plan_generator;

  plan lowered(duckdb::unique_ptr<duckdb::LogicalOperator> logical)
  {
    logical->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*logical);
    auto p = create_plan(*logical);
    insert_gpu_pipeline_operators(p);
    return p;
  }
};

/// Parquet fixtures with columns k and v exposed as views in one Sirius database.
/// `big` and `big2` have 100,000 rows each, `huge` has 1,000,000, `small` has 10, and
/// `lines` has 100,000 rows over 20,000 keys.
struct tables {
  sirius::test::scratch_dir scratch{"distribute_plan"};
  std::unique_ptr<sirius::test::shared_test_env> env;

  tables()
  {
    pause_shared_envs();
    auto const config = scratch.path() / "sirius.yaml";
    write_config(config);
    {
      sirius::test::scoped_sirius_disable disable_sirius;
      duckdb::DuckDB db(nullptr);
      duckdb::Connection gen(db);
      for (auto const& [name, rows] : std::vector<std::pair<std::string, int>>{
             {"big", 100'000}, {"big2", 100'000}, {"huge", 1'000'000}, {"small", 10}}) {
        auto r = gen.Query("COPY (SELECT range AS k, range % 7 AS v FROM range(" +
                           std::to_string(rows) + ")) TO " + path(name) + " (FORMAT PARQUET)");
        REQUIRE_FALSE(r->HasError());
      }
      // Five rows per key, for a TPC-H Q18 shape over `big` and `lines`.
      auto r = gen.Query("COPY (SELECT range % 20000 AS k, range % 7 AS v FROM range(100000)) TO " +
                         path("lines") + " (FORMAT PARQUET)");
      REQUIRE_FALSE(r->HasError());
    }
    env      = std::make_unique<sirius::test::shared_test_env>(config);
    auto con = env->make_connection();
    for (auto const* name : {"big", "big2", "huge", "small", "lines"}) {
      REQUIRE_FALSE(con
                      .Query(std::string{"CREATE VIEW "} + name +
                             " AS SELECT * FROM read_parquet(" + path(name) + ")")
                      ->HasError());
    }
  }

  [[nodiscard]] std::string path(std::string const& name) const
  {
    return sirius::test::sql_literal((scratch.path() / (name + ".parquet")).string());
  }
};

/// The tables of the running test case. Its sections only plan over them, so they are built for
/// the first section and kept for the others; they go when the case ends, before any other test
/// opens a database.
std::unique_ptr<tables> case_tables;

struct drop_case_tables : Catch::EventListenerBase {
  using EventListenerBase::EventListenerBase;
  void testCaseEnded(Catch::TestCaseStats const&) override { case_tables.reset(); }
};
CATCH_REGISTER_LISTENER(drop_case_tables)

tables& tables_of_this_case()
{
  if (!case_tables) { case_tables = std::make_unique<tables>(); }
  return *case_tables;
}

/// A connection of its own to the test case's tables, so what a section sets ends with the
/// section, and one-process plans of SQL over them.
struct fixture {
  tables& shared;
  std::unique_ptr<duckdb::Connection> con;

  fixture() : shared(tables_of_this_case())
  {
    con = std::make_unique<duckdb::Connection>(shared.env->make_connection());
    REQUIRE_FALSE(con->Query("SET gpu_execution = false")->HasError());
  }

  plan lowered(std::string const& sql,
               bool allow_full_key_window_cuts                  = true,
               sirius::planner::plan_description* describe_into = nullptr)
  {
    REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
    physical_planner planner(*con->context);
    planner.allow_full_key_window_cuts = allow_full_key_window_cuts;
    planner.describe_into              = describe_into;
    auto p                             = planner.lowered(con->ExtractPlan(sql));
    REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
    return p;
  }

  /// The one-process plan of @p sql that GPU execution runs: the copy of DuckDB's plan that
  /// `sirius_optimizer_hook` captures after Sirius's logical rewrites, such as the subquery
  /// aggregate reuse.
  plan lowered_after_rewrites(
    std::string const& sql,
    std::function<void(duckdb::LogicalOperator&)> const& before_binding = {})
  {
    REQUIRE_FALSE(con->Query("SET gpu_execution = true")->HasError());
    REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
    // Planning runs the hook, which keeps its copy in the connection's state.
    std::ignore      = con->ExtractPlan(sql);
    auto const state = duckdb::get_sirius_connection_state(*con->context);
    REQUIRE(state);
    auto captured = state->take_captured_plan_if_current();
    REQUIRE(captured);
    if (before_binding) { before_binding(*captured); }
    physical_planner planner(*con->context);
    auto p = planner.lowered(std::move(captured));
    REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
    REQUIRE_FALSE(con->Query("SET gpu_execution = false")->HasError());
    return p;
  }

  /// Adds table @p name, the rows of @p select written to Parquet in row groups of
  /// @p row_group_size rows, with the COPY options @p options.
  void add_table(std::string const& name,
                 std::string const& select,
                 int row_group_size,
                 std::string const& options = "")
  {
    {
      sirius::test::scoped_sirius_disable disable_sirius;
      duckdb::DuckDB db(nullptr);
      duckdb::Connection gen(db);
      auto r = gen.Query("COPY (" + select + ") TO " + shared.path(name) +
                         " (FORMAT PARQUET, ROW_GROUP_SIZE " + std::to_string(row_group_size) +
                         options + ")");
      REQUIRE_FALSE(r->HasError());
    }
    REQUIRE_FALSE(con
                    ->Query("CREATE OR REPLACE VIEW " + name + " AS SELECT * FROM read_parquet(" +
                            shared.path(name) + ")")
                    ->HasError());
  }

  /// Reads Parquet footers through the scan manager, as the plan generator does.
  [[nodiscard]] sirius::planner::parquet_footer_reader footers() const
  {
    auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    return [ctx](std::string const& file,
                 sirius::io::scoped_object_store_configs::snapshot const* planned) {
      return ctx->get_scan_manager().parquet_footer(file, planned);
    };
  }

  [[nodiscard]] cucascade::memory::memory_space& gpu() const
  {
    auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    return *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  }
};

/// Workers in one process, each with an exchange service over the loopback fabric.
struct workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<sirius::exchange::fabric> fab;
    std::shared_ptr<exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;
  sirius::exec::query_lifecycle_registry lifecycle;

  workers(worker_t world, cucascade::memory::memory_space& gpu) : hub(world), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv    = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<exchange_service>(*o.fab, *o.send, *o.recv, gpu, nullptr);
    }
  }
  ~workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
};

/// Rewrites plans[r] as worker r of @p c, each on its own thread; returns each worker's error. The
/// plans hold the workers' services: declare @p c before them, so it outlives them. @p scans, if
/// given, holds each worker's records of its plan's scans. With @p given every worker builds that
/// description, as the workers of a gateway do.
std::vector<std::string> distribute(std::vector<plan>& plans,
                                    workers& c,
                                    fixture& f,
                                    std::uint64_t query                                   = 7,
                                    std::uint64_t sort_sample_bytes                       = 0,
                                    std::vector<sirius::planner::plan_scans>* scans       = nullptr,
                                    sirius::planner::plan_description const* given        = nullptr,
                                    sirius::planner::parquet_footer_reader const& footers = {},
                                    sirius::planner::parquet_footer_reader const& prefetch = {},
                                    sirius::transparent::footer_read_limits limits         = {},
                                    sirius::planner::complete_group_guards const& guards   = {})
{
  auto const world = static_cast<worker_t>(plans.size());
  std::vector<std::string> errors(world);
  std::vector<std::thread> threads;
  for (worker_t r = 0; r < world; ++r) {
    threads.emplace_back([&, r] {
      try {
        sirius::planner::distribute_plan(plans[r],
                                         c.all[r].service,
                                         f.gpu(),
                                         query,
                                         c.lifecycle,
                                         sort_sample_bytes,
                                         scans ? &scans->at(r) : nullptr,
                                         given,
                                         footers,
                                         prefetch,
                                         {},
                                         limits,
                                         guards);
      } catch (std::exception const& e) {
        errors[r] = e.what();
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  return errors;
}

std::vector<plan> plan_on_every_worker(fixture& f, std::string const& sql, worker_t world)
{
  std::vector<plan> plans;
  for (worker_t r = 0; r < world; ++r) {
    plans.push_back(f.lowered(sql));
  }
  return plans;
}

sirius_physical_operator* find(sirius_physical_operator& node, T type)
{
  if (node.type == type) { return &node; }
  for (auto& child : node.children) {
    if (auto* found = find(*child, type)) { return found; }
  }
  return nullptr;
}

/// The operators of @p type in the tree under @p node.
std::vector<sirius_physical_operator*> find_all(sirius_physical_operator& node, T type)
{
  std::vector<sirius_physical_operator*> found;
  if (node.type == type) { found.push_back(&node); }
  for (auto& child : node.children) {
    auto below = find_all(*child, type);
    found.insert(found.end(), below.begin(), below.end());
  }
  return found;
}

/// The operators of @p node's tree, in pre-order with their arity.
std::string operators_of(sirius_physical_operator const& node)
{
  auto names = sirius::op::SiriusPhysicalOperatorToString(node.type) + "(";
  for (auto const& child : node.children) {
    names += operators_of(*child);
  }
  return names + ")";
}

/// The exchange sink directly below @p partition, or null when its input is not exchanged.
sirius::op::sirius_physical_exchange_sink const* sink_below(sirius_physical_operator& partition)
{
  auto& input = *partition.children.at(0);
  if (input.type != T::EXCHANGE_SOURCE) { return nullptr; }
  return &input.children.at(0)->Cast<sirius::op::sirius_physical_exchange_sink>();
}

/// A hash join's probe and build PARTITIONs (each side is CONCAT → PARTITION → input).
std::pair<sirius_physical_operator*, sirius_physical_operator*> join_sides(
  sirius_physical_operator& join)
{
  return {join.children.at(0)->children.at(0).get(), join.children.at(1)->children.at(0).get()};
}

/// Records whether its stream was failed: on attach if its query was aborted by then, or on the
/// exchange's thread when the abort arrives.
struct recording : sirius::exchange::inbound {
  std::atomic<bool> failed{false};
  void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
  void on_end(worker_t) override {}
  void on_error(std::exception_ptr) override { failed = true; }
};

}  // namespace

TEST_CASE("distribute_plan broadcasts a small build and hashes a large one", "[exchange][planner]")
{
  fixture f;

  SECTION("a small build is broadcast and the probe stays")
  {
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, "SELECT b.v FROM big b JOIN small s ON b.k = s.k", 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build] = join_sides(*join);
    REQUIRE(sink_below(*build));
    CHECK(sink_below(*build)->spec().routing == exchange_spec::mode::broadcast);
    CHECK_FALSE(sink_below(*probe));
  }

  SECTION("builds as large as their probe are hashed on the join keys, on 3 workers")
  {
    workers c(3, f.gpu());
    auto plans = plan_on_every_worker(f, "SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k", 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(3));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build] = join_sides(*join);
    for (auto* side : {probe, build}) {
      REQUIRE(sink_below(*side));
      auto const& spec = sink_below(*side)->spec();
      CHECK(spec.routing == exchange_spec::mode::hash);
      CHECK(spec.key_columns ==
            side->Cast<sirius::op::sirius_physical_partition>().partition_keys());
      CHECK_FALSE(spec.null_keys_to_every_worker);
    }
  }

  SECTION("a hashed MARK join sends its NULL build keys to every worker")
  {
    workers c(3, f.gpu());
    auto plans = plan_on_every_worker(f, "SELECT k, k IN (SELECT k FROM big2) FROM big", 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(3));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    REQUIRE(join->Cast<sirius::op::sirius_physical_hash_join>().join_type ==
            duckdb::JoinType::MARK);
    auto [probe, build] = join_sides(*join);
    REQUIRE(sink_below(*probe));
    REQUIRE(sink_below(*build));
    CHECK_FALSE(sink_below(*probe)->spec().null_keys_to_every_worker);
    CHECK(sink_below(*build)->spec().null_keys_to_every_worker);
  }

  SECTION("a join that emits unmatched build rows is hashed however small its build")
  {
    workers c(2, f.gpu());
    auto plans =
      plan_on_every_worker(f, "SELECT b.v, s.v FROM big b FULL OUTER JOIN small s ON b.k = s.k", 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build] = join_sides(*join);
    for (auto* side : {probe, build}) {
      REQUIRE(sink_below(*side));
      CHECK(sink_below(*side)->spec().routing == exchange_spec::mode::hash);
    }
  }
}

TEST_CASE("distribute_plan has a merged join's build CONCAT close its publication",
          "[exchange][planner]")
{
  fixture f;
  // Filtered builds: a build that covers its whole key domain publishes no filter. Both sides
  // alike, so on 3 workers the build is too large to broadcast.
  auto const hashed =
    std::string{"SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k WHERE b.v < 5 AND c.v < 5"};
  auto const broadcast =
    std::string{"SELECT b.v FROM big b JOIN small s ON b.k = s.k WHERE s.v < 5"};
  /// Freezes @p join's targets, as execution does, finalizes its build CONCAT, and returns whether
  /// every target then expects no more filters.
  auto const closed_by_build_finalize = [](sirius_physical_operator& node) {
    auto& join          = node.Cast<sirius::op::sirius_physical_hash_join>();
    auto const& targets = join.dynamic_filter_plan().probe_targets();
    REQUIRE_FALSE(targets.empty());
    for (auto const& target : targets) {
      target.filter_set->freeze_registration();
      REQUIRE_FALSE(target.filter_set->snapshot().terminal());
    }
    join.children.at(1)->finalize_operator();
    return std::ranges::all_of(
      targets, [](auto const& target) { return target.filter_set->snapshot().terminal(); });
  };

  SECTION("a hashed join that merges its filters closes at its build's finalize")
  {
    workers c(3, f.gpu());
    auto plans = plan_on_every_worker(f, hashed, 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(3));
    for (auto& p : plans) {
      auto* join = find(*p, T::HASH_JOIN);
      REQUIRE(join);
      REQUIRE(join->Cast<sirius::op::sirius_physical_hash_join>()
                .dynamic_filter_plan()
                .cross_worker_merge());
      auto const& filters =
        join->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan();
      CHECK(filters.policy().fixed_bloom_keys ==
            sirius::planner::merged_bloom_keys(join->children.at(1)->estimated_cardinality,
                                               filters.max_bloom_bytes_per_gpu(),
                                               3,
                                               filters.admitted_keys().size()));
      CHECK(closed_by_build_finalize(*join));
    }
  }

  SECTION("a merged Bloom is cut to the Bloom budget")
  {
    // The budget, 4x scan_task_batch_size, is 512 KiB: at 2 bytes a key and 4 Blooms a key on 3
    // workers, 2^16 keys, the floor. The build is estimated above 2^16 rows, so only a planner
    // that applies the budget sizes the Bloom at the floor.
    REQUIRE_FALSE(f.con->Query("SET scan_task_batch_size = 131072")->HasError());
    workers c(3, f.gpu());
    auto plans = plan_on_every_worker(
      f, "SELECT b.v, c.v FROM huge b JOIN huge c ON b.k = c.k WHERE b.v < 5 AND c.v < 5", 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(3));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto const& filters = join->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan();
    REQUIRE(filters.cross_worker_merge());
    REQUIRE(join->children.at(1)->estimated_cardinality > (std::size_t{1} << 16));
    CHECK(filters.policy().fixed_bloom_keys == std::size_t{1} << 16);
  }

  SECTION("a join whose smallest Blooms are over the Bloom budget merges no filters")
  {
    // 256 KiB hold 2^15 keys a Bloom, under the floor.
    REQUIRE_FALSE(f.con->Query("SET scan_task_batch_size = 65536")->HasError());
    workers c(3, f.gpu());
    auto plans = plan_on_every_worker(
      f, "SELECT b.v, c.v FROM huge b JOIN huge c ON b.k = c.k WHERE b.v < 5 AND c.v < 5", 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(3));
    for (auto& p : plans) {
      auto* join = find(*p, T::HASH_JOIN);
      REQUIRE(join);
      auto const& filters =
        join->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan();
      CHECK(filters.cross_worker_merge() == nullptr);
      // Nor does a worker publish the Bloom of its own share of the build.
      REQUIRE_FALSE(filters.probe_targets().empty());
      for (auto const& target : filters.probe_targets()) {
        target.filter_set->freeze_registration();
        auto const snapshot = target.filter_set->snapshot();
        CHECK(snapshot.terminal());
        CHECK(snapshot.empty());
      }
    }
  }

  SECTION("a broadcast join, and a plan for one process, wait for the join's own finalize")
  {
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, broadcast, 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* broadcast_join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(broadcast_join);
    auto [probe, build] = join_sides(*broadcast_join);
    REQUIRE(sink_below(*build));
    REQUIRE(sink_below(*build)->spec().routing == exchange_spec::mode::broadcast);
    CHECK_FALSE(closed_by_build_finalize(*broadcast_join));

    auto local = f.lowered(hashed);
    auto* join = find(*local, T::HASH_JOIN);
    REQUIRE(join);
    CHECK_FALSE(closed_by_build_finalize(*join));
  }
}

TEST_CASE("distribute_plan drops a right semi or anti join's early build publication",
          "[exchange][planner]")
{
  fixture f;
  std::string const join_type = GENERATE("SEMI", "ANTI");
  CAPTURE(join_type);
  // The filtered side is the smaller, so DuckDB builds on it: a right semi or anti join, which
  // one process plans with a BUILD_FILTER that publishes before the build is complete.
  auto const sql =
    "SELECT b.k FROM big b " + join_type + " JOIN big2 c ON b.k = c.k WHERE b.v <> 0";
  {
    auto const local = f.lowered(sql);
    auto* join       = find(*local, T::HASH_JOIN);
    REQUIRE(join);
    REQUIRE(join->Cast<sirius::op::sirius_physical_hash_join>().join_type ==
            (join_type == "SEMI" ? duckdb::JoinType::RIGHT_SEMI : duckdb::JoinType::RIGHT_ANTI));
    REQUIRE(find(*local, T::BUILD_FILTER));
    // At least 2^14 rows, or distribute_plan cancels the publication as too small to merge anyway.
    REQUIRE(join->children[1]->estimated_cardinality >= std::size_t{1} << 14);
  }
  workers c(2, f.gpu());
  auto plans = plan_on_every_worker(f, sql, 2);
  REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
  for (auto& p : plans) {
    CHECK_FALSE(find(*p, T::BUILD_FILTER));
    auto* join = find(*p, T::HASH_JOIN);
    REQUIRE(join);
    auto& hash_join = join->Cast<sirius::op::sirius_physical_hash_join>();
    // Nothing merges this join's filters, and its targets expect none before it runs.
    CHECK(hash_join.dynamic_filter_plan().cross_worker_merge() == nullptr);
    auto const& targets = hash_join.dynamic_filter_plan().probe_targets();
    REQUIRE_FALSE(targets.empty());
    for (auto const& target : targets) {
      // As execution does once planning is over; then a snapshot is terminal when every
      // producer has finished.
      target.filter_set->freeze_registration();
      auto const snapshot = target.filter_set->snapshot();
      CHECK(snapshot.terminal());
      CHECK(snapshot.empty());
    }
    auto [probe, build] = join_sides(*join);
    for (auto* side : {probe, build}) {
      REQUIRE(sink_below(*side));
      CHECK(sink_below(*side)->spec().routing == exchange_spec::mode::hash);
    }
  }
}

TEST_CASE("distribute_plan range-exchanges an ORDER BY on the sample's order",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto const sql = std::string{"SELECT k, v FROM big ORDER BY v DESC NULLS FIRST, k"};
  auto plans     = plan_on_every_worker(f, sql, 2);
  REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
  // The result is gathered to worker 0 in worker order.
  REQUIRE(plans[0]->type == T::EXCHANGE_SOURCE);
  CHECK(plans[0]->Cast<sirius::op::sirius_physical_exchange_source>().ordered());
  for (auto const& plan : plans) {
    // Every worker's sink numbers its batches by MERGE_SORT's positions.
    auto const& gather =
      plan->children.at(0)->Cast<sirius::op::sirius_physical_exchange_sink>().spec();
    CHECK(gather.routing == exchange_spec::mode::gather);
    CHECK(gather.ordered);
    CHECK(plan->children.at(0)->children.at(0)->type == T::MERGE_SORT);
  }
  auto* partition = find(*plans[0], T::SORT_PARTITION);
  REQUIRE(partition);
  REQUIRE(sink_below(*partition));
  auto const& spec = sink_below(*partition)->spec();
  CHECK(spec.routing == exchange_spec::mode::range);
  CHECK(spec.key_columns == std::vector<int>{1, 0});
  CHECK(spec.column_order ==
        std::vector<cudf::order>{cudf::order::DESCENDING, cudf::order::ASCENDING});
  // cuDF orders NULL as the smallest value under BEFORE: last when descending.
  CHECK(spec.null_precedence.at(0) == cudf::null_order::AFTER);
  auto* sample = find(*plans[0], T::SORT_SAMPLE);
  REQUIRE(sample);
  // Its boundary tasks are owed even with no input: the other workers wait for this one's sample.
  CHECK_FALSE(sample->all_ports_empty());
  // The planned sample stays, now taking its boundaries from every worker's sample: SORT_PARTITION
  // and the range sink read its layout, and its settings are those of the local plan.
  auto const* distributed = &sample->Cast<sirius::op::sirius_physical_sort_sample>();
  CHECK(distributed->cross_worker_boundaries() != nullptr);
  REQUIRE(distributed->range_layout() != nullptr);
  CHECK(partition->Cast<sirius::op::sirius_physical_sort_partition>().range_layout() ==
        distributed->range_layout());
  CHECK(sink_below(*partition)->range_layout() == distributed->range_layout());
  auto const local = f.lowered(sql);
  auto const& planned =
    find(*local, T::SORT_SAMPLE)->Cast<sirius::op::sirius_physical_sort_sample>();
  CHECK(distributed->sort_sample_bytes() == planned.sort_sample_bytes());
  CHECK(distributed->max_partition_bytes_override() == planned.max_partition_bytes_override());
  CHECK(distributed->max_partition_memory_fraction() == planned.max_partition_memory_fraction());
  CHECK(distributed->orders.size() == planned.orders.size());
  CHECK(distributed->types == planned.types);
  CHECK(distributed->estimated_cardinality == planned.estimated_cardinality);
  REQUIRE(distributed->children.size() == 1);
  // The key rows are still taken where the worker sorts, before the exchange.
  CHECK(distributed->children[0]->type == T::SORT_KEY_SAMPLE);
}

TEST_CASE("distribute_plan leaves a discard sink on every worker and gathers its counts",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto const copy = [](std::string const& query, std::string const& options = "") {
    return "COPY (" + query + ") TO '/dev/null' (FORMAT sirius_discard" + options + ")";
  };

  SECTION("an ORDER BY: each worker drops the range it merged")
  {
    auto plans =
      plan_on_every_worker(f, copy("SELECT k, v FROM big ORDER BY v, k", ", check_order true"), 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto const& plan : plans) {
      // The count is on worker 0 once the merge has run: nothing is gathered above the plan, and
      // the sorted rows cross no exchange after the range exchange.
      CHECK(plan->type != T::EXCHANGE_SOURCE);
      auto* sink = find(*plan, T::DISCARD_SINK);
      REQUIRE(sink);
      CHECK(sink->children.at(0)->type == T::MERGE_SORT);
      // Each worker checks the order of the rows it holds.
      CHECK(sink->Cast<sirius::op::sirius_physical_discard_sink>().order_checked());
      // The partial sums of the counts are gathered to worker 0, which merges them.
      auto* merge = find(*plan, T::MERGE_AGGREGATE);
      REQUIRE(merge);
      auto& source = *merge->children.at(0);
      REQUIRE(source.type == T::EXCHANGE_SOURCE);
      auto const& gather =
        source.children.at(0)->Cast<sirius::op::sirius_physical_exchange_sink>().spec();
      CHECK(gather.routing == exchange_spec::mode::gather);
      CHECK_FALSE(gather.ordered);
      auto& partial = *source.children.at(0)->children.at(0);
      CHECK(partial.type == T::UNGROUPED_AGGREGATE);
      CHECK(partial.children.at(0).get() == sink);
      auto* partition = find(*plan, T::SORT_PARTITION);
      REQUIRE(partition);
      REQUIRE(sink_below(*partition));
      CHECK(sink_below(*partition)->spec().routing == exchange_spec::mode::range);
    }
  }

  SECTION("no ORDER BY: each worker drops the rows it scanned")
  {
    auto plans = plan_on_every_worker(f, copy("SELECT k, v FROM big"), 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto const& plan : plans) {
      CHECK(plan->type != T::EXCHANGE_SOURCE);
      REQUIRE(find(*plan, T::DISCARD_SINK));
      // The only exchange is the gather of the partial sums.
      CHECK(find_all(*plan, T::EXCHANGE_SINK).size() == 1);
      auto* merge = find(*plan, T::MERGE_AGGREGATE);
      REQUIRE(merge);
      CHECK(merge->children.at(0)->type == T::EXCHANGE_SOURCE);
    }
  }
}

TEST_CASE("a planned range-exchanged sort keeps a peer's early rows until its boundaries are made",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  std::vector<cucascade::shared_data_repository> repos(c.all.size());
  auto plans = plan_on_every_worker(f, "SELECT k, v FROM big ORDER BY v DESC NULLS FIRST, k", 2);
  REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));

  // As the plan wired them: each worker's SORT_SAMPLE, which asks every worker for its boundaries,
  // and worker 0's range exchange source below SORT_PARTITION, gated on that worker's layout.
  std::vector<sirius::op::sirius_physical_sort_sample*> samples;
  for (std::size_t r = 0; r < plans.size(); ++r) {
    auto* sample = find(*plans[r], T::SORT_SAMPLE);
    REQUIRE(sample);
    auto& sort_sample = sample->Cast<sirius::op::sirius_physical_sort_sample>();
    sirius::test::sort_range::attach_finished_input(sort_sample, repos[r]);
    samples.push_back(&sort_sample);
  }
  auto* partition = find(*plans[0], T::SORT_PARTITION);
  REQUIRE(partition);
  REQUIRE(partition->children.at(0)->type == T::EXCHANGE_SOURCE);
  auto& source = partition->children.at(0)->Cast<sirius::op::sirius_physical_exchange_source>();

  auto const stream = f.gpu().acquire_stream();
  // One of a sample's two boundary tasks. Neither takes a batch.
  auto const run_boundary_task = [&](sirius::op::sirius_physical_sort_sample& sample) {
    auto task = sirius::test::sort_range::claim_boundary_task(sample, f.gpu(), stream);
    static_cast<void>(sample.execute(*task, stream));
  };
  auto const wait_until = [](auto const& ready) {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    while (!ready()) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
  };

  // Both workers share their samples, which hold no rows here, and the gather completes on both.
  for (auto* sample : samples) {
    run_boundary_task(*sample);
  }
  wait_until([&] {
    return samples[0]->cross_worker_boundaries()->ready() &&
           samples[1]->cross_worker_boundaries()->ready();
  });
  // Worker 1 makes its boundaries first, and so may send at once. Worker 0 has not made its own.
  run_boundary_task(*samples[1]);
  REQUIRE(samples[1]->boundaries_computed());
  REQUIRE_FALSE(samples[0]->boundaries_computed());
  // The gate reads worker 0's layout, the flag its SORT_PARTITION checks a batch against.
  REQUIRE_FALSE(samples[0]->range_layout()->ready());

  std::vector<std::int64_t> const keys(8, 0);
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          static_cast<cudf::size_type>(keys.size()),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          f.gpu().get_default_allocator());
  REQUIRE(cudaMemcpyAsync(column->mutable_view().data<std::int64_t>(),
                          keys.data(),
                          keys.size() * sizeof(std::int64_t),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  // The exchange sends from its own stream.
  stream.sync();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  auto early = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                       f.gpu(),
                                       stream,
                                       sirius::telemetry::batch_telemetry_info{});
  c.all[1].service->send(source.stream(), 0, std::move(early));
  c.all[1].service->close(source.stream(), 0);
  c.all[0].service->close(source.stream(), 0);

  // With its gate shut the source has no hint left once every sender has ended, and worker 1's
  // end follows its batch. So the batch is here, and it is held: no task is offered it.
  wait_until([&] { return !source.get_next_task_hint().has_value(); });
  CHECK(source.get_next_task_input_data() == nullptr);
  CHECK_FALSE(source.all_ports_empty());

  SECTION("worker 0 runs its second boundary task")
  {
    run_boundary_task(*samples[0]);
    REQUIRE(samples[0]->boundaries_computed());
  }
  SECTION("the layout opens the gate before SORT_SAMPLE reports completion")
  {
    // Publish the same single partition the empty sample would produce, leaving the task undone.
    samples[0]->range_layout()->set_partitions(1, nullptr, {}, {});
    REQUIRE_FALSE(samples[0]->boundaries_computed());
  }
  REQUIRE(samples[0]->range_layout()->ready());
  auto const hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == sirius::op::TaskCreationHint::READY);
  auto const data = source.get_next_task_input_data();
  REQUIRE(data != nullptr);
  CHECK(
    dynamic_cast<sirius::op::pipelineable_operator_data const&>(*data).get_data_batches().size() ==
    1);
  CHECK(source.all_ports_empty());
}

TEST_CASE("distribute_plan has a range-exchanged sort left at all input sample early",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  constexpr std::uint64_t early_bytes = 4096;
  auto plans = plan_on_every_worker(f, "SELECT k, v FROM big ORDER BY v DESC NULLS FIRST, k", 2);
  auto const sample_bytes = [&] {
    auto* sample = find(*plans[0], T::SORT_SAMPLE);
    REQUIRE(sample);
    return sample->Cast<sirius::op::sirius_physical_sort_sample>().sort_sample_bytes();
  };
  // As one process plans it, the sort waits for all its input.
  REQUIRE(sample_bytes() == 0);
  REQUIRE(distribute(plans, c, f, 7, early_bytes) == std::vector<std::string>(2));
  // The workers weight their samples by this budget.
  CHECK(sample_bytes() == early_bytes);
}

TEST_CASE("instantiate_plan builds a description only into a plan whose joins it was made for",
          "[exchange][planner]")
{
  fixture f;
  workers c(3, f.gpu());
  auto const instantiate = [&](plan& p, sirius::planner::plan_description const& description) {
    sirius::planner::instantiate_plan(p, description, c.all[1].service, f.gpu(), 7, c.lifecycle);
  };

  SECTION("a self-join cannot follow a description made with the opposite build side")
  {
    sirius::test::disabled_optimizers_guard shape{
      *f.con, "statistics_propagation,join_order,build_side_probe_side"};
    sirius::test::scoped_sirius_setting no_dynamic_filter{*f.con, "enable_dynamic_filter", false};
    auto const sql = "SELECT sum(a.v - b.v) FROM big a JOIN big b ON a.k = b.k WHERE a.v < 5";
    // Each worker plans the same SQL. The 100,000-row build is between their GPU budgets.
    std::vector<std::uint64_t> swaps;
    auto described = f.lowered_after_rewrites(sql, [&](auto& logical) {
      swaps = sirius::planner::swap_unfiltered_builds(*f.con->context, logical, 1);
    });
    auto mine      = f.lowered_after_rewrites(sql, [&](auto& logical) {
      REQUIRE(
        sirius::planner::swap_unfiltered_builds(*f.con->context, logical, 10'000'000).empty());
    });
    REQUIRE(swaps == std::vector<std::uint64_t>{0});
    REQUIRE(operators_of(*described) == operators_of(*mine));
    auto const description = sirius::planner::describe_plan(described, 3, 0, swaps);
    CHECK_THROWS_WITH(instantiate(mine, description),
                      Catch::Matchers::ContainsSubstring("made for another plan"));
    CHECK_NOTHROW(sirius::planner::instantiate_plan(
      described, description, c.all[1].service, f.gpu(), 7, c.lifecycle, {}, swaps));
  }

  SECTION("the same operators with a join that publishes filters are another plan")
  {
    // Filtered builds publish a dynamic filter. Both sides alike, so on 3 workers the join is
    // hashed.
    auto const sql =
      "SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k WHERE b.v < 5 AND c.v < 5";
    auto described     = f.lowered(sql);
    auto mine          = f.lowered(sql);
    auto const join_of = [](plan& p) -> sirius::op::sirius_physical_hash_join& {
      auto* join = find(*p, T::HASH_JOIN);
      REQUIRE(join);
      return join->Cast<sirius::op::sirius_physical_hash_join>();
    };
    // The describing worker's join publishes none: its filters have no replica on GPU -1.
    join_of(described).restrict_dynamic_filter_replicas({-1});
    REQUIRE_FALSE(join_of(described).publishes_dynamic_filters());
    REQUIRE(join_of(mine).publishes_dynamic_filters());
    REQUIRE(operators_of(*described) == operators_of(*mine));
    auto const description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE_FALSE(description.joins[0].broadcast);
    CHECK(description.joins[0].filters ==
          sirius::planner::plan_description::join::filter_publication::none);
    // Built, this worker's join would keep a filter of its share of the build keys alone.
    CHECK_THROWS_WITH(
      instantiate(mine, description),
      Catch::Matchers::ContainsSubstring("was made for another plan than this worker's"));
    CHECK(find(*mine, T::EXCHANGE_SINK) == nullptr);
  }

  SECTION("a record that broadcasts the build of a join that emits unmatched build rows is refused")
  {
    auto const sql   = "SELECT b.v, s.v FROM big b FULL OUTER JOIN small s ON b.k = s.k";
    auto described   = f.lowered(sql);
    auto description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE_FALSE(description.joins[0].broadcast);
    REQUIRE(description.exchanges.size() == 3);
    // As the description of a broadcast join is: one exchange, under the build, then the gather.
    description.joins[0]  = {.broadcast = true};
    description.exchanges = {{exchange_spec{.routing = exchange_spec::mode::broadcast}, false},
                             description.exchanges.back()};
    auto mine             = f.lowered(sql);
    CHECK_THROWS_WITH(instantiate(mine, description),
                      Catch::Matchers::ContainsSubstring(
                        "emits unmatched build rows: it was made for another plan"));
  }

  using publication = sirius::planner::plan_description::join::filter_publication;
  // Filtered builds publish a dynamic filter. Both sides alike, so on 3 workers the join is hashed.
  auto const hashed =
    std::string{"SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k WHERE b.v < 5 AND c.v < 5"};
  auto const join_of = [](plan& p) -> sirius::op::sirius_physical_hash_join& {
    auto* join = find(*p, T::HASH_JOIN);
    REQUIRE(join);
    return join->Cast<sirius::op::sirius_physical_hash_join>();
  };

  SECTION("a record that leaves a hashed join's filters as they are is refused")
  {
    auto described   = f.lowered(hashed);
    auto description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE_FALSE(description.joins[0].broadcast);
    REQUIRE(description.joins[0].filters == publication::merged);
    // Built, each worker's filter would hold its own share of the build keys, and drop rows
    // that another worker's build matches.
    description.joins[0] = {};
    auto mine            = f.lowered(hashed);
    CHECK_THROWS_WITH(
      instantiate(mine, description),
      Catch::Matchers::ContainsSubstring("neither merges nor cancels the dynamic filters of a"));
  }

  SECTION("a record that merges the filters of a join that publishes none is refused")
  {
    // No worker's join publishes: its filters have no replica on GPU -1.
    auto described = f.lowered(hashed);
    auto mine      = f.lowered(hashed);
    join_of(described).restrict_dynamic_filter_replicas({-1});
    join_of(mine).restrict_dynamic_filter_replicas({-1});
    REQUIRE_FALSE(join_of(mine).publishes_dynamic_filters());
    auto description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE_FALSE(description.joins[0].broadcast);
    REQUIRE(description.joins[0].filters == publication::none);
    description.joins[0] = {.filters = publication::merged, .bloom_keys = std::uint64_t{1} << 16};
    CHECK_THROWS_WITH(instantiate(mine, description),
                      Catch::Matchers::ContainsSubstring("join, which publishes none"));
  }

  SECTION("a record that merges the filters of a right semi join is refused")
  {
    // The filtered side is the smaller, so DuckDB builds on it: a right semi join.
    auto const sql   = "SELECT b.k FROM big b SEMI JOIN big2 c ON b.k = c.k WHERE b.v <> 0";
    auto described   = f.lowered(sql);
    auto description = sirius::planner::describe_plan(described, 3);
    REQUIRE(join_of(described).join_type == duckdb::JoinType::RIGHT_SEMI);
    REQUIRE(description.joins.size() == 1);
    REQUIRE(description.joins[0].filters == publication::cancelled);
    description.joins[0].filters    = publication::merged;
    description.joins[0].bloom_keys = std::uint64_t{1} << 16;
    auto mine                       = f.lowered(sql);
    CHECK_THROWS_WITH(instantiate(mine, description),
                      Catch::Matchers::ContainsSubstring("join, which cannot wait for a merge"));
  }

  SECTION("a record that sizes the merged Bloom filters as no worker does is refused")
  {
    auto described   = f.lowered(hashed);
    auto description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE(description.joins[0].filters == publication::merged);
    // A worker sizes them for 2^16 to 2^30 keys.
    for (auto const keys : {(std::uint64_t{1} << 16) - 1, (std::uint64_t{1} << 30) + 1}) {
      description.joins[0].bloom_keys = keys;
      auto mine                       = f.lowered(hashed);
      CHECK_THROWS_WITH(instantiate(mine, description),
                        Catch::Matchers::ContainsSubstring("merged Bloom filters for " +
                                                           std::to_string(keys) + " keys"));
    }
  }

  SECTION("a record that sizes the merged Bloom filters over this worker's budget is refused")
  {
    // A build estimated above 2^16 rows: the describing worker's budget, the default, sizes the
    // Blooms above the floor.
    auto const sql =
      "SELECT b.v, c.v FROM huge b JOIN huge c ON b.k = c.k WHERE b.v < 5 AND c.v < 5";
    auto described         = f.lowered(sql);
    auto const description = sirius::planner::describe_plan(described, 3);
    REQUIRE(description.joins.size() == 1);
    REQUIRE(description.joins[0].filters == publication::merged);
    auto const sized = description.joins[0].bloom_keys;
    REQUIRE(sized > std::uint64_t{1} << 16);
    // A worker with the same budget builds that size.
    auto same = f.lowered(sql);
    CHECK_NOTHROW(instantiate(same, description));
    // The budget is 4x scan_task_batch_size. At 2 bytes a key and 4 Blooms a key on 3 workers,
    // 512 KiB hold 2^16 keys a Bloom, and 256 KiB hold no Bloom of the smallest size.
    for (auto const [batch, holds] : {std::pair{131072, 65536}, std::pair{65536, 0}}) {
      REQUIRE_FALSE(
        f.con->Query("SET scan_task_batch_size = " + std::to_string(batch))->HasError());
      auto mine = f.lowered(sql);
      CHECK_THROWS_WITH(instantiate(mine, description),
                        Catch::Matchers::ContainsSubstring(
                          "merged Bloom filters for " + std::to_string(sized) +
                          " keys, and this worker's Bloom budget of " + std::to_string(4 * batch) +
                          " bytes holds " + std::to_string(holds) + ":"));
      CHECK(find(*mine, T::EXCHANGE_SINK) == nullptr);
    }
  }
}

TEST_CASE("instantiate_plan gives a range-exchanged sort the description's sample size",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto const sql          = "SELECT k, v FROM big ORDER BY v, k";
  auto const sample_bytes = [](plan& p) {
    auto* sample = find(*p, T::SORT_SAMPLE);
    REQUIRE(sample);
    return sample->Cast<sirius::op::sirius_physical_sort_sample>().sort_sample_bytes();
  };
  auto described         = f.lowered(sql);
  auto const description = sirius::planner::describe_plan(described, 2, 4096);
  REQUIRE(description.sorts.size() == 1);
  CHECK(description.sorts[0].sample_bytes == 4096);
  // This worker's configuration plans the sort with a size of its own, which it would describe.
  REQUIRE_FALSE(f.con->Query("SET sort_sample_bytes = 512")->HasError());
  auto mine = f.lowered(sql);
  REQUIRE(sample_bytes(mine) == 512);
  CHECK(sirius::planner::describe_plan(mine, 2, 4096).sorts.at(0).sample_bytes == 512);
  sirius::planner::instantiate_plan(mine, description, c.all[1].service, f.gpu(), 7, c.lifecycle);
  CHECK(sample_bytes(mine) == 4096);
}

TEST_CASE("distribute_plan exchanges the input rows of aggregates whose partials cannot be sent",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());

  SECTION("a grouped STDDEV_SAMP's rows meet by group key, below the partial")
  {
    auto plans = plan_on_every_worker(f, "SELECT v, stddev_samp(k) FROM big GROUP BY v", 2);
    for (auto const& error : distribute(plans, c, f)) {
      CHECK(error.empty());
    }
    auto* partial = find(*plans[0], T::HASH_GROUP_BY);
    REQUIRE(partial);
    auto const* sink = sink_below(*partial);
    REQUIRE(sink);
    CHECK(sink->spec().routing == exchange_spec::mode::hash);
    CHECK(sink->spec().key_columns ==
          partial->Cast<sirius::op::sirius_physical_grouped_aggregate>().group_idx);
  }

  SECTION("an ungrouped COUNT(DISTINCT)'s rows are gathered, below the partial")
  {
    auto plans = plan_on_every_worker(f, "SELECT count(DISTINCT k), sum(v) FROM big", 2);
    for (auto const& error : distribute(plans, c, f)) {
      CHECK(error.empty());
    }
    auto* partial = find(*plans[0], T::UNGROUPED_AGGREGATE);
    REQUIRE(partial);
    auto const* sink = sink_below(*partial);
    REQUIRE(sink);
    CHECK(sink->spec().routing == exchange_spec::mode::gather);
  }
}

TEST_CASE("an ungrouped COUNT(DISTINCT) is grouped by its value when workers share the query",
          "[exchange][planner]")
{
  using mode = exchange_spec::mode;
  fixture f;
  // The routing of each exchange that @p sql needs, in the order the plan's walk makes them.
  auto const routings = [&](std::string const& sql) {
    sirius::planner::plan_description description;
    std::ignore = f.lowered(sql, true, &description);
    std::vector<mode> found;
    for (auto const& exchange : description.exchanges) {
      found.push_back(exchange.spec.routing);
    }
    return found;
  };
  auto const share = [&] {
    REQUIRE_FALSE(f.con->Query("SET sirius_exchange_worker = 0")->HasError());
    REQUIRE_FALSE(
      f.con->Query("SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'")->HasError());
  };

  SECTION("groups meet by value, and each worker sends one row of counts and sums")
  {
    share();
    auto const beside = GENERATE(as<std::string>{},
                                 "",
                                 ", count(DISTINCT k)",
                                 ", count(*), count(v), count(*) FILTER (WHERE v > 1)",
                                 ", sum(v), sum(v::INTEGER), sum(v::DECIMAL(7, 2))",
                                 ", avg(v), avg(k) FILTER (WHERE v > 1), min(v), max(v)");
    CAPTURE(beside);
    CHECK(routings("SELECT count(DISTINCT k)" + beside + " FROM big") ==
          std::vector{mode::hash, mode::gather});
  }

  SECTION("the input rows are gathered where the aggregate is not split")
  {
    share();
    auto const aggregates = GENERATE(as<std::string>{},
                                     "count(DISTINCT k), count(DISTINCT v)",
                                     "count(DISTINCT k) FILTER (WHERE v > 1)",
                                     "count(DISTINCT k), stddev_samp(v)",
                                     "count(DISTINCT k), sum(v::HUGEINT)",
                                     "count(DISTINCT k), sum(v::DOUBLE)",
                                     "count(DISTINCT k), avg(v::FLOAT)",
                                     "count(DISTINCT k), sum(v > 1)");
    CAPTURE(aggregates);
    CHECK(routings("SELECT " + aggregates + " FROM big") == std::vector{mode::gather});
  }

  SECTION("one process keeps its set of values")
  {
    auto p = f.lowered("SELECT count(DISTINCT k) FROM big");
    CHECK(find(*p, T::HASH_GROUP_BY) == nullptr);
  }
}

TEST_CASE("distribute_plan refuses what it cannot place", "[exchange][planner]")
{
  fixture f;
  // A refusal throws before the description check, so one worker is enough.
  auto const refused = [&](plan p) {
    workers c(2, f.gpu());
    try {
      sirius::planner::distribute_plan(p, c.all[0].service, f.gpu(), 7, c.lifecycle);
    } catch (sirius::not_implemented_exception const& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };

  SECTION("COUNT(DISTINCT) with grouping sets")
  {
    auto p = f.lowered("SELECT v, count(DISTINCT k) FROM big GROUP BY GROUPING SETS ((v), ())");
    CHECK_THAT(refused(std::move(p)),
               Catch::Matchers::ContainsSubstring("COUNT(DISTINCT) with grouping sets"));
  }

  SECTION("STDDEV_SAMP with grouping sets")
  {
    auto p = f.lowered("SELECT v, stddev_samp(k) FROM big GROUP BY GROUPING SETS ((v), ())");
    CHECK_THAT(refused(std::move(p)), Catch::Matchers::ContainsSubstring("with grouping sets"));
  }

  SECTION("a nested column crossing an exchange")
  {
    CHECK_THAT(refused(f.lowered("SELECT a.k, b.l FROM big a JOIN (SELECT v, list(k) AS l FROM "
                                 "big2 GROUP BY v) b ON a.k = b.v")),
               Catch::Matchers::ContainsSubstring("an exchange of a column"));
  }

  SECTION("an operator it has no placement for")
  {
    CHECK_THAT(refused(f.lowered("SELECT k FROM big EXCEPT ALL SELECT k FROM big2")),
               Catch::Matchers::ContainsSubstring("distributed execution does not support"));
  }
}

TEST_CASE("distribute_plan brings each window's groups together below its own exchange",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());

  SECTION("a window that hashes its groups")
  {
    auto const sql = GENERATE(as<std::string>{},
                              "SELECT k, rank() OVER (PARTITION BY v ORDER BY k) FROM big",
                              "SELECT k, sum(k) OVER (PARTITION BY v ORDER BY k "
                              "ROWS UNBOUNDED PRECEDING) FROM big");
    CAPTURE(sql);
    auto plans = plan_on_every_worker(f, sql, 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* window = find(*plans[0], T::WINDOW);
    REQUIRE(window);
    auto* partition = find(*window, T::PARTITION);
    REQUIRE(partition);
    auto const* sink = sink_below(*partition);
    REQUIRE(sink);
    CHECK(sink->spec().routing == exchange_spec::mode::hash);
    CHECK(sink->spec().key_columns ==
          window->Cast<sirius::op::sirius_physical_window>().partition_columns());
    // The window's exchange and the gather of the result.
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 2);
  }

  SECTION("a framed window, whose sort stays inside each worker in either boundary mode")
  {
    auto const full_key = GENERATE(true, false);
    CAPTURE(full_key);
    std::string const sql =
      "SELECT sum(k) OVER (PARTITION BY v ORDER BY k "
      "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM big";
    std::vector<plan> plans;
    for (worker_t r = 0; r < 2; ++r) {
      plans.push_back(f.lowered(sql, full_key));
    }
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* window = find(*plans[0], T::WINDOW);
    REQUIRE(window);
    auto* sample = find(*window, T::SORT_SAMPLE);
    REQUIRE(sample);
    CHECK(sample->Cast<sirius::op::sirius_physical_sort_sample>().boundary_key_count() ==
          (full_key ? 2U : 1U));
    // The window's exchange is below its ORDER_BY, and none is between its sort's stages.
    auto* order = find(*window, T::ORDER_BY);
    REQUIRE(order);
    auto const* sink = sink_below(*order);
    REQUIRE(sink);
    CHECK(sink->spec().routing == exchange_spec::mode::hash);
    CHECK(sink->spec().key_columns ==
          window->Cast<sirius::op::sirius_physical_window>().partition_columns());
    CHECK(find_all(*window, T::EXCHANGE_SINK).size() == 1);
  }

  SECTION("without a PARTITION BY the input is gathered, and the result already is on worker 0")
  {
    auto const sql = GENERATE(as<std::string>{},
                              "SELECT k, rank() OVER (ORDER BY k) FROM big",
                              "SELECT sum(k) OVER (ORDER BY k "
                              "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM big");
    CAPTURE(sql);
    auto plans = plan_on_every_worker(f, sql, 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    CHECK(plans[0]->type != T::EXCHANGE_SOURCE);
    auto* window = find(*plans[0], T::WINDOW);
    REQUIRE(window);
    auto const sinks = find_all(*window, T::EXCHANGE_SINK);
    REQUIRE(sinks.size() == 1);
    CHECK(sinks[0]->Cast<sirius::op::sirius_physical_exchange_sink>().spec().routing ==
          exchange_spec::mode::gather);
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 1);
  }

  SECTION("windows over different keys each get an exchange on their own")
  {
    auto plans = plan_on_every_worker(f,
                                      "SELECT rank() OVER (PARTITION BY v ORDER BY k), "
                                      "rank() OVER (PARTITION BY k ORDER BY v) FROM big",
                                      2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto const windows = find_all(*plans[0], T::WINDOW);
    REQUIRE(windows.size() == 2);
    std::vector<std::vector<int>> keys;
    for (auto* window : windows) {
      auto* partition = find(*window, T::PARTITION);
      REQUIRE(partition);
      auto const* sink = sink_below(*partition);
      REQUIRE(sink);
      CHECK(sink->spec().routing == exchange_spec::mode::hash);
      CHECK(sink->spec().key_columns ==
            window->Cast<sirius::op::sirius_physical_window>().partition_columns());
      keys.push_back(sink->spec().key_columns);
    }
    CHECK(keys[0] != keys[1]);
  }

  SECTION("an input already on worker 0 is not exchanged again")
  {
    auto plans = plan_on_every_worker(
      f, "SELECT s, rank() OVER (ORDER BY s) FROM (SELECT sum(k) AS s FROM big) t", 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    REQUIRE(find(*plans[0], T::WINDOW));
    // The aggregate's gather is the only exchange.
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 1);
  }
}

TEST_CASE("a worker whose rewrite fails aborts the query on every worker, and the next query plans",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  {
    // Worker 0 refuses its plan; worker 1 plans a supported one and waits for worker 0's
    // description.
    std::vector<plan> plans;
    plans.push_back(f.lowered("SELECT k FROM big EXCEPT ALL SELECT k FROM big2"));
    plans.push_back(f.lowered("SELECT k FROM big"));
    auto const start  = std::chrono::steady_clock::now();
    auto const errors = distribute(plans, c, f);
    // Not the all-gather of descriptions' own timeout, which is minutes.
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{60});
    CHECK_THAT(errors[0],
               Catch::Matchers::ContainsSubstring("distributed execution does not support"));
    CHECK_THAT(errors[1], Catch::Matchers::ContainsSubstring("failed on worker 0"));
    CHECK_THAT(errors[1],
               Catch::Matchers::ContainsSubstring("distributed execution does not support"));
  }
  // Both workers retired the query: their exchanges keep nothing of it, so a receiver attached now
  // is not failed, as one of a query that was only aborted would be.
  auto const late_stream = sirius::exchange::make_stream_id(7, 1000);
  for (worker_t r = 0; r < 2; ++r) {
    auto const late = std::make_shared<recording>();
    c.all[r].service->attach(late_stream, late);
    CHECK_FALSE(late->failed.load());
    c.all[r].service->detach(late_stream);
  }
  // The next query plans on both workers.
  auto plans = plan_on_every_worker(f, "SELECT k FROM big", 2);
  CHECK(distribute(plans, c, f, 8) == std::vector<std::string>(2));
}

TEST_CASE("distribute_plan leaves a UNION's arms where they are", "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());

  SECTION("arms spread across the workers: only the result is gathered")
  {
    auto plans =
      plan_on_every_worker(f, "SELECT k FROM big UNION ALL SELECT k FROM big2 WHERE v = 1", 2);
    for (auto const& error : distribute(plans, c, f)) {
      CHECK(error.empty());
    }
    CHECK(plans[0]->type == T::EXCHANGE_SOURCE);
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 1);
  }

  SECTION("every arm on worker 0: nothing more is exchanged")
  {
    auto plans =
      plan_on_every_worker(f, "SELECT sum(k) FROM big UNION ALL SELECT sum(k) FROM big2", 2);
    for (auto const& error : distribute(plans, c, f)) {
      CHECK(error.empty());
    }
    CHECK(plans[0]->type != T::EXCHANGE_SOURCE);
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 2);
  }

  SECTION("an arm on worker 0 beside a spread one: the result is spread")
  {
    auto plans =
      plan_on_every_worker(f, "SELECT sum(k) FROM big UNION ALL SELECT k FROM big2 WHERE v = 1", 2);
    for (auto const& error : distribute(plans, c, f)) {
      CHECK(error.empty());
    }
    CHECK(plans[0]->type == T::EXCHANGE_SOURCE);
    CHECK(find_all(*plans[0], T::EXCHANGE_SINK).size() == 2);
  }
}

TEST_CASE("distribute_plan exchanges a distinct UNION's rows above its arms", "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto plans = plan_on_every_worker(f, "SELECT k FROM big UNION SELECT k FROM big2", 2);
  REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
  auto* partition = find(*plans[0], T::PARTITION);
  REQUIRE(partition);
  auto const* sink = sink_below(*partition);
  REQUIRE(sink);
  CHECK(sink->spec().routing == exchange_spec::mode::hash);
  auto* arms = find(*partition, T::UNION);
  REQUIRE(arms);
  CHECK(find(*arms, T::EXCHANGE_SINK) == nullptr);
}

TEST_CASE("the workers build one worker's description, and compare it before any of them runs",
          "[exchange][planner]")
{
  fixture f;
  // Three workers: on two, a build as large as its probe is broadcast.
  workers c(3, f.gpu());
  auto const sql = "SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k";
  // One worker describes. Describing changes nothing: the plan has no exchange after it.
  auto described         = f.lowered(sql);
  auto const description = sirius::planner::describe_plan(described, 3);
  CHECK(find(*described, T::EXCHANGE_SINK) == nullptr);
  CHECK(description.fingerprint == sirius::planner::plan_fingerprint(*described));
  // Both sides of the join hashed, and the result gathered.
  REQUIRE(description.joins.size() == 1);
  CHECK_FALSE(description.joins[0].broadcast);
  CHECK(description.exchanges.size() == 3);
  // Its bytes are what a gateway carries to the other workers.
  auto const given = sirius::planner::decode(sirius::planner::encode(description));

  // Every worker builds it, and decides nothing.
  auto builders = plan_on_every_worker(f, sql, 3);
  REQUIRE(distribute(builders, c, f, 7, 0, nullptr, &given) == std::vector<std::string>(3));
  auto& built = builders[1];
  auto* join  = find(*built, T::HASH_JOIN);
  REQUIRE(join);
  auto [probe, build] = join_sides(*join);
  for (auto* side : {probe, build}) {
    REQUIRE(sink_below(*side));
    CHECK(sink_below(*side)->spec().routing == exchange_spec::mode::hash);
  }
  // And it is what the workers build when each decides for itself.
  auto plans = plan_on_every_worker(f, sql, 3);
  REQUIRE(distribute(plans, c, f, 8) == std::vector<std::string>(3));
  CHECK(sirius::planner::plan_fingerprint(*built) == sirius::planner::plan_fingerprint(*plans[1]));

  SECTION("a description of another plan is refused, and the plan is left alone")
  {
    auto other = f.lowered("SELECT k FROM big");
    CHECK_THROWS_WITH(sirius::planner::distribute_plan(
                        other, c.all[1].service, f.gpu(), 9, c.lifecycle, 0, {}, &given),
                      Catch::Matchers::ContainsSubstring("made for another plan"));
    CHECK(find(*other, T::EXCHANGE_SINK) == nullptr);
    // The workers that build the description wait for this worker in the comparison: the abort
    // tells them. It stays recorded on a worker that runs the query, so a receiver attached
    // after it arrived is failed at once.
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    for (worker_t const r : {worker_t{0}, worker_t{2}}) {
      auto told = false;
      for (std::uint64_t n = 1000; !told && std::chrono::steady_clock::now() < deadline; ++n) {
        auto const stream = sirius::exchange::make_stream_id(9, n);
        auto const late   = std::make_shared<recording>();
        c.all[r].service->attach(stream, late);
        told = late->failed.load();
        c.all[r].service->detach(stream);
        if (!told) { std::this_thread::sleep_for(std::chrono::milliseconds{10}); }
      }
      CHECK(told);
    }
  }

  SECTION("a description with a record too few is refused")
  {
    auto short_of_one = given;
    short_of_one.exchanges.pop_back();
    auto again = f.lowered(sql);
    CHECK_THROWS_AS(sirius::planner::distribute_plan(
                      again, c.all[1].service, f.gpu(), 10, c.lifecycle, 0, {}, &short_of_one),
                    sirius::invalid_input_exception);
  }

  SECTION("a description with a record too many is refused")
  {
    auto one_more = given;
    one_more.exchanges.push_back(one_more.exchanges.back());
    auto again = f.lowered(sql);
    CHECK_THROWS_WITH(sirius::planner::distribute_plan(
                        again, c.all[1].service, f.gpu(), 9, c.lifecycle, 0, {}, &one_more),
                      Catch::Matchers::ContainsSubstring("this worker's plan has no place for"));
  }

  SECTION("a description of this plan's operators that routes on another key is refused")
  {
    auto other_key = given;
    other_key.exchanges.at(0).spec.key_columns.at(0) += 1;
    auto again = f.lowered(sql);
    CHECK_THROWS_WITH(
      sirius::planner::distribute_plan(
        again, c.all[1].service, f.gpu(), 9, c.lifecycle, 0, {}, &other_key),
      Catch::Matchers::ContainsSubstring("exchange 0 of the plan's description is not the one"));
  }
}

TEST_CASE("the description check rejects incompatible worker payloads", "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto p                 = f.lowered("SELECT count(*) FROM big");
  auto const description = sirius::planner::describe_plan(p, 2);
  // Match the description hash: the overlong payload must be rejected despite a valid prefix.
  std::uint64_t hash = 14695981039346656037ULL;
  for (unsigned char byte : sirius::planner::encode(description)) {
    hash = (hash ^ byte) * 1099511628211ULL;
  }
  std::int64_t const values[]{static_cast<std::int64_t>(hash), 0, 0};
  using K   = cudf::type_id;
  using M   = cudf::mask_state;
  auto rows = 2;
  auto cols = 1;
  auto type = K::INT64;
  auto mask = M::UNALLOCATED;
  SECTION("overlong payload with the correct hash") { rows = 3; }
  SECTION("older worker with one INT64") { rows = 1; }
  SECTION("wrong number of columns") { cols = 2; }
  SECTION("wrong column type") { type = K::FLOAT64; }
  SECTION("null values") { mask = M::ALL_NULL; }
  SECTION("missing contribution") { rows = 0; }

  auto& gpu         = f.gpu();
  auto const stream = gpu.acquire_stream();
  std::shared_ptr<cucascade::data_batch> mine;
  if (rows != 0) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (int i = 0; i < cols; ++i) {
      auto col = cudf::make_numeric_column(
        cudf::data_type{type}, rows, mask, stream, gpu.get_default_allocator());
      REQUIRE(cudaMemcpyAsync(col->mutable_view().head(),
                              values,
                              rows * sizeof(values[0]),
                              cudaMemcpyHostToDevice,
                              stream.get()) == cudaSuccess);
      columns.push_back(std::move(col));
    }
    stream.sync();
    mine = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                   gpu,
                                   stream,
                                   sirius::telemetry::batch_telemetry_info{});
  }
  constexpr std::uint64_t query = 7;
  auto const id                 = sirius::exchange::make_stream_id(
    query, (std::uint64_t{1} << sirius::exchange::query_stream_bits) - 1);
  auto peer = std::async(std::launch::async, [&] {
    return sirius::exchange::all_gather(*c.all[1].service, id, mine, gpu, stream.get());
  });
  // The description protocol still has to match with the optimization off.
  CHECK_THROWS_WITH(
    sirius::planner::require_same_description(description, *c.all[0].service, gpu, query, false),
    Catch::Matchers::ContainsSubstring("incompatible plan description payload from worker 1"));
  CHECK(peer.get().at(0));
}

TEST_CASE("no worker has built a given description until every worker has", "[exchange][planner]")
{
  fixture f;
  workers c(3, f.gpu());
  auto const sql = "SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k";
  auto described = f.lowered(sql);
  auto const given =
    sirius::planner::decode(sirius::planner::encode(sirius::planner::describe_plan(described, 3)));
  auto plans = plan_on_every_worker(f, sql, 3);
  // Worker r builds @p description for @p query; what it threw, or nothing.
  auto const build = [&](worker_t r, std::uint64_t query, auto const& description) {
    return std::async(std::launch::async, [&, r, query] {
      try {
        sirius::planner::distribute_plan(
          plans[r], c.all[r].service, f.gpu(), query, c.lifecycle, 0, {}, &description);
      } catch (std::exception const& e) {
        return std::string{e.what()};
      }
      return std::string{};
    });
  };
  // Workers 0 and 1 have built the description. They do not return, so they do not run: worker
  // 2 has not built it yet.
  auto first  = build(0, 7, given);
  auto second = build(1, 7, given);
  CHECK(first.wait_for(std::chrono::milliseconds{300}) == std::future_status::timeout);
  CHECK(second.wait_for(std::chrono::milliseconds{300}) == std::future_status::timeout);

  SECTION("once the last worker has built it, every worker goes on")
  {
    CHECK(build(2, 7, given).get().empty());
    CHECK(first.get().empty());
    CHECK(second.get().empty());
  }

  SECTION("a worker that built another description fails the query on every worker")
  {
    // What one worker decides for two workers: the build is broadcast.
    auto for_two       = f.lowered(sql);
    auto const another = sirius::planner::describe_plan(for_two, 2);
    REQUIRE(another.joins.at(0).broadcast);
    for (auto const& error : {build(2, 7, another).get(), first.get(), second.get()}) {
      CHECK_THAT(error, Catch::Matchers::ContainsSubstring("planned this query differently"));
    }
  }

  SECTION("a cancel of the query ends the wait")
  {
    c.all[2].service->abort(7, "cancelled by the gateway");
    CHECK_THAT(first.get(), Catch::Matchers::ContainsSubstring("cancelled by the gateway"));
    CHECK_THAT(second.get(), Catch::Matchers::ContainsSubstring("cancelled by the gateway"));
  }

  // The next query plans on every worker.
  auto next = plan_on_every_worker(f, "SELECT k FROM big", 3);
  CHECK(distribute(next, c, f, 8) == std::vector<std::string>(3));
}

TEST_CASE("distribute_plan fails on every worker when the workers planned differently",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  std::vector<plan> plans;
  plans.push_back(f.lowered("SELECT k FROM big"));
  plans.push_back(f.lowered("SELECT k + 1 FROM big"));
  auto const errors = distribute(plans, c, f);
  for (auto const& error : errors) {
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("planned this query differently"));
  }
}

TEST_CASE("distribute_plan places a TPC-H Q18 shape whose IN-subquery sums are reused",
          "[exchange][planner]")
{
  fixture f;
  // The keys of `big` whose lines sum past 20, with the sum of their lines. The subquery aggregate
  // reuse reads `lines` once and joins `big` to the subquery's per-key sums.
  auto const sql = std::string(
    "SELECT o.v, sum(l.v) FROM big o, lines l WHERE o.k IN (SELECT k FROM lines GROUP BY k "
    "HAVING sum(v) > 20) AND o.k = l.k GROUP BY o.v");
  CHECK(find_all(*f.lowered(sql), T::GPU_SCAN).size() == 3);

  auto const reuses = [&] {
    return sirius::test::get_transparent_execution_stats(*f.con).subquery_aggregate_reuses;
  };
  workers c(2, f.gpu());
  auto const before = reuses();
  std::vector<plan> plans;
  for (worker_t r = 0; r < 2; ++r) {
    plans.push_back(f.lowered_after_rewrites(sql));
  }
  CHECK(reuses() - before == 2);
  REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
  for (auto& p : plans) {
    CHECK(find_all(*p, T::GPU_SCAN).size() == 2);
    auto const joins = find_all(*p, T::HASH_JOIN);
    REQUIRE(joins.size() == 1);
    CHECK(joins[0]->Cast<sirius::op::sirius_physical_hash_join>().join_type ==
          duckdb::JoinType::INNER);
    // The join is placed like any other: its build is broadcast or both sides are hashed.
    auto [probe, build] = join_sides(*joins[0]);
    REQUIRE(sink_below(*build));
    if (sink_below(*build)->spec().routing == exchange_spec::mode::hash) {
      CHECK(sink_below(*probe));
    }
  }
}

TEST_CASE("distribute_plan drops failing partial groups when the footers prove them whole",
          "[exchange][planner]")
{
  fixture f;
  // Four row groups. In `sorted` each holds its own key range; in `shuffled` every row group
  // spans almost all keys.
  f.add_table("sorted", "SELECT range AS k, range % 7 AS v FROM range(40000)", 10'240);
  f.add_table(
    "shuffled", "SELECT (range * 7919) % 40000 AS k, range % 7 AS v FROM range(40000)", 10'000);
  auto const having = [](std::string const& table) {
    return "SELECT k, count(*) FROM " + table + " GROUP BY k HAVING count(*) > 1";
  };
  auto const partial =
    [](sirius_physical_operator& root) -> sirius::op::sirius_physical_grouped_aggregate& {
    auto* grouped = find(root, T::HASH_GROUP_BY);
    REQUIRE(grouped);
    return grouped->Cast<sirius::op::sirius_physical_grouped_aggregate>();
  };

  SECTION("disjoint row-group key ranges: every worker's partial gets the HAVING")
  {
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("sorted"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    rmm::cuda_stream const consumer{rmm::cuda_stream::flags::non_blocking};
    std::vector<std::int64_t> const want{0, 10239, 10240, 20479, 20480, 30719, 30720, 39999};
    for (auto& p : plans) {
      auto const& groups = partial(*p).complete_groups;
      REQUIRE(groups);
      CHECK(groups->key == 0);
      auto const bounds = groups->row_group_bounds->view();
      REQUIRE(bounds.type().id() == cudf::type_id::INT64);
      REQUIRE(bounds.size() == static_cast<cudf::size_type>(want.size()));
      std::vector<std::int64_t> got(want.size());
      REQUIRE(cudaMemcpyAsync(got.data(),
                              bounds.data<std::int64_t>(),
                              got.size() * sizeof(got[0]),
                              cudaMemcpyDeviceToHost,
                              consumer.value()) == cudaSuccess);
      consumer.synchronize();
      CHECK(got == want);
    }
  }

  SECTION("workers that were given a description prove it too")
  {
    workers c(2, f.gpu());
    auto described         = f.lowered(having("sorted"));
    auto const description = sirius::planner::describe_plan(described, 2);
    auto plans             = plan_on_every_worker(f, having("sorted"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, &description, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK(partial(*p).complete_groups);
    }
  }

  SECTION("two splits of one file differ from two occurrences of the same file")
  {
    // With two occurrences each worker reads the whole file. Every key passes HAVING
    // globally, but the count on each worker is only one.
    bool const repeated = GENERATE(false, true);
    auto const path     = f.shared.path("sorted");
    auto const sql = having(repeated ? "read_parquet([" + path + ", " + path + "])" : "sorted");
    workers c(2, f.gpu());
    std::vector<plan> plans;
    std::vector<sirius::planner::plan_scans> scans(2);
    for (worker_t r = 0; r < 2; ++r) {
      fixture worker;
      REQUIRE_FALSE(
        worker.con->Query("SET sirius_exchange_worker = " + std::to_string(r))->HasError());
      REQUIRE_FALSE(
        worker.con->Query("SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'")->HasError());
      // Lower the real shard without connecting. The loopback services run the exchanges below.
      sirius::planner::plan_description description;
      plans.push_back(worker.lowered(sql, true, &description));
      REQUIRE(description.scans.size() == 1);
      REQUIRE(description.scans[0].files.size() == (repeated ? 2 : 1));
      scans[r].made = std::move(description.scans);
    }
    REQUIRE(distribute(plans, c, f, 7, 0, &scans, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK(static_cast<bool>(partial(*p).complete_groups) == !repeated);
    }
  }

  SECTION("a FIRST before an ordinary aggregate, which the partial carries last, proves nothing")
  {
    // The partial's columns are k, count(*), first(v): HAVING's count(*) is not where the
    // merge's output has it.
    bool const first_last = GENERATE(false, true);
    auto const aggregates = first_last ? "count(*), first(v)" : "first(v), count(*)";
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(
      f, std::string("SELECT k, ") + aggregates + " FROM sorted GROUP BY k HAVING count(*) > 1", 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK(static_cast<bool>(partial(*p).complete_groups) == first_last);
    }
  }

  SECTION("overlapping row-group key ranges prove nothing")
  {
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("shuffled"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("the local footer limit applies separately on each worker")
  {
    auto const limit = GENERATE(0, 1, -1);
    CAPTURE(limit);
    auto const limits = sirius::transparent::footer_read_limits{.remote = 0, .local = limit};
    auto const real   = f.footers();
    std::atomic<int> opened{0};
    auto const read = [&](auto const& file, auto const* planned) {
      ++opened;
      return real(file, planned);
    };
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("sorted"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, read, {}, limits) ==
            std::vector<std::string>(2));
    CHECK(opened.load() == (limit == 0 ? 0 : 2));
    for (auto& p : plans) {
      CHECK(static_cast<bool>(partial(*p).complete_groups) == (limit != 0));
    }
  }

  SECTION("a worker whose shard a pin could serve proves nothing, so no worker does")
  {
    // A pin is a snapshot: the rows it serves can predate the footer. Here the first worker to
    // ask is told it has one, so it opens no footer and the other worker's proof fails too.
    bool const both = GENERATE(true, false);
    CAPTURE(both);
    std::atomic<int> asked{0};
    sirius::planner::complete_group_guards const guards{
      .pinned = [&](std::span<std::string const>) { return asked++ == 0 || both; }};
    auto const real = f.footers();
    std::atomic<int> opened{0};
    auto const read = [&](auto const& file, auto const* planned) {
      ++opened;
      return real(file, planned);
    };
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("sorted"), 2);
    REQUIRE(distribute(plans,
                       c,
                       f,
                       7,
                       0,
                       nullptr,
                       nullptr,
                       read,
                       {},
                       sirius::planner::complete_group_footer_limits,
                       guards) == std::vector<std::string>(2));
    CHECK(asked.load() == 2);
    CHECK(opened.load() == (both ? 0 : 1));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("a cancelled query schedules no more footer reads")
  {
    // 64 files with disjoint keys, so only the cancellation stops the reads. The fixture does not
    // shard, so each worker reads all 64, with 16 readers. The query is cancelled once three
    // footers were opened anywhere.
    std::string paths;
    for (int i = 0; i < 64; ++i) {
      auto const name = "cancel" + std::to_string(i);
      f.add_table(name, "SELECT range + " + std::to_string(i * 100) + " AS k FROM range(100)", 50);
      paths += (i == 0 ? "[" : ", ") + f.shared.path(name);
    }
    paths += "]";
    auto const real = f.footers();
    std::atomic<int> opened{0};
    auto const read = [&](auto const& file, auto const* planned) {
      ++opened;
      return real(file, planned);
    };
    bool const cancel = GENERATE(true, false);
    CAPTURE(cancel);
    sirius::planner::complete_group_guards const guards{
      .interrupted = [&] { return cancel && opened.load() >= 3; }};
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("read_parquet(" + paths + ")"), 2);
    REQUIRE(distribute(plans,
                       c,
                       f,
                       7,
                       0,
                       nullptr,
                       nullptr,
                       read,
                       {},
                       sirius::planner::complete_group_footer_limits,
                       guards) == std::vector<std::string>(2));
    // Cancelled, at most one read per reader of the two workers: those already scheduled.
    if (cancel) {
      CHECK(opened.load() <= 32);
    } else {
      CHECK(opened.load() == 128);
    }
    for (auto& p : plans) {
      CHECK(static_cast<bool>(partial(*p).complete_groups) == !cancel);
    }
  }

  SECTION("workers whose bound HAVINGs differ prove nothing")
  {
    // The descriptions match: they leave out expressions, such as a constant folded per worker.
    bool const differ = GENERATE(true, false);
    CAPTURE(differ);
    workers c(2, f.gpu());
    std::vector<plan> plans;
    plans.push_back(f.lowered(having("sorted")));
    plans.push_back(f.lowered(
      differ ? "SELECT k, count(*) FROM sorted GROUP BY k HAVING count(*) > 2" : having("sorted")));
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK(static_cast<bool>(partial(*p).complete_groups) == !differ);
    }
  }

  SECTION("a failed proof stops scheduling footers on both workers")
  {
    std::string const reason = GENERATE("missing", "row groups overlap", "files overlap");
    CAPTURE(reason);
    auto const path   = f.shared.path(reason == "row groups overlap" ? "shuffled" : "sorted");
    std::string paths = "[" + path;
    for (int i = 1; i < 24; ++i) {
      paths += ", " + path;
    }
    paths += "]";
    auto const real = f.footers();
    std::atomic<int> opened{0};
    auto const read = [&](auto const& file, auto const* planned) {
      ++opened;
      return reason == "missing" ? nullptr : real(file, planned);
    };
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("read_parquet(" + paths + ")"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, read) == std::vector<std::string>(2));
    CHECK(opened.load() > 0);
    // At most 16 issued reads per worker, plus one successful footer before a file overlap.
    CHECK(opened.load() <= 2 * (reason == "files overlap" ? 17 : 16));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("footer bounds count only in an order the footer names, and only for a signed column")
  {
    // A footer may give min_value/max_value without column_orders, and the format leaves them
    // undefined then. Here they are forged disjoint on `shuffled`, whose row groups all span almost
    // every key. An unsigned key orders its bounds differently: `sorted`'s real bounds under a
    // UINT_64 annotation prove nothing either.
    bool const unordered = GENERATE(true, false);
    auto const real      = f.footers();
    auto const forged    = [&](std::string const& path,
                            sirius::io::scoped_object_store_configs::snapshot const* planned) {
      auto copy = std::make_shared<cudf::io::parquet::FileMetaData>(*real(path, planned));
      if (unordered) {
        copy->column_orders.reset();
        std::int64_t next = 0;
        for (auto& row_group : copy->row_groups) {
          for (auto& chunk : row_group.columns) {
            auto& stats      = chunk.meta_data.statistics;
            auto const bound = [&](std::int64_t value) {
              std::vector<std::uint8_t> bytes(sizeof(value));
              std::memcpy(bytes.data(), &value, sizeof(value));
              return bytes;
            };
            stats.min_value          = bound(next);
            stats.max_value          = bound(next + 1);
            stats.is_min_value_exact = true;
            stats.is_max_value_exact = true;
          }
          next += 10;
        }
      } else {
        for (auto& element : copy->schema) {
          if (element.name != "k") { continue; }
          element.logical_type.reset();
          element.converted_type = cudf::io::parquet::ConvertedType::UINT_64;
        }
      }
      return std::shared_ptr<cudf::io::parquet::FileMetaData const>(std::move(copy));
    };
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having(unordered ? "shuffled" : "sorted"), 2);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, forged) == std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("a worker that finds no key alone still takes part, and nothing is proven")
  {
    // Physical types come from a worker's own GPU pins, which no other worker sees. Worker 1's
    // partial has them, so it finds no key alone; worker 0 must not wait for it in the gather.
    workers c(2, f.gpu());
    auto plans     = plan_on_every_worker(f, having("sorted"), 2);
    auto& narrowed = *find(*plans[1], T::HASH_GROUP_BY);
    narrowed.set_physical_types(
      std::vector<cudf::data_type>(narrowed.types.size(), cudf::data_type{cudf::type_id::INT64}));
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("a key the scan reads from another file column than the one of its name proves nothing")
  {
    // DuckDB's `schema` option names a file's columns by field id. Here the scan calls the file's
    // first column `k` and its second `payload`, while the file calls them `payload` and `k`, and
    // the file's own `k` is 0 in every row. Unprojected, the scan reads by position, so its `k` is
    // the file's `payload`, whose row groups the statistics of the file's `k` say nothing about.
    f.add_table("renamed",
                "SELECT range::INTEGER AS payload, 0::INTEGER AS k FROM range(40000) ORDER BY 1",
                10'000,
                ", FIELD_IDS {payload: 10, k: 11}");
    auto const renamed = "read_parquet(" + f.shared.path("renamed") +
                         ", schema = MAP {10: {name: 'k', type: 'INTEGER', default_value: NULL}, "
                         "11: {name: 'payload', type: 'INTEGER', default_value: NULL}})";
    workers c(2, f.gpu());
    REQUIRE_FALSE(f.con->Query("SET disabled_optimizers = 'unused_columns'")->HasError());
    auto plans = plan_on_every_worker(f, having(renamed), 2);
    REQUIRE_FALSE(f.con->Query("RESET disabled_optimizers")->HasError());
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
            std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("one worker without a footer reader keeps every worker out of the proof")
  {
    // Worker 1 has enable_complete_group_having off. Worker 0 must not wait for it in the
    // all-gather of key ranges.
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("sorted"), 2);
    std::vector<std::string> errors(2);
    std::vector<std::thread> threads;
    for (worker_t r = 0; r < 2; ++r) {
      threads.emplace_back([&, r] {
        try {
          sirius::planner::distribute_plan(
            plans[r],
            c.all[r].service,
            f.gpu(),
            7,
            c.lifecycle,
            0,
            nullptr,
            nullptr,
            r == 0 ? f.footers() : sirius::planner::parquet_footer_reader{});
        } catch (std::exception const& e) {
          errors[r] = e.what();
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    REQUIRE(errors == std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK_FALSE(partial(*p).complete_groups);
    }
  }

  SECTION("without a footer reader nothing is pushed")
  {
    workers c(2, f.gpu());
    auto plans = plan_on_every_worker(f, having("sorted"), 2);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    CHECK_FALSE(partial(*plans[0]).complete_groups);
  }
}

TEST_CASE("distribute_plan uses footer bounds for HAVING only on a stored file_row_number",
          "[exchange][planner]")
{
  fixture f;
  // The legacy option puts generated row numbers in the stored column's schema position.
  // The two [99, 99] ranges meet only at their ends, but neither bounds those row numbers.
  bool const generated = GENERATE(false, true);
  f.add_table("ordinals",
              "SELECT range::INTEGER AS x, 99::BIGINT AS file_row_number FROM range(3)",
              10'000,
              ", FIELD_IDS {x: 10, file_row_number: 11}");
  auto const path = f.shared.path("ordinals");
  auto const options =
    generated ? ", schema = MAP {10: {name: 'x', type: 'INTEGER', default_value: NULL}}, "
                "file_row_number = true"
              : "";
  auto const sql = "SELECT file_row_number, count(*) FROM read_parquet([" + path + ", " + path +
                   "]" + options +
                   ", hive_partitioning = false) "
                   "GROUP BY file_row_number HAVING count(*) > 1";
  workers c(2, f.gpu());
  auto plans = plan_on_every_worker(f, sql, 2);
  REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, f.footers()) ==
          std::vector<std::string>(2));
  for (auto& p : plans) {
    auto* grouped = find(*p, T::HASH_GROUP_BY);
    REQUIRE(grouped);
    auto const& partial = grouped->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    CHECK(static_cast<bool>(partial.complete_groups) == !generated);
  }
}

TEST_CASE("distribute_plan fails on every worker when a worker sees a file of another size",
          "[exchange][planner]")
{
  fixture f;
  workers c(2, f.gpu());
  auto plans = plan_on_every_worker(f, "SELECT k FROM big", 2);
  // No description is given: each worker's own record of the scan is part of what they compare.
  std::vector<std::string> const files{"/t/a", "/t/b"};
  std::vector<sirius::planner::plan_scans> scans(2);
  scans[0].made     = {sirius::planner::build_shards(files, {{4}, {8}}, 2)};
  scans[1].made     = {sirius::planner::build_shards(files, {{4}, {9}}, 2)};
  auto const errors = distribute(plans, c, f, 7, 0, &scans);
  for (auto const& error : errors) {
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("planned this query differently"));
  }
}

TEST_CASE("distribute_plan reads the footers of a hashed join's probe scan before it runs",
          "[exchange][planner]")
{
  fixture f;
  // On 3 workers this join is hashed, as in "builds as large as their probe are hashed"; a
  // broadcast join's probe stays where it is and is not read.
  workers c(3, f.gpu());
  auto plans = plan_on_every_worker(f, "SELECT b.v, c.v FROM big b JOIN big2 c ON b.k = c.k", 3);
  auto const files_below = [](sirius_physical_operator& partition) {
    auto* scan = find(partition, T::GPU_SCAN);
    REQUIRE(scan);
    auto const* info = dynamic_cast<sirius::op::scan::parquet_ingestible_table_info const*>(
      &scan->Cast<sirius::op::scan::sirius_gpu_scan_operator>().get_ingestible().table_info());
    REQUIRE(info);
    return info->resolved_file_paths;
  };
  auto* join = find(*plans[0], T::HASH_JOIN);
  REQUIRE(join);
  auto [probe, build]    = join_sides(*join);
  auto const probe_files = files_below(*probe);
  auto const build_files = files_below(*build);
  REQUIRE_FALSE(probe_files.empty());

  std::mutex mutex;
  std::map<std::string, int> reads;
  auto const read = f.footers();
  sirius::planner::parquet_footer_reader const prefetch =
    [&](std::string const& file, sirius::io::scoped_object_store_configs::snapshot const* planned) {
      {
        std::lock_guard lock(mutex);
        ++reads[file];
      }
      return read(file, planned);
    };
  REQUIRE(distribute(plans, c, f, 7, 0, nullptr, nullptr, {}, prefetch) ==
          std::vector<std::string>(3));
  REQUIRE(sink_below(*probe));
  REQUIRE(sink_below(*probe)->spec().routing == exchange_spec::mode::hash);
  // Once on each worker, before the query runs; the build side is not read.
  for (auto const& file : probe_files) {
    CHECK(reads[file] == 3);
  }
  for (auto const& file : build_files) {
    CHECK(reads[file] == 0);
  }
}
