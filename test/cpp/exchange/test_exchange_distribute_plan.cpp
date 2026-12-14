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
#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "op/sirius_physical_discard_sink.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "operator/sort_range_test_utils.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/key_range_split.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <cuda_runtime.h>

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <utils/parquet_fixture_utils.hpp>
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
#include <memory>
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

  plan lowered(duckdb::unique_ptr<duckdb::LogicalOperator> logical,
               std::function<void(sirius_physical_operator&)> before_lowering = {})
  {
    logical->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*logical);
    auto p = create_plan(*logical);
    if (before_lowering) { before_lowering(*p); }
    insert_gpu_pipeline_operators(p);
    return p;
  }
};

/// Tables `big` and `big2` (100,000 rows each), `huge` (1,000,000) and `small` (10 rows), with
/// columns k and v, and `lines`, 100,000 rows over 20,000 keys, as Parquet files behind views of
/// one Sirius database. And, for planning from the Parquet footers, in row groups of 20,000 rows:
/// `ka`, k ascending 0 to 199,999; `kt`, k ascending over the same keys, three rows each, so a
/// key's rows can straddle row groups; `kn`, as `ka` with every tenth k NULL; `ku`, 100,000 of
/// `ka`'s keys in no order; `kw`, each of `ka`'s keys twice in no order; and `kd`, 1,000 rows of an
/// integer, two decimals, a date and a double.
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
      auto lines =
        gen.Query("COPY (SELECT range % 20000 AS k, range % 7 AS v FROM range(100000)) TO " +
                  path("lines") + " (FORMAT PARQUET)");
      REQUIRE_FALSE(lines->HasError());
      for (auto const& [name, select] : std::vector<std::pair<std::string, std::string>>{
             {"ka", "SELECT range AS k, range % 7 AS v FROM range(200000)"},
             {"kt", "SELECT range // 3 AS k, range % 7 AS v FROM range(600000)"},
             {"kn",
              "SELECT CASE WHEN range % 10 = 0 THEN NULL ELSE range END AS k, range % 7 AS v "
              "FROM range(200000)"},
             {"ku", "SELECT (range * 7919) % 200000 AS k, range % 7 AS v FROM range(100000)"},
             {"kw", "SELECT (range * 7919) % 200000 AS k, range % 7 AS v FROM range(400000)"},
             {"kd",
              "SELECT range AS k, (range - 100)::DECIMAL(15, 2) AS d, range::DECIMAL(38, 3) AS w, "
              "DATE '1970-01-01' + range::INTEGER AS t, range::DOUBLE AS f FROM range(1000)"}}) {
        auto r = gen.Query("COPY (" + select + ") TO " + path(name) +
                           " (FORMAT PARQUET, ROW_GROUP_SIZE 20000)");
        REQUIRE_FALSE(r->HasError());
      }
      // kh: a Hive partition v=200 whose file also stores a column v, of 1.
      std::filesystem::create_directories(scratch.path() / "kh" / "v=200");
      REQUIRE_FALSE(gen
                      .Query("COPY (SELECT range AS k, 1::BIGINT AS v FROM range(1000)) TO " +
                             sirius::test::sql_literal(
                               (scratch.path() / "kh" / "v=200" / "f.parquet").string()) +
                             " (FORMAT PARQUET)")
                      ->HasError());
      // khd: a DECIMAL(18,0) Hive partition v=5e16 whose file stores v = 1, whose SUM overflows
      // 64 bits unless it widens.
      std::filesystem::create_directories(scratch.path() / "khd" / "v=50000000000000000");
      REQUIRE_FALSE(
        gen
          .Query("COPY (SELECT range AS id, 1::DECIMAL(18,0) AS v FROM range(1000)) TO " +
                 sirius::test::sql_literal(
                   (scratch.path() / "khd" / "v=50000000000000000" / "rows.parquet").string()) +
                 " (FORMAT PARQUET)")
          ->HasError());
      // kx: ascending keys, BIGINT in its first file and UINTEGER past 2^31 in its second, which
      // the scan reads as BIGINT.
      std::filesystem::create_directories(scratch.path() / "kx");
      for (auto const& [part, select] : std::vector<std::pair<std::string, std::string>>{
             {"0", "SELECT range AS k, range % 7 AS v FROM range(10000)"},
             {"1",
              "SELECT (range + 3000000000)::UINTEGER AS k, range % 7 AS v FROM range(10000)"}}) {
        REQUIRE_FALSE(gen
                        .Query("COPY (" + select + ") TO " +
                               sirius::test::sql_literal(
                                 (scratch.path() / "kx" / ("part." + part + ".parquet")).string()) +
                               " (FORMAT PARQUET)")
                        ->HasError());
      }
      std::filesystem::create_directories(scratch.path() / "kf");
      for (int part : {0, 1, 2, 10}) {
        auto const file = scratch.path() / "kf" / ("part." + std::to_string(part) + ".parquet");
        auto r          = gen.Query("COPY (SELECT range + " + std::to_string(part * 10'000) +
                           " AS k, range % 7 AS v FROM range(10000)) TO " +
                           sirius::test::sql_literal(file.string()) +
                           " (FORMAT PARQUET, ROW_GROUP_SIZE 2000)");
        REQUIRE_FALSE(r->HasError());
      }
    }
    env      = std::make_unique<sirius::test::shared_test_env>(config);
    auto con = env->make_connection();
    for (auto const* name :
         {"big", "big2", "huge", "small", "lines", "ka", "kt", "kn", "ku", "kw", "kd"}) {
      REQUIRE_FALSE(con
                      .Query(std::string{"CREATE VIEW "} + name +
                             " AS SELECT * FROM read_parquet(" + path(name) + ")")
                      ->HasError());
    }
    REQUIRE_FALSE(
      con
        .Query("CREATE VIEW kf AS SELECT * FROM read_parquet(" +
               sirius::test::sql_literal((scratch.path() / "kf" / "*.parquet").string()) + ")")
        ->HasError());
    REQUIRE_FALSE(
      con
        .Query("CREATE VIEW kfu AS SELECT * FROM read_parquet(" +
               sirius::test::sql_literal((scratch.path() / "kf" / "*.parquet").string()) +
               ", union_by_name = true)")
        ->HasError());
    REQUIRE_FALSE(
      con
        .Query("CREATE VIEW kh AS SELECT * FROM read_parquet(" +
               sirius::test::sql_literal((scratch.path() / "kh" / "*" / "*.parquet").string()) +
               ", hive_partitioning = true, hive_types = {'v': BIGINT})")
        ->HasError());
    REQUIRE_FALSE(
      con
        .Query("CREATE VIEW khd AS SELECT * FROM read_parquet(" +
               sirius::test::sql_literal((scratch.path() / "khd" / "*" / "*.parquet").string()) +
               ", hive_partitioning = true, hive_types = {'v': 'DECIMAL(18,0)'})")
        ->HasError());
    REQUIRE_FALSE(
      con
        .Query("CREATE VIEW kx AS SELECT * FROM read_parquet(" +
               sirius::test::sql_literal((scratch.path() / "kx" / "*.parquet").string()) + ")")
        ->HasError());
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
               std::function<void(sirius_physical_operator&)> before_lowering = {},
               bool allow_full_key_window_cuts                                = true)
  {
    REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
    physical_planner planner(*con->context);
    planner.allow_full_key_window_cuts = allow_full_key_window_cuts;
    auto p = planner.lowered(con->ExtractPlan(sql), std::move(before_lowering));
    REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
    return p;
  }

  /// The one-process plan of @p sql that GPU execution runs: the copy of DuckDB's plan that
  /// `sirius_optimizer_hook` captures after Sirius's logical rewrites, such as the subquery
  /// aggregate reuse.
  plan lowered_after_rewrites(std::string const& sql)
  {
    REQUIRE_FALSE(con->Query("SET gpu_execution = true")->HasError());
    REQUIRE_FALSE(con->Query("BEGIN TRANSACTION READ ONLY")->HasError());
    // Planning runs the hook, which keeps its copy in the connection's state.
    std::ignore      = con->ExtractPlan(sql);
    auto const state = duckdb::get_sirius_connection_state(*con->context);
    REQUIRE(state);
    auto captured = state->take_captured_plan_if_current();
    REQUIRE(captured);
    physical_planner planner(*con->context);
    auto p = planner.lowered(std::move(captured));
    REQUIRE_FALSE(con->Query("ROLLBACK")->HasError());
    REQUIRE_FALSE(con->Query("SET gpu_execution = false")->HasError());
    return p;
  }

  /// lowered(), with worker @p worker of @p world's key-range splits planned before lowering.
  plan lowered_split(std::string const& sql,
                     worker_t worker,
                     worker_t world,
                     std::vector<std::shared_ptr<sirius::planner::key_range_split const>>& splits)
  {
    auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    return lowered(sql, [&](sirius_physical_operator& root) {
      splits = sirius::planner::plan_key_range_splits(
        root, worker, world, sirius::planner::parquet_scan_sources(ctx->get_scan_manager()));
    });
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

using split_list = std::vector<std::shared_ptr<sirius::planner::key_range_split const>>;

/// Rewrites plans[r] as worker r of @p c, each on its own thread; returns each worker's error. The
/// plans hold the workers' services: declare @p c before them, so it outlives them. @p scans, if
/// given, holds each worker's records of its plan's scans. With @p given every worker builds that
/// description, as the workers of a gateway do.
std::vector<std::string> distribute(std::vector<plan>& plans,
                                    workers& c,
                                    fixture& f,
                                    std::uint64_t query                             = 7,
                                    std::uint64_t sort_sample_bytes                 = 0,
                                    std::vector<sirius::planner::plan_scans>* scans = nullptr,
                                    sirius::planner::plan_description const* given  = nullptr)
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
                                         given);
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

  SECTION("a nested column crossing an exchange")
  {
    // An ungrouped COUNT(DISTINCT)'s partial is a LIST; a grouped STDDEV_SAMP's a STRUCT.
    auto const sql = GENERATE(as<std::string>{},
                              "SELECT count(DISTINCT k) FROM big",
                              "SELECT v, stddev_samp(k) FROM big GROUP BY v");
    CHECK_THAT(refused(f.lowered(sql)),
               Catch::Matchers::ContainsSubstring("an exchange of a column"));
  }

  SECTION("an operator it has no placement for")
  {
    CHECK_THAT(refused(f.lowered("SELECT k FROM big UNION SELECT k FROM big2")),
               Catch::Matchers::ContainsSubstring("distributed execution does not support"));
  }

  SECTION("a framed window is refused before its sort in either boundary mode")
  {
    // Full-key cuts can split equal keys. Only the partition-key mode keeps them together.
    // Neither sort should reach the distributed boundary hook.
    auto const full_key = GENERATE(true, false);
    CAPTURE(full_key);
    std::string const sql =
      "SELECT sum(k) OVER (PARTITION BY v ORDER BY k "
      "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM big";
    auto p       = f.lowered(sql, {}, full_key);
    auto* window = find(*p, T::WINDOW);
    REQUIRE(window);
    auto* merge = find(*window, T::MERGE_SORT);
    REQUIRE(merge);
    auto* sample = find(*merge, T::SORT_SAMPLE);
    REQUIRE(sample);
    auto const& sort_sample = sample->Cast<sirius::op::sirius_physical_sort_sample>();
    using sirius::op::split_equal_keys;
    CHECK(sort_sample.split_equal_keys() ==
          (full_key ? split_equal_keys::yes : split_equal_keys::no));
    CHECK(sort_sample.boundary_key_count() == (full_key ? 2U : 1U));
    CHECK_THAT(refused(std::move(p)),
               Catch::Matchers::ContainsSubstring("distributed execution does not support WINDOW"));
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
    plans.push_back(f.lowered("SELECT k FROM big UNION SELECT k FROM big2"));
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

namespace {

/// Every worker's plan of @p sql, each with its key-range splits planned before lowering.
std::vector<plan> plan_split_on_every_worker(fixture& f,
                                             std::string const& sql,
                                             worker_t world,
                                             std::vector<split_list>& splits)
{
  splits.assign(world, {});
  std::vector<plan> plans;
  for (worker_t r = 0; r < world; ++r) {
    plans.push_back(f.lowered_split(sql, r, world, splits[r]));
  }
  return plans;
}

/// The FILTERs directly above a GPU_SCAN in @p node: a key-range split's, when the SQL filters
/// nothing.
int filters_above_scans(sirius_physical_operator& node)
{
  int n = node.type == T::FILTER && node.children.at(0)->type == T::GPU_SCAN ? 1 : 0;
  for (auto& child : node.children) {
    n += filters_above_scans(*child);
  }
  return n;
}

/// The FILTERs directly above a DYNAMIC_FILTER in @p node.
int filters_above_dynamic_filters(sirius_physical_operator& node)
{
  int n = node.type == T::FILTER && node.children.at(0)->type == T::DYNAMIC_FILTER ? 1 : 0;
  for (auto& child : node.children) {
    n += filters_above_dynamic_filters(*child);
  }
  return n;
}

/// Counts the DYNAMIC_FILTERs over a GPU_SCAN in @p node: directly, and with a FILTER between.
std::pair<int, int> dynamic_filters_over_scans(sirius_physical_operator& node)
{
  std::pair<int, int> n{0, 0};
  if (node.type == T::DYNAMIC_FILTER) {
    auto const& child = *node.children.at(0);
    if (child.type == T::GPU_SCAN) { ++n.first; }
    if (child.type == T::FILTER && child.children.at(0)->type == T::GPU_SCAN) { ++n.second; }
  }
  for (auto& child : node.children) {
    auto const [direct, filtered] = dynamic_filters_over_scans(*child);
    n.first += direct;
    n.second += filtered;
  }
  return n;
}

std::size_t row_groups_read(sirius::planner::key_range_split const& split)
{
  std::size_t n = 0;
  for (auto const& [file, ranges] : split.share()) {
    n += ranges.size();
  }
  return n;
}

using key_order_list = std::vector<std::shared_ptr<sirius::planner::scan_key_order const>>;

void collect_key_orders(sirius_physical_operator& node, key_order_list& out)
{
  if (node.type == T::TABLE_SCAN) {
    out.push_back(node.Cast<sirius::op::sirius_physical_table_scan>().key_order);
  }
  for (auto& child : node.children) {
    collect_key_orders(*child, out);
  }
}

/// Each scan's key order in @p sql's plan, as worker @p worker of @p world plans it.
key_order_list key_orders_of(fixture& f,
                             std::string const& sql,
                             worker_t worker                                          = 0,
                             worker_t world                                           = 1,
                             std::function<bool(std::span<std::string const>)> pinned = {})
{
  key_order_list out;
  auto ctx = f.con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  f.lowered(sql, [&](sirius_physical_operator& root) {
    auto sources = sirius::planner::parquet_scan_sources(ctx->get_scan_manager());
    if (pinned) { sources.pinned = std::move(pinned); }
    sirius::planner::plan_key_range_splits(root, worker, world, sources);
    sirius::planner::plan_scan_key_orders(root, sources);
    collect_key_orders(root, out);
  });
  return out;
}

/// Each scan's column bounds in @p sql's plan.
std::vector<std::shared_ptr<sirius::planner::scan_column_bounds const>> column_bounds_of(
  fixture& f, std::string const& sql, worker_t worker = 0, worker_t world = 1)
{
  std::vector<std::shared_ptr<sirius::planner::scan_column_bounds const>> out;
  auto ctx = f.con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  f.lowered(sql, [&](sirius_physical_operator& root) {
    auto const sources = sirius::planner::parquet_scan_sources(ctx->get_scan_manager());
    sirius::planner::plan_key_range_splits(root, worker, world, sources);
    sirius::planner::plan_scan_column_bounds(root, sources);
    auto const visit = [&](auto const& self, sirius_physical_operator& node) -> void {
      if (node.type == T::TABLE_SCAN) {
        out.push_back(node.Cast<sirius::op::sirius_physical_table_scan>().column_bounds);
      }
      for (auto& child : node.children) {
        self(self, *child);
      }
    };
    visit(visit, root);
  });
  return out;
}

}  // namespace

TEST_CASE("Parquet scans bound their integer, decimal and date columns by the footers",
          "[exchange][planner][batch_properties]")
{
  fixture f;
  using sirius::data::value_bounds;

  SECTION("each kind of column, decimals unscaled")
  {
    auto const bounds = column_bounds_of(f, "SELECT k, d, w, t, f FROM kd");
    REQUIRE(bounds.size() == 1);
    REQUIRE(bounds.front());
    auto const& b = *bounds.front();
    REQUIRE(b.columns.size() == 5);
    CHECK(b.columns[0] == value_bounds{0, 999});
    CHECK(b.columns[1] == value_bounds{-10'000, 89'900});
    CHECK(b.scales[1] == -2);
    CHECK(b.columns[2] == value_bounds{0, 999'000});
    CHECK(b.scales[2] == -3);
    CHECK(b.columns[3] == value_bounds{0, 999});
    CHECK_FALSE(b.scales[3]);
    CHECK_FALSE(b.columns[4]);
  }

  SECTION("a scan of several files, over all of them")
  {
    auto const bounds = column_bounds_of(f, "SELECT k, v FROM kf");
    REQUIRE(bounds.size() == 1);
    REQUIRE(bounds.front());
    CHECK(bounds.front()->columns.at(0) == value_bounds{0, 109'999});
    CHECK(bounds.front()->columns.at(1) == value_bounds{0, 6});
  }

  SECTION("a column with NULLs, by its values")
  {
    auto const bounds = column_bounds_of(f, "SELECT k FROM kn");
    REQUIRE(bounds.size() == 1);
    REQUIRE(bounds.front());
    CHECK(bounds.front()->columns.at(0) == value_bounds{1, 199'999});
  }

  SECTION("not a Hive partition column, which the files' column of its name does not hold")
  {
    auto const bounds = column_bounds_of(f, "SELECT k, v FROM kh");
    REQUIRE(bounds.size() == 1);
    REQUIRE(bounds.front());
    CHECK(bounds.front()->columns.at(0) == value_bounds{0, 999});
    CHECK_FALSE(bounds.front()->columns.at(1));
    // A DECIMAL partition of 5e16 over files storing 1: a bound of [1, 1] would keep its SUM in
    // 64 bits.
    auto const decimal = column_bounds_of(f, "SELECT id, v FROM khd");
    REQUIRE(decimal.size() == 1);
    REQUIRE(decimal.front());
    CHECK(decimal.front()->columns.at(0) == value_bounds{0, 999});
    CHECK_FALSE(decimal.front()->columns.at(1));
  }

  SECTION("not a scan that merges or remaps the files' columns")
  {
    auto const bounds = column_bounds_of(f, "SELECT k, v FROM kfu");
    REQUIRE(bounds.size() == 1);
    CHECK_FALSE(bounds.front());
  }

  SECTION("a split scan, by the row groups of its share")
  {
    auto const sql    = "SELECT k, count(*) FROM kt GROUP BY k";
    auto const first  = column_bounds_of(f, sql, 0, 2);
    auto const second = column_bounds_of(f, sql, 1, 2);
    REQUIRE(first.size() == 1);
    REQUIRE(second.size() == 1);
    REQUIRE(first.front());
    REQUIRE(second.front());
    auto const a = first.front()->columns.at(0);
    auto const b = second.front()->columns.at(0);
    REQUIRE(a);
    REQUIRE(b);
    CHECK(a->min == 0);
    CHECK(a->max < 199'999);
    CHECK(b->min > 0);
    CHECK(b->max == 199'999);
    // A row group straddling the boundary is in both shares.
    CHECK(b->min <= a->max + 1);
  }
}

namespace {

namespace pq = cudf::io::parquet;

std::vector<std::uint8_t> int64_bytes(std::int64_t v)
{
  std::vector<std::uint8_t> out(sizeof(v));
  std::memcpy(out.data(), &v, sizeof(v));
  return out;
}

/// A footer of one INT64 leaf `k`, a row group of ten rows per statistics in @p row_groups.
pq::FileMetaData footer_of(std::vector<pq::Statistics> const& row_groups,
                           bool type_ordered,
                           pq::SchemaElement leaf = {})
{
  pq::FileMetaData m;
  pq::SchemaElement root;
  root.name         = "schema";
  root.num_children = 1;
  leaf.name         = "k";
  leaf.type         = pq::Type::INT64;
  m.schema          = {root, leaf};
  for (auto const& stats : row_groups) {
    pq::ColumnChunk chunk;
    chunk.meta_data.type           = pq::Type::INT64;
    chunk.meta_data.path_in_schema = {"k"};
    chunk.meta_data.statistics     = stats;
    pq::RowGroup rg;
    rg.num_rows = 10;
    rg.columns.push_back(chunk);
    m.row_groups.push_back(rg);
  }
  if (type_ordered) {
    m.column_orders = std::vector<pq::ColumnOrder>{{pq::ColumnOrder::TYPE_ORDER}};
  }
  return m;
}

pq::Statistics current(std::int64_t lo, std::int64_t hi)
{
  pq::Statistics s;
  s.min_value = int64_bytes(lo);
  s.max_value = int64_bytes(hi);
  return s;
}

pq::Statistics deprecated(std::int64_t lo, std::int64_t hi)
{
  pq::Statistics s;
  s.min = int64_bytes(lo);
  s.max = int64_bytes(hi);
  return s;
}

}  // namespace

TEST_CASE("key_row_groups reads only footer statistics it can trust", "[planner][batch_properties]")
{
  using sirius::planner::key_row_groups;
  auto const rows = [](auto const& groups) {
    std::vector<std::pair<std::int64_t, std::int64_t>> out;
    for (auto const& g : groups) {
      out.emplace_back(g.min, g.max);
    }
    return out;
  };

  SECTION("min_value and max_value, under the type's order")
  {
    auto const groups = key_row_groups(footer_of({current(0, 9), current(10, 19)}, true), "k");
    REQUIRE(groups);
    CHECK(rows(*groups) == std::vector<std::pair<std::int64_t, std::int64_t>>{{0, 9}, {10, 19}});
  }
  SECTION("without the type's order, only the deprecated min and max")
  {
    CHECK_FALSE(key_row_groups(footer_of({current(0, 9)}, false), "k"));
    auto const groups = key_row_groups(footer_of({deprecated(0, 9)}, false), "k");
    REQUIRE(groups);
    CHECK(rows(*groups) == std::vector<std::pair<std::int64_t, std::int64_t>>{{0, 9}});
  }
  SECTION("a min above the max, which is not a row group of NULLs")
  {
    CHECK_FALSE(key_row_groups(footer_of({current(9, 0)}, true), "k"));
  }
  SECTION("not a column of unsigned or repeated integers")
  {
    pq::SchemaElement unsigned_leaf;
    unsigned_leaf.converted_type = pq::ConvertedType::UINT_64;
    CHECK_FALSE(key_row_groups(footer_of({current(0, 9)}, true, unsigned_leaf), "k"));
    pq::SchemaElement repeated_leaf;
    repeated_leaf.repetition_type = pq::FieldRepetitionType::REPEATED;
    CHECK_FALSE(key_row_groups(footer_of({current(0, 9)}, true, repeated_leaf), "k"));
  }
}

TEST_CASE("Parquet scans are checked for order on clustered join and group keys",
          "[exchange][planner][batch_properties]")
{
  fixture f;

  SECTION("both sides of a join on a clustered key")
  {
    auto const orders = key_orders_of(f, "SELECT a.v, b.v FROM ka a JOIN kt b ON a.k = b.k");
    REQUIRE(orders.size() == 2);
    for (auto const& o : orders) {
      CHECK(o);
    }
  }

  SECTION("not a Hive partition column, nor files whose keys are not all signed integers")
  {
    auto const hive = key_orders_of(f, "SELECT a.v, h.k FROM ka a JOIN kh h ON a.k = h.v");
    REQUIRE(hive.size() == 2);
    CHECK(std::ranges::count_if(hive, [](auto const& o) { return o != nullptr; }) == 1);
    auto const mixed = key_orders_of(f, "SELECT a.v, x.v FROM ka a JOIN kx x ON a.k = x.k");
    REQUIRE(mixed.size() == 2);
    CHECK(std::ranges::count_if(mixed, [](auto const& o) { return o != nullptr; }) == 1);
  }

  SECTION("not a side whose row groups overlap")
  {
    auto const orders = key_orders_of(f, "SELECT a.v, u.v FROM ka a JOIN ku u ON a.k = u.k");
    REQUIRE(orders.size() == 2);
    CHECK(std::ranges::count_if(orders, [](auto const& o) { return o != nullptr; }) == 1);
  }

  SECTION("not a column no join or grouping uses")
  {
    auto const orders = key_orders_of(f, "SELECT count(*), sum(k) FROM ka WHERE v > 2");
    REQUIRE(orders.size() == 1);
    CHECK_FALSE(orders.front());
  }

  SECTION("a key with NULLs")
  {
    auto const orders = key_orders_of(f, "SELECT k, count(*) FROM kn GROUP BY k");
    REQUIRE(orders.size() == 1);
    CHECK(orders.front());
  }

  SECTION("not a pinned table, whose batches carry the pin's ordering")
  {
    auto const pinned_kt = [](std::span<std::string const> files) {
      return files.size() == 1 && files.front().ends_with("/kt.parquet");
    };
    auto const orders =
      key_orders_of(f, "SELECT a.v, b.v FROM ka a JOIN kt b ON a.k = b.k", 0, 1, pinned_kt);
    REQUIRE(orders.size() == 2);
    CHECK(std::ranges::count_if(orders, [](auto const& o) { return o != nullptr; }) == 1);
  }

  SECTION("a scan of several files, which ranks them by key rather than by name")
  {
    auto const orders = key_orders_of(f, "SELECT k, count(*) FROM kf GROUP BY k");
    REQUIRE(orders.size() == 1);
    REQUIRE(orders.front());
    std::vector<std::string> names;
    for (auto const& file : orders.front()->files) {
      names.push_back(std::filesystem::path(file).filename().string());
    }
    CHECK(names == std::vector<std::string>{
                     "part.0.parquet", "part.1.parquet", "part.2.parquet", "part.10.parquet"});
  }

  SECTION("a split scan, on its split's key")
  {
    auto const orders = key_orders_of(f, "SELECT k, count(*) FROM kt GROUP BY k", 0, 2);
    REQUIRE(orders.size() == 1);
    REQUIRE(orders.front());
    CHECK(orders.front()->output_column == 0);
  }
}

TEST_CASE("key-range boundaries tile the keys, and each row group goes to the ranges it holds",
          "[exchange][planner]")
{
  using sirius::planner::key_row_group;
  // Four row groups of 10 rows; the second and third share key 15.
  std::vector<key_row_group> const groups{{0, 9, 10, false, 4},
                                          {10, 15, 10, false, 100},
                                          {15, 30, 10, false, 200},
                                          {31, 40, 10, true, 300}};
  CHECK(sirius::planner::ascending_row_groups(groups));
  auto unordered = groups;
  std::swap(unordered[0], unordered[1]);
  CHECK_FALSE(sirius::planner::ascending_row_groups(unordered));

  SECTION("two workers cut at the row group where the second half of the rows starts")
  {
    auto const b = sirius::planner::key_range_boundaries(groups, 2);
    REQUIRE(b == std::vector<std::int64_t>{15});
    auto const r0 = sirius::planner::worker_key_range(b, 0);
    auto const r1 = sirius::planner::worker_key_range(b, 1);
    CHECK((!r0.lo && r0.hi == 15 && r0.nulls));
    CHECK((r1.lo == 15 && !r1.hi && !r1.nulls));
    // The second row group holds keys 10 to 15: of both ranges, so both workers read it.
    std::vector<bool> const read0{true, true, false, true};  // the last for its NULLs
    std::vector<bool> const read1{false, true, true, true};
    for (std::size_t i = 0; i < groups.size(); ++i) {
      CHECK(sirius::planner::overlaps(groups[i], r0) == read0[i]);
      CHECK(sirius::planner::overlaps(groups[i], r1) == read1[i]);
    }
  }

  SECTION("more workers than row groups leave the last ranges empty")
  {
    auto const b = sirius::planner::key_range_boundaries(groups, 6);
    REQUIRE(b.size() == 5);
    CHECK(std::is_sorted(b.begin(), b.end()));
  }
}

TEST_CASE("distribute_plan keeps rows split by key range where they are", "[exchange][planner]")
{
  fixture f;

  SECTION("a join of two tables split on its key exchanges neither side")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    auto plans =
      plan_split_on_every_worker(f, "SELECT a.v, b.v FROM ka a JOIN kt b ON a.k = b.k", 2, splits);
    // Both scans, on boundaries from kt, the larger table.
    REQUIRE(splits[0].size() == 2);
    std::set<std::uint32_t> ids;
    for (auto const& split : splits[0]) {
      ids.insert(split->id);
      CHECK(split->column == "k");
      CHECK(split->boundaries.size() == 1);
    }
    CHECK(ids.size() == 1);
    // kt's keys straddle its row groups, so its share on the two workers overlaps by one at most.
    for (std::size_t i = 0; i < splits[0].size(); ++i) {
      auto const& split = splits[0][i];
      auto const& other = splits[1].at(i);
      CHECK(other->boundaries == split->boundaries);
      auto const both = row_groups_read(*split) + row_groups_read(*other);
      CHECK((both == 10 || both == 11 || both == 30 || both == 31));
    }
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto& p : plans) {
      auto* join = find(*p, T::HASH_JOIN);
      REQUIRE(join);
      auto [probe, build] = join_sides(*join);
      CHECK_FALSE(sink_below(*probe));
      CHECK_FALSE(sink_below(*build));
      CHECK(filters_above_scans(*p) == 2);
    }
  }

  SECTION("a split scan keeps its DYNAMIC_FILTER directly above it, and the key range above that")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    // The filtered ka builds; kt probes, with a dynamic filter from ka's keys.
    auto plans = plan_split_on_every_worker(
      f, "SELECT a.v, b.v FROM kt b JOIN ka a ON a.k = b.k WHERE a.v < 1", 2, splits);
    REQUIRE(splits[0].size() == 2);
    REQUIRE(dynamic_filters_over_scans(*plans[0]).first == 1);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto& p : plans) {
      CHECK(dynamic_filters_over_scans(*p) == std::pair{1, 0});
      // ka's key range sits on its scan, kt's on kt's DYNAMIC_FILTER.
      CHECK(filters_above_scans(*p) == 1);
      CHECK(filters_above_dynamic_filters(*p) == 1);
    }
  }

  SECTION("a grouping on the key exchanges nothing, on 4 workers")
  {
    workers c(4, f.gpu());
    std::vector<split_list> splits;
    auto plans =
      plan_split_on_every_worker(f, "SELECT k, count(*), sum(v) FROM kt GROUP BY k", 4, splits);
    REQUIRE(splits[0].size() == 1);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(4));
    for (auto& p : plans) {
      auto* merge = find(*p, T::MERGE_GROUP_BY);
      REQUIRE(merge);
      CHECK_FALSE(sink_below(*merge->children.at(0)));
      // Only the gather of the result to worker 0.
      CHECK_FALSE(find(*merge, T::EXCHANGE_SINK));
    }
  }

  SECTION("a split table's join partner is exchanged on the split's boundaries")
  {
    workers c(4, f.gpu());
    std::vector<split_list> splits;
    auto plans =
      plan_split_on_every_worker(f, "SELECT a.v, u.v FROM ka a JOIN ku u ON a.k = u.k", 4, splits);
    // ku is not clustered on k: only ka is split.
    REQUIRE(splits[0].size() == 1);
    auto const boundaries = splits[0].front()->boundaries;
    REQUIRE(boundaries.size() == 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(4));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build]    = join_sides(*join);
    auto const* probe_sink = sink_below(*probe);
    auto const* build_sink = sink_below(*build);
    REQUIRE((probe_sink == nullptr) != (build_sink == nullptr));
    auto const& spec = (probe_sink ? probe_sink : build_sink)->spec();
    CHECK(spec.routing == exchange_spec::mode::key_range);
    CHECK(spec.key_boundaries == boundaries);
    CHECK(filters_above_scans(*plans[0]) == 1);
  }

  SECTION("a MARK join on a split key is hashed")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    auto plans =
      plan_split_on_every_worker(f, "SELECT k, k IN (SELECT k FROM kt) FROM ka", 2, splits);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build] = join_sides(*join);
    REQUIRE(sink_below(*probe));
    REQUIRE(sink_below(*build));
    CHECK(sink_below(*probe)->spec().routing == exchange_spec::mode::hash);
    CHECK(sink_below(*build)->spec().null_keys_to_every_worker);
  }

  SECTION("worker 0's description, after its bytes, keeps the rows where every worker split them")
  {
    using key_range_join = sirius::planner::plan_description::join::key_range_join;
    workers c(4, f.gpu());
    std::vector<split_list> splits;
    auto const sql         = "SELECT a.v, u.v FROM ka a JOIN ku u ON a.k = u.k";
    auto described         = f.lowered_split(sql, 0, 4, splits.emplace_back());
    auto const description = sirius::planner::decode(
      sirius::planner::encode(sirius::planner::describe_plan(described, 4)));
    REQUIRE(description.joins.size() == 1);
    CHECK(description.joins[0].key_range == key_range_join::probe);
    CHECK(std::ranges::count_if(description.exchanges, [](auto const& e) {
            return e.spec.routing == exchange_spec::mode::key_range &&
                   e.spec.key_boundaries.size() == 3;
          }) == 1);
    auto plans = plan_split_on_every_worker(f, sql, 4, splits);
    REQUIRE(distribute(plans, c, f, 7, 0, nullptr, &description) == std::vector<std::string>(4));
    for (auto& p : plans) {
      CHECK(filters_above_scans(*p) == 1);
    }

    // A worker whose table is not split has no side to keep: it refuses the description.
    auto unsplit = f.lowered(sql);
    CHECK_THROWS_WITH(sirius::planner::distribute_plan(
                        unsplit, c.all[1].service, f.gpu(), 8, c.lifecycle, 0, {}, &description),
                      Catch::Matchers::ContainsSubstring("made for another plan"));
  }

  SECTION("a join of two split tables is decided as both sides staying, with no Bloom merge")
  {
    using key_range_join = sirius::planner::plan_description::join::key_range_join;
    split_list splits;
    auto described =
      f.lowered_split("SELECT a.v, b.v FROM ka a JOIN kt b ON a.k = b.k", 0, 2, splits);
    auto const description = sirius::planner::describe_plan(described, 2);
    REQUIRE(description.joins.size() == 1);
    CHECK(description.joins[0].key_range == key_range_join::both);
    CHECK_FALSE(description.joins[0].broadcast);
    CHECK(description.joins[0].filters ==
          sirius::planner::plan_description::join::filter_publication::none);
    // Only the gather of the result.
    CHECK(description.exchanges.size() == 1);
  }

  SECTION("NULL keys are worker 0's, so it reads every row group that has one")
  {
    std::vector<split_list> splits(2);
    for (worker_t r = 0; r < 2; ++r) {
      f.lowered_split("SELECT k, count(*) FROM kn GROUP BY k", r, 2, splits[r]);
    }
    REQUIRE(splits[0].size() == 1);
    CHECK(row_groups_read(*splits[0].front()) == 10);
    CHECK(row_groups_read(*splits[1].front()) < 10);
  }

  SECTION("a clustered table is split though a larger table that is not clustered joins it")
  {
    workers c(4, f.gpu());
    std::vector<split_list> splits;
    auto plans =
      plan_split_on_every_worker(f, "SELECT a.v, w.v FROM ka a JOIN kw w ON a.k = w.k", 4, splits);
    // ka, on boundaries from its own row groups; kw goes to them.
    REQUIRE(splits[0].size() == 1);
    auto const boundaries = splits[0].front()->boundaries;
    REQUIRE(boundaries.size() == 3);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(4));
    auto* join = find(*plans[0], T::HASH_JOIN);
    REQUIRE(join);
    auto [probe, build]    = join_sides(*join);
    auto const* probe_sink = sink_below(*probe);
    auto const* build_sink = sink_below(*build);
    REQUIRE((probe_sink == nullptr) != (build_sink == nullptr));
    auto const& spec = (probe_sink ? probe_sink : build_sink)->spec();
    CHECK(spec.routing == exchange_spec::mode::key_range);
    CHECK(spec.key_boundaries == boundaries);
  }

  SECTION("a clustered table of fewer row groups than workers gives no boundaries")
  {
    std::vector<split_list> splits;
    plan_split_on_every_worker(f, "SELECT d.f, u.v FROM kd d JOIN ku u ON d.k = u.k", 2, splits);
    CHECK(splits[0].empty());
  }

  SECTION("a dense count join on a split preserved key exchanges only its counted side")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    auto plans = plan_split_on_every_worker(
      f, "SELECT a.k, count(w.v) FROM ka a LEFT JOIN kw w ON a.k = w.k GROUP BY a.k", 2, splits);
    REQUIRE(splits[0].size() == 1);
    REQUIRE(find(*plans[0], T::DENSE_COUNT_JOIN));
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto& p : plans) {
      auto* join = find(*p, T::DENSE_COUNT_JOIN);
      CHECK_FALSE(sink_below(*join->children.at(0)));
      auto const* counted = sink_below(*join->children.at(1));
      REQUIRE(counted);
      CHECK(counted->spec().routing == exchange_spec::mode::key_range);
      CHECK(counted->spec().key_boundaries == splits[0].front()->boundaries);
    }
  }

  SECTION("a dense count join of two tables split on its key exchanges neither side")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    auto plans = plan_split_on_every_worker(
      f, "SELECT a.k, count(b.v) FROM ka a LEFT JOIN kt b ON a.k = b.k GROUP BY a.k", 2, splits);
    REQUIRE(splits[0].size() == 2);
    REQUIRE(find(*plans[0], T::DENSE_COUNT_JOIN));
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto& p : plans) {
      auto* join = find(*p, T::DENSE_COUNT_JOIN);
      CHECK_FALSE(sink_below(*join->children.at(0)));
      CHECK_FALSE(sink_below(*join->children.at(1)));
    }
  }

  SECTION("a grouping on the key of a CTE over a clustered table exchanges nothing")
  {
    workers c(2, f.gpu());
    std::vector<split_list> splits;
    auto plans = plan_split_on_every_worker(f,
                                            "WITH c AS MATERIALIZED (SELECT k, v FROM ka) "
                                            "SELECT k, sum(v) FROM c GROUP BY k "
                                            "HAVING sum(v) > (SELECT avg(v) FROM c)",
                                            2,
                                            splits);
    REQUIRE(find(*plans[0], T::CTE));
    REQUIRE(splits[0].size() == 1);
    REQUIRE(distribute(plans, c, f) == std::vector<std::string>(2));
    for (auto& p : plans) {
      auto* merge = find(*p, T::MERGE_GROUP_BY);
      REQUIRE(merge);
      CHECK_FALSE(sink_below(*merge->children.at(0)));
    }
  }
}
