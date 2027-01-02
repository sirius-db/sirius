// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "exec/query_admission.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "planner/paimon_connector.hpp"
#include "transparent/paimon_trace.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
#include "op/scan/paimon/append_group.hpp"
#include "op/scan/paimon/merge_admission.hpp"
#include "op/scan/paimon/merge_group.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "planner/paimon_merge_limits.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#endif
#include "planner/paimon_resources.hpp"
#include "planner/paimon_sql.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "scan_manager/preparation_test_support.hpp"
#include "sirius_context.hpp"
#include "transparent/paimon_policy_test_helpers.hpp"
#include "util/env_guard.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::transparent::paimon_policy_test;

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
TEST_CASE("Paimon trace requires a regular file without following symlinks",
          "[transparent][policy][paimon_sql_policy]")
{
  using sirius::transparent::paimon_trace;
  sirius::test::scoped_temp_directory temp;
  auto file = std::filesystem::path(temp.directory) / "trace";
  auto link = file.parent_path() / "link";
  auto fifo = file.parent_path() / "fifo";
  paimon_trace::append(file.c_str(), "{}");
  std::filesystem::create_symlink(file, link);
  CHECK_THROWS_AS(paimon_trace::append(link.c_str(), "{}"), std::runtime_error);
  CHECK(std::filesystem::file_size(file) == 3);
  REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
  // A reader lets even a blocking regression reach the file type check.
  auto reader = ::open(fifo.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  REQUIRE(reader >= 0);
  CHECK_THROWS_AS(paimon_trace::append(fifo.c_str(), "{}"), std::runtime_error);
  CHECK(::close(reader) == 0);
}
#endif

TEST_CASE("Paimon HOST replacement cannot overlap a peer's snapshot and grant check",
          "[transparent][policy][paimon_sql_policy]")
{
  using queue = sirius::exec::query_admission;
  queue grants;
  grants.configure(1);
  auto planning = grants.acquire(queue::access::planning, [] {});
  auto peer     = grants.acquire(queue::access::query, [] {});
  sirius::planner::paimon_host_guard guard{0, 40};
  // The peer has exactly its protected remainder. Even a temporary
  // replacement of five blocks would fail its post-reservation check.
  auto replacement = grants.try_acquire_query();
  CHECK_NOTHROW(guard.check(0, replacement ? 35 : 40));
  REQUIRE_FALSE(replacement);
  CHECK(grants.snapshot().queued_queries == 0);
  peer.reset();
  replacement = grants.try_acquire_query();
  REQUIRE(replacement);
  CHECK_FALSE(grants.try_acquire_query());
  replacement.reset();
  auto next = grants.acquire(queue::access::query, [] {});
  REQUIRE(next);
  next.reset();
  grants.close();
  CHECK_FALSE(grants.try_acquire_query());
}

TEST_CASE("Paimon sort capacity counts only its own final HOST reservation",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace cucascade::memory;
  using sirius::planner::paimon_sort_capacity;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 600;
  host_memory_space_config host;
  host.memory_capacity = 1000;
  std::vector<memory_space_config> spaces{host, gpu};
  CHECK(paimon_sort_capacity(spaces, 100) == 1500);
  CHECK(paimon_sort_capacity(spaces, 500) == 1100);
  CHECK(paimon_sort_capacity(spaces, 0) == 0);
  CHECK(paimon_sort_capacity(spaces, 1001) == 0);
  spaces.emplace_back(disk_memory_space_config{});
  CHECK(paimon_sort_capacity(spaces, 100) == 0);
  spaces.back() = gpu;
  CHECK(paimon_sort_capacity(spaces, 100) == 0);
  gpu.memory_capacity = UINT64_MAX;
  spaces              = {gpu, host};
  CHECK(paimon_sort_capacity(spaces, 100) == 0);
}

TEST_CASE("Paimon shares effective space limits once and keeps physical group capacity",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace cucascade::memory;
  gpu_memory_space_config gpu;
  gpu.memory_capacity            = 12800;
  gpu.reservation_limit_fraction = 1;
  gpu.downgrade_trigger_fraction = 0.8;
  gpu.downgrade_stop_fraction    = 0.6;
  host_memory_space_config host;
  host.memory_capacity         = 8192;
  host.downgrade_stop_fraction = 0.5;
  std::vector<memory_space_config> spaces{gpu, host};
  sirius::scan_manager::preparation_config prep;
  prep.lookahead_batches          = 8;
  prep.max_inflight_metadata_jobs = 0;
  auto const block_for_node       = [](int) { return uint64_t{64}; };
  auto resolve                    = [&](int q, int workers, int pipeline = 16) {
    sirius::planner::paimon_host_snapshot const snap{host.numa_id, host.memory_capacity};
    return sirius::planner::resolve_paimon_resources(
      spaces, q, pipeline, workers, prep, 64, 0, block_for_node, snap);
  };
  auto limits = resolve(1, 18);
  CHECK(limits.window == 8);
  prep.lookahead_batches = 32;
  CHECK(resolve(1, 18).window == 8);
  CHECK(resolve(1, 18, 5).window == 3);
  CHECK(resolve(1, 18, 1).window == 1);
  prep.lookahead_batches = 2;
  CHECK(resolve(1, 18).window == 2);
  prep.lookahead_batches = 8;
  CHECK(limits.execution_slots == 16);
  CHECK(limits.stop == 7680);
  CHECK(limits.trigger == 10240);
  gpu.device_id        = 1;
  gpu.memory_capacity  = 2560;
  host.numa_id         = 1;
  host.memory_capacity = 4100;
  spaces.emplace_back(gpu);
  spaces.emplace_back(host);
  prep.max_inflight_metadata_jobs = 1;
  limits                          = resolve(2, 3);
  CHECK(limits.window == 3);
  CHECK(limits.execution_slots == 32);
  CHECK(limits.hard == 2560);
  CHECK(limits.limit_share == 1280);
  CHECK(limits.stop == 768);
  CHECK(limits.trigger == 1024);
  CHECK(limits.host == 1024);
  CHECK_THROWS_AS(resolve(1, 3, 0), std::invalid_argument);
  CHECK_THROWS_AS(resolve(0, 3), std::invalid_argument);
  CHECK_THROWS_AS(resolve(1, 0), std::invalid_argument);
  CHECK_THROWS_AS(resolve(64, 3), std::invalid_argument);
  spaces = {gpu};
  CHECK_THROWS_AS(resolve(1, 3), std::invalid_argument);
  spaces = {host};
  CHECK_THROWS_AS(resolve(1, 3), std::invalid_argument);
}

TEST_CASE("Paimon dynamic HOST share credits existing spill headroom before dividing queries",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace cucascade::memory;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 8192;
  host_memory_space_config host;
  host.block_size                 = 64;
  host.memory_capacity            = 1024;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.75;
  host.downgrade_trigger_fraction = 0.875;
  auto const block_for_node       = [](int) { return uint64_t{64}; };
  auto resolve                    = [&](size_t workers, int queries) {
    std::vector<memory_space_config> spaces{gpu, gpu, host};
    sirius::scan_manager::preparation_config const prep{};
    sirius::planner::paimon_host_snapshot const snap{host.numa_id, host.memory_capacity};
    return sirius::planner::resolve_paimon_resources(
             spaces, queries, 4, 2, prep, 64, workers, block_for_node, snap)
      .host;
  };
  CHECK(resolve(0, 1) == 768);
  CHECK(resolve(1, 1) == 768);
  CHECK(resolve(2, 1) == 768);
  CHECK(resolve(3, 1) == 640);
  CHECK(resolve(3, 2) == 320);
  CHECK(resolve(3, 3) == 192);
  CHECK_THROWS_AS(resolve(8, 1), std::invalid_argument);
  CHECK_THROWS_AS(resolve(SIZE_MAX, 1), std::invalid_argument);
  // With many scans the SDK shares need more than one block. Check both
  // sides of the retry threshold against the actual budget calculation.
  auto at = [&](uint64_t available) {
    std::vector<memory_space_config> spaces{gpu, gpu, host};
    return sirius::planner::resolve_paimon_resources(
      spaces, 2, 4, 2, {}, 64, 1, block_for_node, {host.numa_id, available});
  };
  for (size_t scans : {1, 32}) {
    auto const minimum = at(host.memory_capacity).minimum_host_available(scans);
    CHECK_THROWS_AS(at(minimum - 1).sdk_pool(scans), std::invalid_argument);
    auto const ready = at(minimum);
    CHECK(ready.host_request(scans, 0, 1, ready.sdk_pool(scans), 0) > 0);
  }
  constexpr uint64_t mib          = 1ULL << 20;
  host.block_size                 = mib - 1;
  host.memory_capacity            = 401 * mib - 1;
  host.downgrade_stop_fraction    = 1;
  host.downgrade_trigger_fraction = 1;
  std::vector<memory_space_config> spaces{gpu, host};
  auto actual = sirius::planner::resolve_paimon_resources(
    spaces, 1, 4, 2, {}, mib, 1, [](int) { return mib; }, {host.numa_id, host.memory_capacity});
  CHECK(actual.host == 399 * mib);
}

TEST_CASE("Paimon dynamic HOST admission leaves space for concurrent consumers",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace cucascade::memory;
  constexpr uint64_t mib = 1ULL << 20;
  constexpr auto pool    = 16 * mib;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 12800 * mib;
  host_memory_space_config host;
  host.numa_id                    = 0;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.8;
  host.downgrade_trigger_fraction = 0.9;
  sirius::scan_manager::preparation_config prep;
  prep.lookahead_batches = 8;
  auto resolve           = [&](size_t q, uint64_t used) {
    std::vector<memory_space_config> spaces{gpu, host};
    return resolve_paimon_resources(
      spaces, q, 16, 18, prep, mib, 1, [](int) { return mib; }, {0, host.memory_capacity - used});
  };
  for (auto capacity : {3072 * mib, 5120 * mib}) {
    host.memory_capacity = capacity;
    auto r               = resolve(1, 0);
    auto h               = (capacity * 4 / 5) / mib * mib;
    CHECK(r.host == h);
    auto request = r.host_request(1, 0, 24, pool, 80 * mib);
    CHECK(request == pool + (h - pool) / 41 * 24);
    auto rounded = (request + mib - 1) / mib * mib;
    CHECK(rounded < h);
    if (capacity == 5120 * mib) CHECK(capacity - rounded >= 2048 * mib);
    CHECK(request - pool > 102 * mib);
    CHECK(r.host_request(1, 0, 1, pool, 80 * mib) == pool + (h - pool) / 18);
    CHECK(r.host_request(2, 1, 1, pool, 80 * mib) == 2 * pool + (h - 2 * pool) / 42 * 25);
    CHECK(r.host_request(1, 1, 1, pool, 80 * mib) > pool + 80 * mib);
    gpu.memory_capacity /= 2;
    CHECK(resolve(1, 0).host_request(1, 0, 24, pool, 80 * mib) == request);
    CHECK(resolve(2, h / 2).host == h / 2 / mib * mib);
    CHECK(resolve(2, h - 96 * mib).host == 96 * mib);
    CHECK_THROWS_AS(resolve(1, h).host, std::invalid_argument);
    r.host = pool + mib;
    CHECK_THROWS_AS(r.host_request(1, 0, 1, pool, 80 * mib), std::invalid_argument);
    r.host += mib;
    CHECK(r.host_request(1, 0, 24, pool, 80 * mib) == pool + mib);
    CHECK_THROWS_AS(r.host_request(1, 0, 0, pool, 80 * mib), std::invalid_argument);
    CHECK_THROWS_AS(r.host_request(SIZE_MAX, 0, 1, pool, 80 * mib), std::invalid_argument);
  }
}

TEST_CASE("Paimon dynamic admission rechecks overlapping plans and protects DISK writers",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace cucascade::memory;
  namespace sm           = sirius::scan_manager;
  constexpr uint64_t mib = 1ULL << 20;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 12800 * mib;
  host_memory_space_config host;
  host.numa_id                    = 0;
  host.memory_capacity            = 5120 * mib;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.8;
  host.downgrade_trigger_fraction = 0.9;
  std::vector<memory_space_config> spaces{gpu, host};
  sm::preparation_config prep;
  prep.lookahead_batches    = 8;
  auto const block_for_node = [mib](int) { return mib; };
  auto resolve              = [&](int q, int pipeline, int metadata, size_t workers) {
    return resolve_paimon_resources(
      spaces, q, pipeline, metadata, prep, mib, workers, block_for_node, {0, host.memory_capacity});
  };
  auto r       = resolve(1, 16, 18, 1);
  auto request = r.host_request(1, 0, 24, 16 * mib, 80 * mib);
  auto guard   = r.after_grant(0, request);
  auto grant   = (request + mib - 1) / mib * mib;
  REQUIRE(guard.minimum == host.memory_capacity - grant);
  CHECK_NOTHROW(guard.check(0, guard.minimum));
  CHECK_THROWS_AS(guard.check(0, guard.minimum - 1), sm::preparation_resource_error);
  CHECK_THROWS_AS(guard.check(1, host.memory_capacity), sm::preparation_resource_error);
  auto shared = resolve(2, 16, 18, 1);
  CHECK_NOTHROW(shared.after_grant(0, request / 2).check(0, host.memory_capacity - grant));
  sm::test::test_reservation_provider provider;
  provider.quantum     = mib;
  provider.grant_bytes = grant;
  bool rolled_back = false, bound = false;
  sm::preparation_request plan{
    {{}, {request}, true},
    [&](sm::preparation_ledger&) { guard.check(0, host.memory_capacity - 2 * grant); },
    [&](auto) { bound = true; },
    [&]() noexcept { rolled_back = true; }};
  CHECK_THROWS_AS(sm::prepare_statement_resources(
                    provider, std::span{&plan, 1}, sm::memory_space_id{Tier::HOST, 0}),
                  sm::preparation_resource_error);
  CHECK(rolled_back);
  CHECK_FALSE(bound);
  CHECK(provider.outstanding() == 0);

  auto reserved = [&] { return resolve(1, 1, 1, 4).source_handles(206, 1, 1, 0, 0).reserved; };
  CHECK(reserved() == 2);
  spaces.emplace_back(disk_memory_space_config{});
  CHECK(reserved() == 18);
  host.numa_id = 1;
  spaces.emplace_back(host);
  CHECK(reserved() == 26);
}

TEST_CASE("Paimon dynamic FD shares retain spare opens beside DV indexes and merge groups",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  for (uint64_t limit : {256, 512, 1024}) {
    auto free = limit - 48;
    auto fd   = r.source_handles(free, 2, 2, 2, 0);
    CHECK(fd.reserved == 34);
    CHECK(fd.query_limit == (free - 34) / 2);
    CHECK(fd.independent.live_groups > 0);
    CHECK(fd.independent.handles >= 2);
    CHECK(2 * (2 * fd.independent.live_groups * (1 + fd.independent.handles)) + fd.reserved <=
          free);
    CHECK(r.source_handles(free - 1, 2, 2, 2, 0).query_limit <= fd.query_limit);
  }
  auto tight = r.source_handles(32, 1, 1, 0, 0);
  CHECK(tight.reserved == 30);
  CHECK(tight.independent.live_groups == 1);
  CHECK(tight.independent.handles == 2);
  CHECK(r.source_handles(131, 1, 1, 0, 0).independent.handles == 4);
  CHECK_THROWS_AS(r.source_handles(6, 1, 2, 2, 0), std::invalid_argument);
  auto dv = r.source_handles(7, 1, 2, 2, 0);
  CHECK(dv.reserved == 1);
  CHECK(dv.independent.handles == 2);
  auto shared = r.source_handles(84, 1, 2, 0, 1);
  CHECK(shared.reserved == 34);
  CHECK(shared.independent.live_groups == 12);
  CHECK(shared.merge.handles == 25);
  auto mixed = r.source_handles(19, 1, 2, 0, 1);
  CHECK(mixed.merge.for_merge(8).live_groups == 1);
  CHECK(mixed.merge.handles == 16);
  CHECK(mixed.independent.handles == 2);
  CHECK(r.source_handles(18, 1, 2, 0, 1).merge.handles == 15);
  CHECK_THROWS_AS(r.source_handles(8, 2, 2, 0, 0), std::invalid_argument);
  CHECK_THROWS_AS(r.source_handles(4096, SIZE_MAX, 2, 0, 0), std::invalid_argument);
  r.window = SIZE_MAX;
  CHECK(r.source_handles(4096, 1, 2, 0, 0).independent.live_groups == (4096 - 34) / 2 / 2);
}

#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
TEST_CASE("Paimon MERGE admits whole splits by file demand and validates their runs",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace sirius::op::scan::paimon_parquet;
  constexpr size_t count  = 50;
  constexpr size_t bytes  = 50 * 1024;
  auto split              = std::make_shared<append_split>();
  split->snapshot_id      = 1;
  split->schema_id        = 0;
  split->split_index      = 1;
  split->admission        = append_split::eligibility::merge;
  split->projection_count = 4;
  split->fields           = {{0, "k", 0, 0, false},
                             {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                             {2147483645, "_VALUE_KIND", 0, 0, false, true},
                             {1, "v", 0, 0, true},
                             {1073741823, "_KEY_k", 0, 0, false}};
  merge_layout layout;
  auto& runs = layout.groups.emplace_back().runs;
  runs.emplace_back();
  for (size_t i = 0; i < count; ++i) {
    auto path = "/data/" + std::to_string(i);
    auto key  = static_cast<int64_t>(i);
    layout.files.push_back({path, 1, key, key, bytes});
    split->files.push_back({path, bytes, 1, 0});
    runs.front().push_back(i);
  }
  auto small         = std::make_shared<append_split>(*split);
  small->split_index = 0;
  small->files       = {{"/data/other", 1698, 1, 0}};
  sirius::op::scan::paimon_append_plan plan{};
  plan.snapshot_id = split->snapshot_id;
  plan.schema_id   = split->schema_id;
  plan.raw_splits  = {small, split};
  REQUIRE_NOTHROW(validate_input(plan.raw_splits));
  auto limits = merge_limits;
  paimon_resources resources{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  auto const enough = resources.execution_slots + resources.metadata_workers + 2 * count * 2;
  auto handles      = [&](size_t free) {
    auto fd = resources.source_handles(free, 1, 2, 0, 1);
    REQUIRE(fd.independent.handles >= 2);
    return fd.merge.handles;
  };
  CHECK(merge_width(plan) > handles(enough - 1) / 2);
  CHECK(merge_width(plan) == handles(enough) / 2);
  plan.raw_splits.push_back(nullptr);
  CHECK_THROWS_AS(merge_width(plan), std::invalid_argument);
  plan.raw_splits.pop_back();
  auto reject_changed = [&](auto mutate) {
    auto changed = std::make_shared<append_split>(*split);
    mutate(*changed);
    plan.raw_splits.back() = std::move(changed);
    CHECK_THROWS_AS(merge_width(plan), std::invalid_argument);
    plan.raw_splits.back() = split;
  };
  reject_changed([](auto& s) { ++s.snapshot_id; });
  reject_changed([](auto& s) { ++s.schema_id; });
  reject_changed([](auto& s) { ++s.split_index; });
  reject_changed([](auto& s) { s.admission = append_split::eligibility::raw_dv; });
  limits.files = merge_width(plan);
  REQUIRE(limits.files == count);
  for (auto queries : {1U, 2U}) {
    for (auto scans : {1U, 2U}) {
      auto const free =
        resources.execution_slots + resources.metadata_workers + queries * scans * 4 * count;
      auto fd    = resources.source_handles(free, queries, scans, 0, scans);
      auto exact = fd.merge.for_merge(count);
      CHECK(exact.live_groups == 2);
      CHECK(exact.handles == 2 * count);
      CHECK(resources.source_handles(free - 1, queries, scans, 0, scans)
              .merge.for_merge(count)
              .live_groups == 1);
      CHECK_THROWS_AS(fd.merge.for_merge(0), std::invalid_argument);
      CHECK_THROWS_AS(fd.merge.for_merge(SIZE_MAX), std::invalid_argument);
    }
  }
  CHECK(whole_merge_group(split->files, layout, limits).files == count);
  runs.clear();
  for (size_t i = count; i > 0; --i)
    runs.push_back({i - 1});
  auto charge = whole_merge_group(split->files, layout, limits);
  REQUIRE(charge.files == count);
  limits.host_bytes  = charge.host_bytes;
  limits.grant_limit = charge.device_bytes;
  for (auto field : {&group_limits::host_bytes, &group_limits::grant_limit}) {
    --(limits.*field);
    CHECK_THROWS_AS(whole_merge_group(split->files, layout, limits), std::length_error);
    ++(limits.*field);
    CHECK(whole_merge_group(split->files, layout, limits).files == count);
  }
  runs.back() = runs.front();
  CHECK_THROWS_AS(whole_merge_group(split->files, layout, limits), std::invalid_argument);

  SECTION("Wide MOR splits and deterministic capacity bounds decline through prepare")
  {
    namespace sm = sirius::scan_manager;
    using sirius::op::scan::paimon_planning_error;
    using sirius::op::scan::paimon_refusal;
    using sirius::op::scan::paimon_split_decision;
    using kind = sirius::planner::paimon_sql_request::field::kind;

    sirius::test::scoped_temp_directory temp;
    auto const small_yaml = std::filesystem::path(temp.directory) / "small_host.yaml";
    write_small_host_config(small_yaml);
    sirius::util::env_guard const small_cfg("SIRIUS_TEST_INTEGRATION_CONFIG", small_yaml.string());
    auto const trace_file = (std::filesystem::path(temp.directory) / "mor_prepare.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace_file);
    sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
    sirius::test::GpuExecutionFixture fixture;
    REQUIRE(fixture.db);
    auto& con = *fixture.con;
    fixture.run_ok("SET enable_paimon_gpu=true");
    auto ctx = sirius::test::get_registered_sirius_context(con);
    REQUIRE(ctx);
    auto hosts =
      ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto const* host_space = hosts.front();
    auto const host_before = host_space->get_available_memory();

    auto planned         = std::make_shared<sirius::op::scan::paimon_append_plan>(plan);
    planned->admission   = paimon_split_decision::merge;
    planned->snapshot_id = 1;
    planned->schema_id   = 0;
    planned->fields      = {{0, "k", "BIGINT", false}, {1, "v", "BIGINT", true}};
    planned->splits      = {{0, small->files, planned->admission, 0},
                            {0, split->files, planned->admission, 1}};

    sirius::planner::paimon_binding mor_binding{
      "/warehouse/mor",
      "main",
      R"({"version":3,"id":0,"highestFieldId":1,"partitionKeys":[],"primaryKeys":["k"],)"
      R"("fields":[{"id":0,"name":"k","type":"BIGINT NOT NULL"},)"
      R"({"id":1,"name":"v","type":"BIGINT"}],)"
      R"("options":{"file.format":"parquet","manifest.format":"avro",)"
      R"("bucket":"1","merge-engine":"deduplicate"}})",
      0,
      1,
      {}};

    con.BeginTransaction();
    duckdb::Planner sql_planner(*con.context);
    auto state = duckdb::get_sirius_connection_state(*con.context);
    REQUIRE(state);

    auto make_candidate = [&] {
      duckdb::TableFunction fn(duckdb::Identifier("paimon_scan"), {}, nullptr);
      fn.projection_pushdown                           = true;
      duckdb::unique_ptr<duckdb::LogicalOperator> leaf = duckdb::make_uniq<duckdb::LogicalGet>(
        duckdb::TableIndex(4),
        duckdb::BoundTableFunction(fn),
        nullptr,
        duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT,
                                            duckdb::LogicalType::BIGINT},
        duckdb::vector<duckdb::Identifier>{"k", "v"});
      leaf->Cast<duckdb::LogicalGet>().SetColumnIds(
        {duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)});
      leaf->ResolveOperatorTypes();
      state->QueryBegin(*con.context);
      state->check_bound_paimon(*leaf, *con.context);
      REQUIRE(state->paimon_request());
      state->paimon_request()->inputs = {
        {4,
         mor_binding,
         {{0, "k", false, kind::bigint}, {1, "v", true, kind::bigint}},
         {0, 1},
         nullptr}};
      return copy_paimon_query(leaf, *state->paimon_request(), *con.context, *sql_planner.binder);
    };

    {
      auto candidate = make_candidate();
      sm::host_reservation_provider host_provider(ctx->get_memory_manager());
      auto const drain_bytes = host_space->get_available_memory();
      REQUIRE(drain_bytes > 0);
      auto drained = host_provider.request(host_space->get_id(), drain_bytes);
      REQUIRE(drained.has_value());
      auto held_blocks = drained->handle->allocate_blocks(drain_bytes);
      REQUIRE(host_space->get_available_memory() == 0);
      bool saw_transient = false;
      try {
        admit_paimon_query(
          *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1));
      } catch (sm::preparation_resource_error const& pressure) {
        saw_transient = !pressure.bound_exceeded;
      }
      CHECK(saw_transient);
      held_blocks = {};
      host_provider.release(std::move(*drained));
      CHECK_NOTHROW(admit_paimon_query(
        *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1)));
    }
    CHECK(host_space->get_available_memory() == host_before);

    auto run_prepare = [&](testing::paimon_limit_hook limit_hook,
                           testing::paimon_make_scan_hook scan_hook = {}) {
      auto candidate = make_candidate();
      admit_paimon_query(
        *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1));
      testing::scoped_paimon_prepare_hooks hooks(
        *con.context,
        [planned](size_t) { return planned; },
        std::move(limit_hook),
        std::move(scan_hook));
      sirius_physical_plan_generator generator(
        *con.context, scan_contract_provenance{std::nullopt, state->planning_generation()});
      (void)generator.create_plan(std::move(candidate));
    };

    auto check_clean = [&] {
      CHECK_FALSE(std::filesystem::exists(trace_file));
      CHECK(host_space->get_available_memory() == host_before);
    };
    // This synthetic plan has no SDK owner. A short handle share must never
    // hide that error. The signed SQL tests exercise valid bound plans.
    REQUIRE_FALSE(planned->owner);
    for (auto available : {2 * count - 1, 2 * count}) {
      CAPTURE(available);
      CHECK_THROWS_MATCHES(
        run_prepare([available](size_t, uint64_t& share, uint64_t&) { share = available; }),
        std::invalid_argument,
        Catch::Matchers::Message("Expected a bound Paimon scan plan"));
      check_clean();
    }

    auto const plenty = [&](size_t, uint64_t& share, uint64_t&) { share = 2 * count; };
    // Classification follows the producer's type, never a diagnostic string.
    CHECK_THROWS_AS(run_prepare(plenty, [](size_t) { throw merge_capacity_error("runs"); }),
                    paimon_read_plan_declined);
    check_clean();
    CHECK_THROWS_AS(run_prepare(plenty, [](size_t) { throw decode_capacity_error("files"); }),
                    paimon_read_plan_declined);
    check_clean();
    CHECK_THROWS_AS(
      run_prepare(plenty, [](size_t) { throw sirius::op::scan::paimon_capacity_error("layout"); }),
      paimon_read_plan_declined);
    check_clean();
    for (auto const* msg :
         {"Paimon layout peak exceeds host grant", "Paimon unit exceeds scan limit"}) {
      CAPTURE(msg);
      CHECK_THROWS_AS(
        run_prepare(plenty,
                    [msg](size_t) { throw paimon_planning_error(paimon_refusal::limit, msg); }),
        paimon_planning_error);
      check_clean();
    }
    for (auto const* invariant : {"Paimon MERGE split exceeds budget",
                                  "Paimon MERGE workspace exceeds budget",
                                  "Paimon file exceeds decode budget",
                                  "Paimon file needs 2048 host bytes, available 1024",
                                  "Paimon projected chunks exceed decode workspace",
                                  "Paimon merge run limit",
                                  "Paimon merge row limit",
                                  "Paimon MERGE needs 2048 device bytes, available 1024",
                                  "Paimon group needs 2048 device bytes, available 1024",
                                  "Paimon layout exceeded its bound",
                                  "Paimon layout allocation exceeds grant",
                                  "Paimon layout count overflow",
                                  "Paimon layout bound overflow",
                                  "Paimon layout budget denied",
                                  "Invalid Paimon group grant"}) {
      CAPTURE(invariant);
      CHECK_THROWS_AS(
        run_prepare(plenty, [invariant](size_t) { throw std::length_error(invariant); }),
        std::length_error);
      check_clean();
    }
    for (auto const* invariant : {"Zero Paimon live group limit",
                                  "DV capacity exceeds Paimon pool",
                                  "Cannot protect Paimon scan progress: required_host_bytes=8",
                                  "Paimon floors exceed query limit"}) {
      CAPTURE(invariant);
      CHECK_THROWS_AS(run_prepare(plenty,
                                  [invariant](size_t) {
                                    throw paimon_planning_error(paimon_refusal::limit, invariant);
                                  }),
                      paimon_planning_error);
      check_clean();
    }
    con.Rollback();
  }
}

TEST_CASE("Paimon MERGE handle shares cover running and retiring groups",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace sirius::op::scan;
  namespace sm = sirius::scan_manager;
  sm::test::test_reservation_provider provider;
  sm::preparation_ledger ledger(provider);
  std::vector<sm::scan_envelope> scans{{{}, {64}, true}, {{}, {0}, true}};
  REQUIRE(ledger.admit(scans, sm::memory_space_id{cucascade::memory::Tier::HOST, 0}).deferred);
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  constexpr size_t width = 50;
  auto fd =
    r.source_handles(r.execution_slots + r.metadata_workers + 2 * 2 * 2 * width, 1, 2, 0, 2).merge;
  auto narrowed = fd.for_merge(width);
  REQUIRE(narrowed.live_groups == 2);
  paimon_query_budget b(
    64, {64, 48, 64, UINT64_MAX, 64}, {{1, 50, 50, fd.live_groups}, {1, 50, 50, fd.live_groups}});
  b.prepare(ledger);
  auto pool     = b.reserve_pool(0, 1);
  auto resident = b.reserve_resident(0, 2);
  b.bind_wakeup({});
  b.register_plan(1, {});
  b.register_plan(0, {4, 4, 8, 2, 1, 0, false, true}, narrowed.live_groups);
  auto first = b.reserve_group(0, 4, 4);
  REQUIRE(first);
  b.notify_started(first);
  auto second = b.reserve_group(0, 4, 4);
  REQUIRE(second);
  b.notify_started(second);
  CHECK_FALSE(b.reserve_group(0, 4, 4));
  b.notify_finished(first);
  CHECK_FALSE(b.reserve_group(0, 4, 4));
  first.reset();
  CHECK(b.reserve_group(0, 4, 4));
  b.notify_finished(second);
}
#endif

TEST_CASE("Paimon dynamic SDK shares protect input progress across preparation windows",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  CHECK(r.preparation_window(32, 8, 1, 1, 0) == 8);
  CHECK(r.preparation_window(6, 16, 1, 2, 0) == 3);
  CHECK(r.preparation_window(32, 16, 2, 2, 6) == 3);
  CHECK(r.preparation_window(32, 8, 2, 2, 0) == 2);
  CHECK(r.preparation_window(0, 8, 1, 3, 0) == 1);
  CHECK(r.preparation_window(1, 8, 1, 1, 0) == 1);
  CHECK(r.sdk_pool(3) < r.sdk_pool(1));
  for (uint64_t host : {4096, 1024, 128, 4096}) {
    r.host         = host;
    auto pool      = r.sdk_pool(3);
    auto requested = r.host_request(3, 0, 8, pool, 80);
    CHECK(requested > 3 * pool);
    CHECK(requested <= host - r.block);
    CHECK(pool == (host - r.block) / 47);
  }
  r.host = 65;
  CHECK_THROWS_AS(r.sdk_pool(2), std::invalid_argument);
  r.host = UINT64_MAX;
  CHECK_THROWS_AS(r.sdk_pool(SIZE_MAX), std::invalid_argument);
  constexpr uint64_t mib = 1ULL << 20;
  r.block                = mib;
  r.host                 = 192 * mib;
  auto pool              = r.sdk_pool(1);
  CHECK(r.host_request(1, 0, 24, pool, 80 * mib) - pool >= 100 * mib + (3 * mib) / 8);
  r.host = 3840 * mib;
  CHECK(r.sdk_pool(1) > 16 * mib);
}

TEST_CASE("Paimon dynamic planning slot follows the last HOST reservation owner",
          "[transparent][policy][paimon_sql_policy]")
{
  using admission = sirius::exec::query_admission;
  admission queue;
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  namespace sm = sirius::scan_manager;
  sm::test::test_reservation_provider provider;
  auto const host = sm::memory_space_id{cucascade::memory::Tier::HOST, 0};
  std::vector<sm::scan_envelope> scans{{{}, {provider.grant_bytes}, true}, {{}, {0}, true}};
  std::shared_ptr<void const> plan;
  {
    sm::preparation_ledger ledger(provider);
    auto permit = queue.acquire(admission::access::query, [] {});
    REQUIRE(ledger.admit(scans, host).deferred);
    ledger.hold_until_release(std::make_shared<admission::permit>(std::move(permit)));
    CHECK_THROWS_AS(ledger.hold_until_release(std::make_shared<int>()), std::logic_error);
    plan = ledger.reservation_lifetime();
    ledger.close();
  }
  REQUIRE(provider.outstanding() == 1);
  REQUIRE(queue.snapshot().active_queries == 1);
  struct cancelled {};
  CHECK_THROWS_AS(queue.acquire(admission::access::query,
                                [&] {
                                  if (queue.snapshot().queued_queries) throw cancelled{};
                                }),
                  cancelled);
  CHECK(queue.snapshot().queued_queries == 0);
  CHECK(queue.snapshot().active_queries == 1);
  plan.reset();
  CHECK(provider.outstanding() == 0);
  CHECK(queue.snapshot().active_queries == 0);
  CHECK(queue.snapshot().completed_queries == 1);
#endif
  {
    admission grant_queue;
    auto held         = queue.acquire(admission::access::query, [] {});
    bool closed_error = false;
    std::atomic<bool> scope_live{false};
    std::jthread waiter([&] {
      auto scope = grant_queue.acquire(admission::access::planning, [] {});
      scope_live.store(true);
      try {
        (void)queue.acquire(admission::access::query, [] {});
      } catch (std::runtime_error const&) {
        closed_error = true;
      }
      scope_live.store(false);
    });
    while (!queue.snapshot().queued_queries)
      std::this_thread::yield();
    queue.close();
    grant_queue.close();
    grant_queue.wait_until_idle();
    CHECK_FALSE(scope_live.load());
    waiter.join();
    CHECK(closed_error);
    CHECK(queue.snapshot().queued_queries == 0);
    CHECK(queue.snapshot().active_queries == 1);
    held.reset();
    queue.wait_until_idle();
    CHECK(queue.snapshot().active_queries == 0);
  }
}

TEST_CASE("Paimon dynamic Q10 rounds once and rejects a one-byte short grant",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  namespace sm = sirius::scan_manager;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 4, 2, 1, 18, 64, 0, 0};
  for (size_t n = 1; n <= 3; ++n) {
    auto const unrounded = 16 * n + (4096 - 16 * n) / (n + 10) * (n + 5);
    auto const expected  = (unrounded + 63) / 64 * 64;
    std::vector<sm::scan_envelope> inputs(n, sm::scan_envelope{{}, {0}, true});
    inputs.front().retained.front() = r.host_request(n, 0, 6, 16, 80);
    for (auto grant : {expected - 1, expected, expected + 1}) {
      sm::test::test_reservation_provider provider;
      provider.quantum     = 64;
      provider.grant_bytes = grant;
      {
        sm::preparation_ledger ledger(provider);
        auto result = ledger.admit(inputs, sm::memory_space_id{cucascade::memory::Tier::HOST, 0});
        CHECK(result.c_requested == expected);
        CHECK(result.c_obtained == grant);
        CHECK(result.deferred == (grant >= expected));
        CHECK(provider.seen->requests == 1);
      }
      CHECK(provider.outstanding() == 0);
    }
  }
}
}  // namespace
