// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "scan/paimon_append_test_fixture.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/merge_admission.hpp"
#endif
#include "memory/device_transfer.hpp"
#include "op/scan/paimon/append_scan.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/test_paths.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <thrust/system/system_error.h>

#include <catch.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::paimon_parquet::append_test;
using namespace std::chrono_literals;

struct failing_append_reader final : sirius::op::sirius_physical_operator {
  append_split const* expected;
  bool launch;
  bool staging{};
  int calls{};
  std::weak_ptr<cucascade::io::datasource> file;
  failing_append_reader(append_split const* expected, bool launch)
    : sirius_physical_operator(sirius::op::SiriusPhysicalOperatorType::FILTER, {}, 0),
      expected(expected),
      launch(launch)
  {
  }
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  std::string get_name() const override { return "append_fault"; }
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref stream) override
  {
    auto const& info =
      dynamic_cast<sirius::op::scan::scan_operator_input const&>(input).get_scan_info();
    auto fail_launch = [] {
      throw thrust::system_error(static_cast<int>(cudaErrorLaunchOutOfResources),
                                 thrust::cuda_category(),
                                 "append launch fault");
    };
    if (++calls == 1) {
      if (staging) throw sirius::memory::host_staging_out_of_memory("before append take");
      if (launch) fail_launch();
      throw rmm::out_of_memory("before append take");
    }
    auto mr    = cudf::get_current_device_resource_ref();
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {}, expected);
    file       = batch->source().sources.front().datasource;
    if (staging) throw sirius::memory::host_staging_out_of_memory("after append take");
    if (launch) fail_launch();
    auto view = batch->view();
    sirius::op::scan::owning_table_view owned{std::move(batch), view};
    (void)owned.release(stream, mr);
    throw std::logic_error("missed append copy fault");
  }
};

TEST_CASE("Paimon admission follows producer wiring to a join source",
          "[scan][paimon_append][paimon_append_schedule]")
{
  namespace pl = sirius::pipeline;
  using type   = sirius::op::SiriusPhysicalOperatorType;
  failing_append_reader input(nullptr, false), concat(nullptr, false), join(nullptr, false);
  input.type    = type::PARTITION;
  concat.type   = type::CONCAT;
  join.type     = GENERATE(type::HASH_JOIN, type::NESTED_LOOP_JOIN);
  auto pipeline = [](auto& op) {
    auto p = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    pl::sirius_pipeline_build_state build;
    build.add_pipeline_operator(*p, op);
    p->is_ready();
    return p;
  };
  auto scan   = pipeline(input);
  auto bridge = pipeline(concat);
  bridge->add_dependency(scan);
  CHECK_FALSE(scan->feeds_join());
  {
    auto consumer = pipeline(input);
    pl::sirius_pipeline_build_state build;
    build.set_pipeline_source(*consumer, join);
    REQUIRE(consumer->get_sink()->type != join.type);
    consumer->add_dependency(bridge);
    CHECK(scan->feeds_join());
    failing_append_reader probe_input(nullptr, false), probe_concat(nullptr, false);
    probe_input.type  = type::PARTITION;
    probe_concat.type = type::CONCAT;
    auto probe_scan   = pipeline(probe_input);
    auto probe_bridge = pipeline(probe_concat);
    probe_bridge->add_dependency(probe_scan);
    consumer->add_dependency(probe_bridge);
    CHECK(scan->feeds_join());
    CHECK_FALSE(probe_scan->feeds_join());
  }
  CHECK_FALSE(scan->feeds_join());
}

void check_retry(bool launch,
                 group_limits limits,
                 std::shared_ptr<append_split> const& split,
                 keyed_read keyed,
                 auto verify,
                 bool staging = false)
{
  namespace pipe   = sirius::pipeline;
  namespace detail = sirius::op::scan::detail;
  rmm::cuda_stream stream;
  failing_append_reader reader(split.get(), launch);
  reader.staging = staging;
  auto pipeline  = std::make_shared<pipe::sirius_pipeline>(pipe::pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(1);
  pipe::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, reader);
  build.add_pipeline_operator(*pipeline, reader);
  pipe::assign_operator_ids({pipeline});
  auto global = std::make_shared<pipe::gpu_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  auto compute = [&](pipe::gpu_pipeline_task& task) {
    task.telemetry_fsm().queued(
      {.queue = {.target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                 .data   = {.entries = 1}}});
    task.telemetry_fsm().reserving(
      {.requested_bytes      = 0,
       .input_basis          = 0,
       .peak_estimate        = 0,
       .bytes_to_materialize = 0,
       .manager_thread       = {
               .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
               .data   = {}}});
    task.telemetry_fsm().preparing(
      {.origin_tier     = {},
       .target_tier     = "GPU",
       .input_bytes     = 0,
       .executor_thread = {.target = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()},
                           .data   = {}},
       .reservation     = {.target = quent::memory_space::MemorySpaceId{quent::nil_uuid()},
                           .data   = {.bytes = 0}}});
    auto output = task.compute_task(stream);
    REQUIRE_FALSE(output);
  };
  scheduled_scan run;
  run.start(limits, {split}, {}, false, keyed);
  auto input     = run.next();
  auto* original = input.get();
  std::unique_ptr<pipe::gpu_pipeline_task> retry_task;
  {
    auto local  = std::make_unique<pipe::gpu_pipeline_task_local_state>(std::move(input));
    auto* prior = local.get();
    original->set_preferred_device_id(0);
    prior->set_preferred_device_id(0);
    pipe::gpu_pipeline_task first(1, {}, std::move(local), global);
    CHECK_FALSE(first.redirect_append_scan(0, {0}));
    CHECK_FALSE(first.redirect_append_scan(0, {1, 3}));
    REQUIRE(first.redirect_append_scan(0, {3, 0}));
    CHECK(first.get_preferred_device_id() == 3);
    CHECK_FALSE(first.redirect_append_scan(3, {3, 0}));
    prior->paimon_tried_devices = 0;
    prior->set_preferred_device_id(0);
    REQUIRE(first.redirect_append_scan(0, {0, 2, 3}));
    CHECK(first.get_preferred_device_id() == 2);
    REQUIRE(first.redirect_append_scan(2, {0, 2, 3}));
    CHECK(first.get_preferred_device_id() == 3);
    CHECK_FALSE(first.redirect_append_scan(3, {0, 2, 3}));
    prior->paimon_tried_devices = 0;
    prior->set_preferred_device_id(0);
    auto cold = first.get_estimated_reservation_size_info(nullptr);
    REQUIRE(cold.paimon_scan_floor == run.requested_device.load());
    REQUIRE(cold.reservation_size >= cold.paimon_scan_floor);
    REQUIRE(cold.input_basis == metadata(*original).estimated_bytes());
    global->get_memory_history().record({cold.input_basis, 1, cold.input_basis});
    auto warm = first.get_estimated_reservation_size_info(nullptr);
    REQUIRE(warm.had_history);
    REQUIRE(warm.reservation_size >= cold.paimon_scan_floor);
    REQUIRE(run.starts.load() == 0);
    prior->set_reservation(nullptr, {.exclude_from_history = true});
    try {
      compute(first);
      FAIL("missing pre-take retry");
    } catch (pipe::task_reschedule_exception& error) {
      if (launch) {
        auto const& retry = dynamic_cast<pipe::cuda_launch_reschedule_exception const&>(error);
        REQUIRE(retry.get_cuda_error_code() == static_cast<int>(cudaErrorLaunchOutOfResources));
      } else {
        REQUIRE(dynamic_cast<pipe::oom_reschedule_exception*>(&error) != nullptr);
        REQUIRE((dynamic_cast<pipe::host_staging_reschedule_exception*>(&error) != nullptr) ==
                staging);
        if (staging) REQUIRE(prior->get_retry_reservation_floor() == 0);
      }
      REQUIRE(error.get_resume_operator_index() == 0);
      input = error.release_intermediate_data();
      REQUIRE(input.get() == original);
      auto next = std::make_unique<pipe::gpu_pipeline_task_local_state>(
        std::move(input), error.get_resume_operator_index());
      next->retry_count      = prior->retry_count + 1;
      next->original_task_id = first.get_task_id();
      next->inherit_retry_reservation_floor(*prior);
      next->set_reservation(nullptr, {.exclude_from_history = true});
      retry_task = first.create_rescheduled_task(2, std::move(next));
    }
  }
  REQUIRE(retry_task);
  REQUIRE_FALSE(reader.finalized.load());
  REQUIRE_FALSE(pipeline->is_pipeline_finished());
  REQUIRE(run.live.load() == 1);
  {
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::COPY);
    try {
      compute(*retry_task);
      FAIL("missing terminal failure");
    } catch (sirius::memory::host_staging_out_of_memory const& error) {
      REQUIRE(staging);
      REQUIRE(std::string_view(error.what()).find("after append take") != std::string_view::npos);
    } catch (rmm::out_of_memory const& error) {
      REQUIRE_FALSE(staging);
      REQUIRE_FALSE(launch);
      REQUIRE(hooks.checkpoint_reached);
      REQUIRE(std::string_view(error.what()).find("injected scan read failure") !=
              std::string_view::npos);
    } catch (thrust::system_error const& error) {
      REQUIRE(launch);
      REQUIRE(error.code().value() == static_cast<int>(cudaErrorLaunchOutOfResources));
      REQUIRE(std::string_view(error.what()).find("append launch fault") != std::string_view::npos);
    }
  }
  retry_task.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(reader.calls == 2);
  REQUIRE(run.starts.load() == 1);
  REQUIRE(reader.file.expired());
  REQUIRE(run.opened.load() == split->files.size());
  REQUIRE(run.live.load() == 0);
  REQUIRE(run.claims.load() == 1);
  REQUIRE(run.requested_files.load() == split->files.size());
  REQUIRE(run.finishes.load() == 1);
  if (split->admission != append_split::eligibility::independent_append) {
    group_size expected;
#ifdef SIRIUS_PAIMON_MOR
    if (keyed.merge)
      expected = whole_merge_group(split->files, keyed.merge(0), limits);
    else
#endif
      expected = next_group(split->files, 2, limits, true);
    REQUIRE(expected.device_bytes < limits.device_bytes);
    REQUIRE(run.requested_device.load() == expected.device_bytes);
  }
  scheduled_scan fresh;
  fresh.start(limits, {split}, {}, false, keyed);
  auto reopened = fresh.next();
  auto result   = decode_scheduled(
    metadata(*reopened), 42, 17, stream, cudf::get_current_device_resource_ref(), {}, split.get());
  auto const& source = result->source();
  REQUIRE(source.buffer_limit + limits.workspace_bytes == source.charge.decode_bytes());
  REQUIRE(source.charge.device_bytes == fresh.requested_device.load());
  verify(*result);
  result.reset();
  fresh.runner.finish();
  REQUIRE_FALSE(fresh.runner.completion.has_error());
  REQUIRE(fresh.out->connector->is_closed());
  REQUIRE(fresh.opened.load() == split->files.size());
  REQUIRE(fresh.claims.load() == 1);
  REQUIRE(fresh.live.load() == 0);
}

TEST_CASE("Paimon retries only before the scheduled append take",
          "[scan][paimon_append][paimon_append_retry]")
{
  enum class fault { gpu, launch, staging };
  auto const mode = GENERATE(fault::gpu, fault::launch, fault::staging);
  CAPTURE(mode);
  fixture f;
  f.write(4097);
  check_retry(
    mode == fault::launch,
    f.limits,
    f.split,
    {},
    [&](decoded_group const& result) { check_output(result, *f.split, 0); },
    mode == fault::staging);
}

#ifdef SIRIUS_PAIMON_MOR
TEST_CASE("Paimon scheduled MOR validates the C++ writer layout before decoding",
          "[scan][paimon_append][paimon_mor_cpp]")
{
  // mor-cpp is an Apache Paimon C++ file. Its variants change one field
  // or remove the shadow from the required-system-column Java layout.
  auto dir   = fs::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  auto check = [&](std::string suffix, std::string footer_error = {}, bool null_system = false) {
    CAPTURE(suffix);
    auto path  = (dir / ("mor-cpp" + suffix + ".parquet")).string();
    auto split = std::make_shared<append_split>(
      append_split{2,
                   0,
                   0,
                   {{0, "id", 0, 0, false},
                    {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                    {2147483645, "_VALUE_KIND", 0, 0, false, true},
                    {1, "amount", 0, 0, true},
                    {1073741823, "_KEY_id", 0, 0, false}},
                   {{path, static_cast<int64_t>(fs::file_size(path)), 1, 0}},
                   append_split::eligibility::merge,
                   append_split::mapping::field_ids,
                   4});
    for (auto const& f : split->projection())
      split->files.front().mapping.push_back({f, f});
    auto layout = [path](size_t) { return merge_layout{{{path, 1, 1, 1}}, {{{{0}}}}}; };
    scheduled_scan run;
    run.start(
      {8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20}, {split}, {}, false, {.merge = layout});
    auto guard = run.runner.shutdown_guard();
    if (!footer_error.empty()) {
      run.runner.finish();
      REQUIRE(run.runner.completion.has_error());
      REQUIRE(run.runner.completion.failure().detail == footer_error);
      REQUIRE_FALSE(run.published.try_acquire());
    } else {
      rmm::cuda_stream stream;
      auto input = run.next();
      auto read  = [&] {
        return decode_scheduled(metadata(*input),
                                42,
                                17,
                                stream,
                                cudf::get_current_device_resource_ref(),
                                 {},
                                split.get());
      };
      if (null_system) {
        REQUIRE_THROWS_WITH(read(), "Paimon decoded type or nullability mismatch");
      } else {
        auto batch = read();
        auto view  = batch->view();
        REQUIRE(view.num_rows() == 1);
        REQUIRE(view.num_columns() == 4);
        REQUIRE(download_required_int64(view.column(0)).front() == 1);
        REQUIRE(download_required_int64(view.column(1)).front() == 0);
        REQUIRE(view.column(2).type().id() == cudf::type_id::INT8);
        REQUIRE(download<int8_t>(view.column(2).head(), 1).front() == 0);
        REQUIRE(download_required_int64(view.column(3)).front() == 100);
      }
      input.reset();
      run.runner.finish();
      REQUIRE_FALSE(run.runner.completion.has_error());
    }
    REQUIRE(run.live.load() == 0);
  };
  SECTION("project key, sequence, kind and value") { check(""); }
  SECTION("missing value") { check("-missing", "Expected the complete Paimon schema"); }
  SECTION("shadow as key") { check("-alias", "Unexpected Paimon C++ writer layout"); }
  SECTION("wrong value ID") { check("-wrong-id", "Paimon field ID or physical type mismatch"); }
  SECTION("untyped INT32 kind") { check("-wrong-kind", "Incomplete Paimon C++ writer schema"); }
  SECTION("truncated Java layout") { check("-no-shadow", "Unexpected Paimon C++ writer layout"); }
  SECTION("NULL sequence") { check("-null-seq", {}, true); }
  SECTION("NULL kind") { check("-null-kind", {}, true); }
}

TEST_CASE("Paimon retries only before taking the scheduled MOR input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split =
    std::make_shared<append_split>(append_split{2,
                                                0,
                                                0,
                                                {{0, "o_orderkey", 0, 0, false},
                                                 {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                                                 {2147483645, "_VALUE_KIND", 0, 0, false, true},
                                                 {1, "o_custkey", 0, 0, true},
                                                 {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                                                {{(dir / "mor-a.parquet").string(), 1717, 51, 0},
                                                 {(dir / "mor-b.parquet").string(), 1698, 51, 0}},
                                                append_split::eligibility::merge,
                                                append_split::mapping::field_ids,
                                                4});
  auto layout = [split](size_t i) {
    if (i) throw std::logic_error("unexpected split");
    return merge_layout{{{split->files[0].path, 51, 2, 994}, {split->files[1].path, 51, 2, 994}},
                        {{{{0}, {1}}}}};
  };

  group_hooks budget;
  std::weak_ptr<uint64_t> storage;
  budget.reserve_resident = [&](uint64_t bytes) {
    auto token = std::make_shared<uint64_t>(bytes);
    storage    = token;
    return token;
  };
  SECTION("resident denial precedes descriptor access and failure returns backing")
  {
    physical_inputs inputs{split};
    auto const owners = split.use_count();
    size_t calls      = 0;
    auto bind         = [&](group_hooks hooks) {
      return make_append_source(
        inputs,
        42,
        17,
        limits,
        [](group_size const&) { return std::make_shared<int>(); },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {.merge = [&](size_t) -> merge_layout {
          ++calls;
          throw std::runtime_error("layout conversion");
        }},
        std::move(hooks));
    };
    group_hooks denied;
    denied.reserve_resident = [&](uint64_t) {
      // Denial must precede even a temporary copy of the split aliases.
      CHECK(split.use_count() == owners);
      return std::shared_ptr<void const>{};
    };
    REQUIRE_THROWS_AS(bind(denied), std::length_error);
    REQUIRE(calls == 0);
    REQUIRE_THROWS_WITH(bind(budget), "layout conversion");
    REQUIRE(calls == 1);
    REQUIRE(storage.expired());
  }
  SECTION("capacity in an earlier split cannot hide a malformed later descriptor")
  {
    auto second = std::make_shared<append_split>(*split);
    ++second->split_index;
    for (auto& file : second->files)
      file.path += ".other";
    auto const bad       = GENERATE(false, true);
    auto const run_limit = GENERATE(false, true);
    CAPTURE(bad, run_limit);
    if (run_limit) limits.files = 1;
    limits.device_bytes = 1;
    size_t calls        = 0;
    auto bind           = [&] {
      return make_append_source(
        {split, second},
        42,
        17,
        limits,
        [](group_size const&) { return std::make_shared<int>(); },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {.merge =
           [&](size_t i) {
             ++calls;
             auto const& files = (i == 0 ? split : second)->files;
             merge_layout result{{{files[0].path, 51, 2, 994}, {files[1].path, 51, 2, 994}},
                                           {{{{0}, {1}}}}};
             if (i && bad) result.groups.front().runs.back().front() = 0;
             return result;
           }},
        budget);
    };
    if (bad) {
      REQUIRE_THROWS_AS(bind(), std::invalid_argument);
    } else if (run_limit) {
      REQUIRE_THROWS_AS(bind(), merge_capacity_error);
    } else {
      REQUIRE_THROWS_AS(bind(), decode_capacity_error);
    }
    CHECK(calls == 2);
    CHECK(storage.expired());
  }
  SECTION("two complete MOR groups can be claimed before either worker finishes")
  {
    auto second = std::make_shared<append_split>(*split);
    ++second->split_index;
    for (auto& file : second->files)
      file.path += ".other";
    size_t layout_calls = 0;
    std::vector<std::weak_ptr<void const>> leases;
    auto source = make_append_source(
      {split, second},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        REQUIRE(g.files == 2);
        REQUIRE(g.reduction_bytes > 0);
        auto grant = std::make_shared<int>();
        leases.emplace_back(grant);
        return grant;
      },
      [](auto) {},
      [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
      {.merge =
         [split, second, &layout_calls](size_t i) {
           ++layout_calls;
           auto const& files = (i == 0 ? split : second)->files;
           return merge_layout{{{files[0].path, 51, 2, 994}, {files[1].path, 51, 2, 994}},
                               {{{{0}, {1}}}}};
         }},
      budget);
    REQUIRE(layout_calls == 2);
    REQUIRE_FALSE(storage.expired());
    {
      auto a = source.try_claim();
      auto b = source.try_claim();
      REQUIRE(std::holds_alternative<sm::preparation_job>(a));
      REQUIRE(std::holds_alternative<sm::preparation_job>(b));
      REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
      REQUIRE(leases.size() == 2);
      REQUIRE_FALSE(leases[0].expired());
      REQUIRE_FALSE(leases[1].expired());
    }
    REQUIRE(layout_calls == 2);
    REQUIRE(leases[0].expired());
    REQUIRE(leases[1].expired());
  }
  SECTION("a denied whole group retries in place and a discarded job returns the grant")
  {
    size_t requests = 0;
    std::weak_ptr<void const> live;
    auto make_source = [&] {
      return make_append_source(
        {split},
        42,
        17,
        limits,
        [&](group_size const& g) -> std::shared_ptr<void const> {
          REQUIRE(g.files == split->files.size());
          REQUIRE(g.device_bytes == limits.device_bytes);
          if (++requests == 1) return {};
          auto grant = std::make_shared<int>();
          live       = grant;
          return grant;
        },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {.merge = layout},
        budget);
    };
    auto const decode   = next_group(split->files, 4, limits, false, true);
    limits.device_bytes = decode.device_bytes + 2 * decoded_column_bytes(decode.rows) +
                          deduplicate_workspace(layout(0), limits.files) - 1;
    REQUIRE_THROWS_AS(make_source(), std::length_error);
    REQUIRE(requests == 0);
    ++limits.device_bytes;
    auto source = make_source();
    REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
    REQUIRE(live.expired());
    {
      auto job = source.try_claim();
      REQUIRE(std::holds_alternative<sm::preparation_job>(job));
      REQUIRE_FALSE(live.expired());
    }
    REQUIRE(live.expired());
    REQUIRE(requests == 2);
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    check_retry(launch, limits, split, {.merge = layout}, [](decoded_group const& result) {
      REQUIRE(result.source().merge_plan);
      REQUIRE(result.view().num_rows() == 102);
      auto keys = download<int64_t>(result.view().column(0).head(), 102);
      REQUIRE(keys.front() == 2);
      REQUIRE(keys.back() == 994);
      REQUIRE(std::equal(keys.begin(), keys.begin() + 51, keys.begin() + 51));
      REQUIRE(std::adjacent_find(keys.begin(), keys.begin() + 51, std::greater_equal<>{}) ==
              keys.begin() + 51);
      REQUIRE(result.view().column(2).type().id() == cudf::type_id::INT8);
    });
  }
}
#endif

#ifdef SIRIUS_PAIMON_DV
auto dv_test_split(std::vector<file> files)
{
  return std::make_shared<append_split>(
    append_split{4,
                 0,
                 0,
                 {{0, "o_orderkey", 0, 0, false},
                  {1, "o_custkey", 0, 0, true},
                  {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                  {2147483645, "_VALUE_KIND", 0, 0, false, true},
                  {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                 std::move(files),
                 append_split::eligibility::raw_dv,
                 append_split::mapping::field_ids,
                 2});
}

TEST_CASE("Paimon slices pruned DV runs without revisiting consumed descriptors",
          "[scan][paimon_append][paimon_dv_packed_runs]")
{
  using run = sirius::op::scan::lineage_domain::file_run;
  std::vector<run> input{{0, 4, 1}, {1, 6, 2}, {3, 9, 1}, {3, 0, 3}, {4, 2, 1}};
  SECTION("cuts, an empty descriptor and a new attempt")
  {
    for (int attempt = 0; attempt < 2; ++attempt) {
      dv_run_cursor cursor{input};
      REQUIRE(cursor.take(0, 2) == std::vector<run>{{0, 4, 1}, {1, 6, 2}});
      REQUIRE(cursor.remaining.size() == 3);
      REQUIRE(cursor.take(2, 1).empty());
      REQUIRE(cursor.remaining.size() == 3);
      REQUIRE(cursor.take(3, 2) == std::vector<run>{{0, 9, 1}, {0, 0, 3}, {1, 2, 1}});
      REQUIRE(cursor.remaining.empty());
    }
  }
  SECTION("interleaved files keep their original order within each slice")
  {
    std::swap(input.front(), input.back());
    dv_run_cursor cursor{input};
    REQUIRE(cursor.take(0, 2) == std::vector<run>{{1, 6, 2}, {0, 4, 1}});
    REQUIRE(cursor.take(2, 1).empty());
    REQUIRE(cursor.take(3, 2) == std::vector<run>{{1, 2, 1}, {0, 9, 1}, {0, 0, 3}});
  }
  SECTION("all pruned")
  {
    dv_run_cursor cursor{{}};
    REQUIRE(cursor.take(0, 2).empty());
    REQUIRE(cursor.take(2, 3).empty());
  }
}

TEST_CASE("Paimon prepares pruned DV runs across packed descriptor boundaries",
          "[scan][paimon_append][paimon_dv_packed_runs]")
{
  auto dir   = fs::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  auto input = [&](char const* name, int64_t rows) {
    auto path = dir / name;
    return file{path.string(), static_cast<int64_t>(fs::file_size(path)), rows, 0};
  };
  auto split = dv_test_split({input("dv-1536-1.parquet", 1536),
                              input("dv-1792-1.parquet", 1792),
                              input("dv-1792-8.parquet", 1792)});
  // A physical pack requires identical filter hints. Only the last file
  // has all-null gaps between its selected row groups.
  for (auto& f : split->files)
    f.pushdown_filter = filter_node{filter_node::op::is_not_null, 1, {}, {}};

  auto layout  = std::make_shared<read_layout>();
  layout->ends = {1, 2, 3};
  group_limits limits{3, 1 << 20, 8 << 20, 128 << 20, 1 << 20, 1 << 20};
  limits.handle_share = 2 * split->files.size();
  group_hooks hooks{};
  hooks.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; };
  keyed_read keyed{};
  int reads  = 0;
  keyed.read = [&](prepared_group const& g, sm::preparation_stop_token) {
    ++reads;
    REQUIRE(g.charge.files == 3);
    REQUIRE(g.first_file == 0);
    auto const& domain = *g.positions.domain();
    using run          = sirius::op::scan::lineage_domain::file_run;
    REQUIRE(
      domain.file_runs ==
      std::vector<run>{{0, 0, 1536}, {1, 0, 1792}, {2, 0, 512}, {2, 520, 504}, {2, 1032, 760}});
    std::vector<file_deletions> result;
    for (auto const& f : domain.files)
      result.push_back({f, no_deletions{}});
    return result;
  };
  auto source = make_packed_append_source(
    {split},
    42,
    17,
    limits,
    [](group_size const& g) { return std::make_shared<group_size>(g); },
    [](auto) {},
    [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
    hooks,
    keyed,
    layout);
  auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
  REQUIRE(prepared);
  REQUIRE(reads == 1);
}

TEST_CASE("Paimon DV pruning fits both mask allocations before scheduled decode",
          "[scan][paimon_append][paimon_dv_pruning_budget]")
{
  // Same schema as dv-a. Keys are physical row numbers. Each file has five groups
  // with boundaries 512,512+gap,1024,1024+gap. For gap=1 the custkeys are
  // 0,2,0,1,0. For gap=8 both gaps and key 5 in the first group are NULL.
  int64_t rows = 1792, gap = 1, threshold = 0;
  std::vector<int64_t> deleted{0, 600, 1100};
  std::vector<int> selected{0, 2, 4};
  size_t logical = 2062, aligned = 2304;
  bool restore       = true;
  bool omit_decision = false;
  SECTION("all groups pruned still require a DV decision and pass GPU split validation")
  {
    threshold = -1;
    selected.clear();
    logical = aligned = 0;
    restore           = false;
    omit_decision     = GENERATE(false, true);
  }
  SECTION("logical bytes exceed the original 2048") {}
  SECTION("logical bytes fit but separately rounded allocations do not")
  {
    gap     = 8;
    logical = 2046;
  }
  SECTION("two runs fit exactly")
  {
    threshold = 1;
    selected  = {0, 2, 3, 4};
    logical   = 2047;
    aligned   = 2048;
    restore   = false;
  }
  SECTION("three runs fit on a smaller file")
  {
    rows    = 1536;
    logical = 1774;
    aligned = 1792;
    restore = false;
  }
  SECTION("deletions only in the gaps cost nothing")
  {
    deleted = {512, 1024};
    logical = aligned = 0;
    restore           = false;
  }
  SECTION("contiguous groups need one run")
  {
    threshold = 2;
    selected  = {0, 1, 2, 3, 4};
    logical   = 2032;
    aligned   = 2048;
    restore   = false;
  }

  auto dir   = fs::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  auto path  = dir / ("dv-" + std::to_string(rows) + "-" + std::to_string(gap) + ".parquet");
  auto split = dv_test_split({{path.string(), static_cast<int64_t>(fs::file_size(path)), rows, 0}});
  split->files.front().pushdown_filter =
    gap == 8
      ? filter_node{filter_node::op::is_not_null, 1, {}, {}}
      : filter_node{
          filter_node::op::less_or_equal, 1, {{filter_literal::kind::bigint, threshold}}, {}};
  group_limits limits{1, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 1 << 20};
  auto const grant    = next_group(split->files, 2, limits, true);
  limits.device_bytes = grant.device_bytes;
  auto const budget   = grant.reduction_bytes - grant.delivery_bytes;
  REQUIRE(budget == (rows == 1792 ? 2048 : 1792));
  auto layout  = std::make_shared<read_layout>();
  layout->ends = {1};
  group_hooks hooks{};
  hooks.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; };
  keyed_read keyed{};
  int reads  = 0;
  keyed.read = [&](prepared_group const& g, sm::preparation_stop_token) {
    ++reads;
    REQUIRE(g.sources.front().row_group_indices == selected);
    if (omit_decision) return std::vector<file_deletions>{};
    std::vector<uint8_t> bits(grant.bitmap_bytes);
    for (auto i : deleted)
      bits.at(i / 8) |= 1u << (i % 8);
    std::vector<file_deletions> masks{{g.positions.domain()->files.at(0), std::move(bits)}};
    auto const bytes = measure_deletion_masks(g.positions, g.selected_rows, masks).device;
    REQUIRE(bytes == logical);
    if (bytes) {
      REQUIRE(rounded_device_bytes(bytes - g.selected_rows) +
                rounded_device_bytes(g.selected_rows) ==
              aligned);
    }
    return masks;
  };
  auto source = make_packed_append_source(
    {split},
    42,
    17,
    limits,
    [](group_size const& g) { return std::make_shared<group_size>(g); },
    [](auto) {},
    [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
    hooks,
    keyed,
    layout);
  if (omit_decision) {
    REQUIRE_THROWS_WITH(std::get<sm::preparation_job>(source.try_claim()).run({}),
                        "Missing Paimon DV decision");
    REQUIRE(reads == 1);
    return;
  }
  auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
  REQUIRE(reads == 1);
  size_t cursor = 0;
  auto step     = source.coalescer->advance(*prepared, cursor, 1);
  REQUIRE(step.batch);

  auto const validator = append_split_validator();
  if (selected.empty()) {
    auto identity = append_identity(*step.batch);
    REQUIRE(identity);
    REQUIRE(identity->raw_dv);
    REQUIRE(identity->files == 1);
    REQUIRE(identity->rows == 0);
    REQUIRE_THROWS_AS(validator->inspect({43, {}, {}}, *step.batch), std::invalid_argument);
  }
  sirius::op::scan::validate_split_for_gpu(42, {}, std::nullopt, *step.batch, *validator, 17, {});

  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  rmm::mr::limiting_resource_adaptor cap{cuda::mr::any_resource<cuda::mr::device_accessible>{mr},
                                         grant.reduction_bytes};
  auto decoded = decode_scheduled(*step.batch, 42, 17, stream, mr, {}, split.get());
  REQUIRE_FALSE(take_raw_decoded_rows(*step.batch));
  auto const& g = decoded->source();
  REQUIRE(g.charge.device_bytes == grant.device_bytes);
  REQUIRE(g.charge.reduction_bytes == grant.reduction_bytes);
  if (restore) selected = {0, 1, 2, 3, 4};
  REQUIRE(g.sources.front().row_group_indices == selected);
  REQUIRE(g.row_groups == selected.size());
  auto const positions = g.positions;
  auto masks           = decoded->take_deletions();
  auto raw             = decoded->view();
  auto visible =
    apply_deletion_vectors(sirius::op::scan::owning_table_view{std::move(decoded), raw},
                           positions,
                           std::move(masks),
                           {grant.bitmap_bytes, budget},
                           stream,
                           ::cuda::mr::device_resource_ref{cap});
  stream.synchronize();
  auto view = visible.view();
  if (selected.empty()) {
    REQUIRE(view.num_rows() == 0);
    REQUIRE(view.num_columns() == 2);
    REQUIRE(positions.domain()->files.at(0).identity == path.string());
    return;
  }
  auto ids    = download<int64_t>(view.column(0).head(), view.num_rows());
  auto values = download<int64_t>(view.column(1).head(), view.num_rows());
  std::vector<int64_t> expected, residual, actual;
  for (int64_t i = 0; i < rows; ++i) {
    if (std::find(deleted.begin(), deleted.end(), i) != deleted.end()) continue;
    auto marker = (i >= 512 && i < 512 + gap) ? 2 : (i >= 1024 && i < 1024 + gap);
    if (restore || marker <= threshold) expected.push_back(i);
    if (marker <= threshold && !(gap == 8 && i == 5)) residual.push_back(i);
  }
  REQUIRE(ids == expected);
  if (gap == 8) {
    REQUIRE(view.column(1).nullable());
    auto valid = download<cudf::bitmask_type>(view.column(1).null_mask(), (ids.size() + 31) / 32);
    for (size_t i = 0; i < ids.size(); ++i)
      if (valid.at(i / 32) & (1u << (i % 32))) actual.push_back(ids[i]);
  } else {
    for (size_t i = 0; i < ids.size(); ++i)
      if (values[i] <= threshold) actual.push_back(ids[i]);
  }
  CHECK(actual == residual);
  visible = {};
  stream.synchronize();
  CHECK(cap.get_allocated_bytes() == 0);
}

TEST_CASE("Paimon retries only before taking the scheduled DV input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split = dv_test_split(
    {{(dir / "dv-a.parquet").string(), 1366, 4, 0}, {(dir / "dv-b.parquet").string(), 1281, 3, 0}});

  SECTION("out-of-order raw DV tasks retain their own descriptor offsets, masks and grants")
  {
    limits.execution_slots   = 2;
    limits.preparation_depth = 2;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2};
    std::vector<uint64_t> reserved, returned;
    group_hooks hooks{};
    hooks.dv_capacity_bytes = 22;
    hooks.available         = [&] {
      return group_capacity{limits.host_bytes, limits.device_bytes, 2, 2, 22};
    };
    hooks.notify_prepared = [&](auto const& lease) {
      returned.push_back(*std::static_pointer_cast<uint64_t const>(lease));
    };
    keyed_read keyed{};
    keyed.scratch = [](size_t i, size_t offset) {
      REQUIRE(offset == 0);
      return 21 + i;
    };
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 1);
      return std::vector<file_deletions>{
        {g.positions.domain()->files.at(0),
         std::vector<uint8_t>{static_cast<uint8_t>(1 << g.first_file)}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        reserved.push_back(g.dv_bytes);
        if (reserved.size() == 1) return {};
        return std::make_shared<uint64_t>(g.dv_bytes);
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
    auto a     = std::get<sm::preparation_job>(source.try_claim());
    auto b     = std::get<sm::preparation_job>(source.try_claim()).run({});
    auto first = a.run({});
    REQUIRE(reserved == std::vector<uint64_t>{21, 21, 22});
    REQUIRE(returned == std::vector<uint64_t>{22, 21});
    rmm::cuda_stream stream;
    for (size_t i : {1, 0}) {
      size_t cursor = 0;
      auto batch    = source.coalescer->advance(i ? *b : *first, cursor, 1).batch;
      REQUIRE(batch);
      REQUIRE(append_identity(*batch)->files == 1);
      auto result = decode_scheduled(
        *batch, 42, 17, stream, cudf::get_current_device_resource_ref(), {}, split.get());
      auto const& data = result->source();
      REQUIRE(data.first_file == i);
      REQUIRE(data.positions.resolve(0) == std::pair<size_t, int64_t>{0, 0});
      REQUIRE(data.deletions.at(0).source.identity == split->files.at(i).path);
      REQUIRE(std::get<std::vector<uint8_t>>(data.deletions.at(0).mask).at(0) == (1 << i));
    }
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
  }

  SECTION("a packed DV read can shorten inside its first descriptor and resume the tail")
  {
    fixture tmp;
    auto seed = split->files.front();
    split->files.resize(1);
    for (int i = 1; i <= 2; ++i) {
      auto copy = seed;
      copy.path = (fs::path(tmp.dir) / std::to_string(i)).string();
      fs::copy_file(seed.path, copy.path);
      split->files.push_back(copy);
    }
    auto layout     = std::make_shared<read_layout>();
    layout->ends    = {2, 3};
    uint64_t chunks = 0;
    uint64_t footer = 0;
    std::vector<size_t> seen;
    auto build = [&] {
      return make_packed_append_source(
        {split},
        42,
        17,
        limits,
        [](auto const&) { return std::make_shared<int>(1); },
        [](auto) {},
        [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
        {.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; }},
        {.read =
           [&](prepared_group const& g, sm::preparation_stop_token) {
             REQUIRE(g.charge.files == 1);
             if (limits.handle_share == 6 && !g.first_file) {
               REQUIRE(g.attempted_files == 3);
               REQUIRE(std::string_view{g.shrink} == "workspace");
               REQUIRE(g.footer_bytes == footer);
             }
             seen.push_back(g.first_file);
             chunks = g.projected_chunks;
             footer = g.footer_bytes;
             return std::vector<file_deletions>{
               {g.positions.domain()->files.at(0), no_deletions{}}};
           }},
        layout);
    };
    auto advance = [](auto& source) {
      auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
      size_t cursor = 0;
      REQUIRE(source.coalescer->advance(*prepared, cursor, 1).batch);
    };
    limits.handle_share = 2;
    {
      auto single = build();
      advance(single);
    }
    REQUIRE(chunks > 0);
    seen.clear();
    limits.workspace_bytes = chunks;
    limits.handle_share    = 6;
    auto source            = build();
    for (int i = 0; i < 3; ++i)
      advance(source);
    REQUIRE(seen == std::vector<size_t>{0, 1, 2});
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
  }
  SECTION("reserve_prefix recheck refreshes DV scratch snapshot before re-claiming")
  {
    fixture tmp;
    auto third = split->files.back();
    third.path = (fs::path(tmp.dir) / "dv-c.parquet").string();
    fs::copy_file(split->files.back().path, third.path);
    split->files.push_back(std::move(third));
    limits.execution_slots   = 1;
    limits.preparation_depth = 1;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2, 3};
    uint64_t live_dv         = 30;
    std::vector<uint64_t> tried_dv;
    group_hooks hooks{};
    hooks.dv_capacity_bytes = 30;
    hooks.available         = [&] {
      return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1, live_dv};
    };
    keyed_read keyed{};
    keyed.scratch = [](size_t segment, size_t offset) -> uint64_t {
      REQUIRE(offset == 0);
      return segment == 0 ? 10 : (segment == 1 ? 12 : 25);
    };
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 1);
      REQUIRE(g.reserve_attempts == 2);
      REQUIRE(g.available.dv_bytes == 11);
      return std::vector<file_deletions>{{g.positions.domain()->files.at(0), no_deletions{}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        tried_dv.push_back(g.dv_bytes);
        if (tried_dv.size() == 1) {
          live_dv = 11;
          return {};
        }
        if (g.dv_bytes > live_dv) return {};
        return std::make_shared<uint64_t>(g.dv_bytes);
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
    size_t cursor = 0;
    REQUIRE(source.coalescer->advance(*prepared, cursor, 1).batch);
    REQUIRE(tried_dv == std::vector<uint64_t>{25, 10});
  }
  SECTION("high-survival DV mask fits within tight reduction_bytes and capped default resource")
  {
    limits.workspace_bytes = 1 << 20;
    auto const charge      = next_group(split->files, 2, limits, true);
    limits.device_bytes    = charge.device_bytes;
    auto layout            = std::make_shared<read_layout>();
    layout->ends           = {2};
    group_hooks hooks{};
    hooks.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; };
    keyed_read keyed{};
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 2);
      return std::vector<file_deletions>{
        {g.positions.domain()->files.at(0), std::vector<uint8_t>{1}},
        {g.positions.domain()->files.at(1), std::vector<uint8_t>{1}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [](group_size const& g) { return std::make_shared<group_size>(g); },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*prepared, cursor, 1);
    REQUIRE(step.batch);

    rmm::cuda_stream stream;
    auto const upstream_ref = cudf::get_current_device_resource_ref();
    cuda::mr::any_resource<cuda::mr::device_accessible> const upstream{upstream_ref};
    rmm::mr::limiting_resource_adaptor total_cap{upstream, charge.device_bytes};
    auto total_ref = ::cuda::mr::device_resource_ref{total_cap};
    struct stream_sync_guard {
      rmm::cuda_stream& s;
      ~stream_sync_guard() noexcept { s.synchronize(); }
    } sync_before_mr_teardown{stream};
    struct restore_device {
      cuda::mr::any_resource<cuda::mr::device_accessible> previous;
      ~restore_device() { cudf::set_current_device_resource(std::move(previous)); }
    } restore{cudf::set_current_device_resource(total_ref)};

    auto decoded = decode_scheduled(*step.batch, 42, 17, stream, total_ref, {}, split.get());
    // A hit can retire the decoded input before apply_deletion_vectors returns.
    auto const actual_charge = decoded->source().charge;
    REQUIRE(actual_charge.device_bytes == charge.device_bytes);
    rmm::mr::limiting_resource_adaptor dv_cap{
      cuda::mr::any_resource<cuda::mr::device_accessible>{total_ref},
      actual_charge.reduction_bytes};
    stream_sync_guard sync_before_dv_cap{stream};
    auto const raw_view  = decoded->view();
    auto masks           = decoded->take_deletions();
    auto const positions = decoded->source().positions;
    auto const mask_cap  = deletion_mask_bytes{
      actual_charge.bitmap_bytes, actual_charge.reduction_bytes - actual_charge.delivery_bytes};
    auto visible_out =
      apply_deletion_vectors(sirius::op::scan::owning_table_view{std::move(decoded), raw_view},
                             positions,
                             std::move(masks),
                             mask_cap,
                             stream,
                             ::cuda::mr::device_resource_ref{dv_cap});
    REQUIRE(dv_cap.get_allocated_bytes() <= actual_charge.reduction_bytes);
    auto delivered = visible_out.release(stream, total_ref);
    stream.synchronize();
    REQUIRE(delivered->num_rows() == 5);
    visible_out = {};
    delivered.reset();
    stream.synchronize();
    CHECK(dv_cap.get_allocated_bytes() == 0);
    CHECK(total_cap.get_allocated_bytes() == 0);

    auto check_compaction = [&](cudf::size_type rows, bool deletes) {
      CAPTURE(rows, deletes);
      file const synthetic{"/dv", 64 << 10, rows, 0};
      auto budget            = limits;
      budget.device_bytes    = 64 << 20;
      auto const grant       = next_group({&synthetic, 1}, 2, budget, true);
      auto const scratch_max = dv_compaction_scratch_bytes(rows);
      std::vector<int64_t> ids, expected;
      for (int i = 0; i < rows; ++i) {
        ids.push_back(i);
        if (!deletes || i % 8) expected.push_back(i);
      }
      std::vector<std::unique_ptr<cudf::column>> cols;
      {
        // Join earlier uploads before ids or cols can unwind on a later failure.
        stream_sync_guard uploads{stream};
        for (auto state : {cudf::mask_state::UNALLOCATED, cudf::mask_state::ALL_VALID}) {
          cols.push_back(cudf::make_fixed_width_column(
            cudf::data_type{cudf::type_id::INT64}, rows, state, stream, upstream_ref));
          REQUIRE(cudaMemcpyAsync(cols.back()->mutable_view().head(),
                                  ids.data(),
                                  rows * sizeof(int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.value()) == cudaSuccess);
        }
      }
      auto domain = std::make_shared<sirius::op::scan::lineage_domain>();
      domain->files.push_back({synthetic.path, rows});
      domain->file_runs.push_back({0, 0, rows});
      sirius::op::scan::row_lineage lineage{sirius::op::scan::row_position_state::identity, domain};
      std::vector<file_deletions> files{
        {domain->files.front(), std::vector<uint8_t>((rows + 7) / 8, deletes ? 1 : 0)}};

      rmm::mr::limiting_resource_adaptor output_cap{upstream, grant.reduction_bytes};
      rmm::mr::limiting_resource_adaptor scratch_cap{upstream, scratch_max};
      rmm::mr::statistics_resource_adaptor scratch_stats{
        cuda::mr::any_resource<cuda::mr::device_accessible>{
          ::cuda::mr::device_resource_ref{scratch_cap}}};
      stream_sync_guard sync{stream};
      {
        restore_device guard{
          cudf::set_current_device_resource(::cuda::mr::device_resource_ref{scratch_stats})};
        auto compacted = apply_deletion_vectors(
          sirius::op::scan::owning_table_view{std::make_unique<cudf::table>(std::move(cols))},
          lineage,
          std::move(files),
          {grant.bitmap_bytes, grant.reduction_bytes - grant.delivery_bytes},
          stream,
          ::cuda::mr::device_resource_ref{output_cap});
        stream.synchronize();
        REQUIRE(compacted.num_rows() == static_cast<cudf::size_type>(expected.size()));
        CHECK(download<int64_t>(compacted.view().column(0).head(), expected.size()) == expected);
        CHECK(output_cap.get_allocated_bytes() <= grant.reduction_bytes);
        CHECK((output_cap.get_allocated_bytes() > 0) == deletes);
        CHECK(scratch_cap.get_allocated_bytes() == 0);
        auto const peak = scratch_stats.get_bytes_counter().peak;
        CHECK((peak > 0) == deletes);
        CHECK(static_cast<uint64_t>(peak) <= scratch_max);
      }
      stream.synchronize();
      CHECK(output_cap.get_allocated_bytes() == 0);
      CHECK(scratch_cap.get_allocated_bytes() == 0);
    };
    // Cross a 256 B index allocation boundary and retain the multi-tile case.
    constexpr int index_block = 256 / sizeof(cudf::size_type);
    check_compaction(index_block, true);
    check_compaction(index_block + 1, true);
    check_compaction(index_block + 1, false);
    check_compaction(65536, true);
  }
  SECTION("fixed DV files have independent jobs and physical coordinates")
  {
    limits.handle_share = 2;
    scheduled_scan run;
    run.capacity = 2;
    auto held    = run.runner.make_hold();
    run.start(
      limits,
      {split},
      {},
      false,
      {.read = [held](prepared_group const& g, sm::preparation_stop_token) {
        if (!g.first_file) held->wait(10s);
        return std::vector<file_deletions>{{g.positions.domain()->files.at(0), no_deletions{}}};
      }});
    auto guard = run.runner.shutdown_guard();
    REQUIRE(held->await(10s));
    auto later = run.next();
    REQUIRE(append_identity(metadata(*later))->first_file == 1);
    held->release();
    auto earlier = run.next();
    REQUIRE(append_identity(metadata(*earlier))->first_file == 0);
    REQUIRE(run.live.load() == 2);
    later.reset();
    earlier.reset();
    run.runner.finish();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.live.load() == 0);
    REQUIRE(run.claims.load() == 2);
  }
  SECTION("a stopped DV reader distinguishes normal EOS, cancellation and read errors")
  {
    enum class outcome { eos, cancel, failure };
    auto const mode = GENERATE(outcome::eos, outcome::cancel, outcome::failure);
    CAPTURE(mode);
    scheduled_scan run;
    auto held  = run.runner.make_hold();
    auto error = std::make_exception_ptr(std::runtime_error("DV read failed"));
    auto reason =
      mode == outcome::cancel ? sm::stop_reason::user_cancel : sm::stop_reason::normal_eos;
    run.start(
      limits,
      {split},
      {},
      true,
      {.read = [held, mode, error](prepared_group const&,
                                   sm::preparation_stop_token stop) -> std::vector<file_deletions> {
        held->wait(10s);
        if (!stop.stop_requested()) throw std::logic_error("expected stopped DV reader");
        if (mode == outcome::failure) std::rethrow_exception(error);
        throw sirius::query_interrupted{};
      }});
    REQUIRE(held->await(10s));
    REQUIRE(run.requested_device.load() == next_group(split->files, 2, limits, true).device_bytes);
    run.runner.coordinator.request_stop(reason);
    held->release();
    run.runner.finish();
    REQUIRE(run.first_stop == reason);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
    REQUIRE(run.live.load() == 0);
    auto terminal = run.runner.completion.terminal_error();
    if (mode == outcome::eos) {
      REQUIRE_FALSE(terminal);
    } else if (mode == outcome::failure) {
      REQUIRE(terminal == error);
    } else {
      REQUIRE(terminal);
      REQUIRE_THROWS_AS(std::rethrow_exception(terminal), sirius::query_interrupted);
    }
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    auto read = [](prepared_group const& group, sm::preparation_stop_token) {
      auto const& files = group.positions.domain()->files;
      return std::vector<file_deletions>{{files.at(0), std::vector<uint8_t>{15}},
                                         {files.at(1), no_deletions{}}};
    };
    check_retry(launch, limits, split, {.read = read}, [](decoded_group const& result) {
      REQUIRE(result.view().num_rows() == 7);
      REQUIRE(download<int64_t>(result.view().column(0).head(), 7) ==
              std::vector<int64_t>{2, 6789, 186789, 3552389, 6789, 186789, 3552389});
      REQUIRE(result.source().positions.domain()->file_runs.size() == 2);
    });
  }
}
#endif
}  // namespace
#endif
