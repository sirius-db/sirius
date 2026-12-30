// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/bulk_read.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/owning_table_view.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "scan/paimon_append_test_fixture.hpp"
#include "sirius/message_exception.hpp"
#include "util/env_guard.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "compression/spill_compression.hpp"
#include "op/scan/paimon/append_scan.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_sort_key_sample.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <paimon/fs/file_system_factory.h>

#include <fstream>
#include <map>
#endif

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::paimon_parquet::append_test;
using namespace std::chrono_literals;

TEST_CASE("Paimon append fails before publication on claim errors",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  SECTION("late impossible file is rejected before scheduling")
  {
    f.limits.handle_share = 2;
    f.write(20);
    f.split->files.back().file_size = f.limits.compressed_bytes + 1;
    REQUIRE_THROWS_AS(run.start(f.limits, {f.split}), std::length_error);
    REQUIRE(run.claims.load() == 0);
    REQUIRE_FALSE(run.runner.owner.joinable());
  }
  auto check_claim_error = [&](std::exception_ptr error) {
    run.reserve_error = error;
    int notifications = 0;
    std::stop_callback observe(run.runner.completion.execution_stop_token(),
                               [&] { ++notifications; });
    run.start(f.limits, {f.split});
    run.runner.finish();
    REQUIRE(notifications == 1);
    REQUIRE(run.runner.completion.terminal_error() == error);
    REQUIRE(run.runner.completion.failure().cause ==
            sirius::transparent::late_failure_cause::other);
    REQUIRE(run.claims.load() == 1);
    REQUIRE(run.opened.load() == 0);
    REQUIRE(run.live.load() == 0);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
  };
  SECTION("limit")
  {
    check_claim_error(std::make_exception_ptr(std::length_error("query grant limit")));
  }
  SECTION("cancellation")
  {
    check_claim_error(std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled))));
  }
}

TEST_CASE("Paimon append rejects a relabeled publication under either contract",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  run.relabel = true;
  run.start(f.limits, {f.split});
  auto input       = run.next();
  auto const& info = metadata(*input);
  REQUIRE(info.contract_id() == 43);
  rmm::cuda_stream stream;
  for (auto contract : {42, 43})
    REQUIRE_THROWS_AS(
      decode_scheduled(info, contract, 17, stream, cudf::get_current_device_resource_ref(), {}),
      std::invalid_argument);
  input.reset();
  run.runner.finish();
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append resumes bounded groups without skipping files under pressure",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  for (int rows : {4021, 21, 2120, 202, 317})
    f.write(rows);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  scheduled_scan run;
  auto left  = std::make_shared<append_split>(*f.split);
  auto right = std::make_shared<append_split>(*f.split);
  left->files.resize(3);
  right->files.erase(right->files.begin(), right->files.begin() + 3);
  ++right->split_index;
  run.start(f.limits, {left, right});
  size_t unit = 0;
  for (size_t first : {0, 2, 3}) {
    auto input       = run.next();
    auto const& info = metadata(*input);
    REQUIRE(info.contract_id() == 42);
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 18, stream, mr, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(decode_scheduled(info, 43, 17, stream, mr, {}), std::invalid_argument);
    REQUIRE_FALSE(take_raw_decoded_rows(info));
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {});
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 17, stream, mr, {}), std::logic_error);
    REQUIRE(take_raw_decoded_rows(info).value() == append_identity(info).value().rows);
    input.reset();
    if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
    REQUIRE(run.live.load() == 1);
    const size_t count = first == 2 ? 1 : 2;
    REQUIRE(run.opened.load() == static_cast<int>(first + count));
    REQUIRE(batch->source().unit == unit++);
    REQUIRE(batch->source().split == (first == 3 ? right : left));
    REQUIRE(batch->source().first_file == (first == 3 ? 0 : first));
    REQUIRE(batch->source().charge.files == count);
    check_output(*batch, *f.split, first);
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon scheduled RAW exposes exact reader rows once after decode",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(3, "ZSTD", "i*2");
  auto& file   = f.split->files.front();
  file.mapping = {{f.split->fields[0], f.split->fields[0]},
                  {f.split->fields[1], f.split->fields[1]}};
  // Both keys fall inside the same row group's min/max. Only 2 occurs.
  auto const key = GENERATE(1, 2);
  CAPTURE(key);
  file.pushdown_filter =
    filter_node{filter_node::op::equal, 41, {{filter_literal::kind::bigint, key}}, {}};
  scheduled_scan run;
  run.start(f.limits, {f.split});
  auto input       = run.next();
  auto const& info = metadata(*input);
  REQUIRE_FALSE(take_raw_decoded_rows(info));
  rmm::cuda_stream stream;
  auto batch = decode_scheduled(info, 42, 17, stream, cudf::get_current_device_resource_ref(), {});
  stream.synchronize();
  auto const expected = key == 2 ? 1 : 0;
  REQUIRE(batch->view().num_rows() == expected);
  batch.reset();
  REQUIRE(append_identity(info).value().rows == 3);
  REQUIRE(take_raw_decoded_rows(info).value() == static_cast<uint64_t>(expected));
  REQUIRE_FALSE(take_raw_decoded_rows(info));
  input.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
}

TEST_CASE("Paimon publishes only settled claims and releases held work on stop",
          "[scan][paimon_append][paimon_append_schedule]")
{
  auto cancel = GENERATE(true, false);
  fixture f;
  f.write(50);
  f.write(60);
  f.limits.preparation_depth = 2;
  f.limits.execution_slots   = 2;
  scheduled_scan run;
  run.capacity      = 2;
  auto held         = run.runner.make_hold();
  run.before_settle = [held](size_t i) {
    if (i == 1)
      held->wait(10s);
    else if (!held->await(10s))
      throw std::runtime_error("Missing second Paimon ticket");
  };
  run.start(f.limits, {f.split}, {}, false, {}, true);
  auto guard = run.runner.shutdown_guard();
  auto a     = run.next();
  REQUIRE(append_identity(metadata(*a))->first_file == 0);
  REQUIRE(append_identity(metadata(*a))->files == 1);
  a.reset();
  if (cancel) run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
  held->release();
  if (!cancel) {
    auto b = run.next();
    REQUIRE(append_identity(metadata(*b))->first_file == 1);
    REQUIRE(append_identity(metadata(*b))->files == 1);
  }
  run.runner.finish();
  REQUIRE(run.runner.completion.has_error() == cancel);
  REQUIRE(run.live.load() == 0);
  REQUIRE_FALSE(run.published.try_acquire());
}

TEST_CASE("Paimon packed input bounds cover every file before any claim",
          "[scan][paimon_append][paimon_append_bounds]")
{
  fixture f;
  f.split->files = {{"/a", 1024, 4096, 4}, {"/b", 1024, 512, 4}, {"/c", 1024, 2048, 4}};
  auto layout    = std::make_shared<read_layout>();
  layout->ends   = {1, 2, 3};
  group_hooks hooks{};
  hooks.window      = 2;
  hooks.available   = [] { return group_capacity{}; };
  hooks.start_group = hooks.finish_group = [](auto const&) {};
  uint64_t rows                          = 4096 + 512 + 2048 + 512;
  // The middle file determines the minimum. Its 2036 host bytes cover
  // compressed data and footer. Never sum a workspace per file.
  uint64_t ratio = 8;
  SECTION("repacking must not count the workspace twice")
  {
    auto const pack = next_group(f.split->files, f.split->projection().size(), f.limits);
    REQUIRE(pack.files == 2);
    REQUIRE(pack.device_bytes >= ratio * pack.host_bytes);
    REQUIRE(pack.device_bytes < 2 * f.limits.workspace_bytes);
  }
  SECTION("only the decoded prefix")
  {
    f.split->projection_count = 1;
    ratio                     = 4;
  }
  SECTION("a zero lower bound stays zero")
  {
    f.split->files[1].row_count = 1;
    rows                        = 4096 + 1 + 2048 + 1;
    ratio                       = 0;
  }
  SECTION("reader predicate on a later file")
  {
    f.split->files.back().pushdown_filter = filter_node{filter_node::op::is_null, 41, {}, {}};
    rows                                  = 0;
  }
  SECTION("row group pruning")
  {
    hooks.range = append_range{41, 0, 12};
    rows        = 0;
  }
  bool registered       = false;
  hooks.register_bounds = [&](uint64_t, uint64_t, uint64_t, uint64_t, packed_bounds bounds) {
    REQUIRE_FALSE(registered);
    REQUIRE(bounds.device_per_host == ratio);
    REQUIRE(bounds.sort_live_rows == rows);
    registered = true;
  };
  make_packed_append_source(
    {f.split},
    42,
    17,
    f.limits,
    [](auto const&) { return std::make_shared<int>(1); },
    [](auto) {},
    [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
    hooks,
    {},
    layout);
  REQUIRE(registered);
}

TEST_CASE("Paimon full sort bound uses only required payload and a known capacity",
          "[scan][paimon_append][paimon_append_bounds]")
{
  packed_bounds const input{0, 5};
  constexpr uint64_t bytes = 5 * 8 * sizeof(int64_t);
  CHECK_FALSE(input.exceeds_sort_capacity(8, bytes));
  CHECK(input.exceeds_sort_capacity(8, bytes - 1));
  CHECK_FALSE(input.exceeds_sort_capacity(7, bytes - 1));
  CHECK_FALSE(input.exceeds_sort_capacity(8, 0));
  CHECK_FALSE(input.exceeds_sort_capacity(0, bytes - 1));
  CHECK_FALSE(packed_bounds{}.exceeds_sort_capacity(8, 1));
  packed_bounds const large{0, UINT64_MAX};
  CHECK(large.exceeds_sort_capacity(1, UINT64_MAX));
}

TEST_CASE("Paimon adaptive source retries a smaller group before the minimum or waiting",
          "[scan][paimon_append][paimon_append_schedule]")
{
  enum class race { narrower, minimum, pending };
  auto mode            = GENERATE(race::narrower, race::minimum, race::pending);
  const bool park      = mode == race::pending;
  const size_t denials = park ? 3 : (mode == race::minimum ? 2 : 1);
  CAPTURE(denials);
  fixture f;
  for (int i = 0; i < 36; ++i)
    f.write(100);
  f.limits.execution_slots   = 2;
  f.limits.preparation_depth = 2;
  f.limits.handle_share      = 32;
  auto layout                = std::make_shared<read_layout>();
  for (size_t i = 1; i <= f.split->files.size(); ++i)
    layout->ends.push_back(i);
  std::vector<size_t> attempts;
  std::weak_ptr<int> live;
  group_hooks hooks{};
  hooks.window   = 2;
  uint64_t floor = 0, sum = 0;
  for (auto const& file : f.split->files) {
    auto cost = file.file_size + footer_allowance(file, f.limits);
    floor     = std::max(floor, cost);
    sum += cost;
  }
  bool registered       = false;
  hooks.register_bounds = [&](uint64_t h, uint64_t, uint64_t, uint64_t, packed_bounds) {
    REQUIRE(h == floor);
    registered = true;
  };
  hooks.start_group = hooks.finish_group = [](auto const&) {};
  auto four =
    next_group(std::span{f.split->files}.first(4), f.split->projection().size(), f.limits);
  hooks.available = [&] {
    return group_capacity{attempts.size() == 1 ? four.host_bytes : f.limits.host_bytes,
                          f.limits.device_bytes,
                          hooks.window};
  };
  auto source = make_packed_append_source(
    {f.split},
    42,
    17,
    f.limits,
    [&](group_size const& g) -> std::shared_ptr<void const> {
      attempts.push_back(g.files);
      if (attempts.size() <= denials || !live.expired()) return {};
      auto token = std::make_shared<int>(1);
      live       = token;
      return token;
    },
    [](auto) {},
    [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
    hooks,
    {},
    layout);
  REQUIRE(registered);
  REQUIRE(source.coalescer->target_batch_bytes() == (sum + 3) / 4);
  if (park) REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
  size_t first = 0, unit = 0;
  do {
    auto claim = source.try_claim();
    if (!first) {
      REQUIRE(attempts.size() == denials + 1);
      REQUIRE(attempts.front() == 16);
      REQUIRE(attempts[1] == 4);
      if (denials >= 2) REQUIRE(attempts[2] == 1);
      if (park) REQUIRE(attempts.back() == attempts.front());
    }
    auto prepared = std::get<sm::preparation_job>(claim).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*prepared, cursor, 1);
    REQUIRE(step.finished);
    REQUIRE(step.batch);
    auto identity = append_identity(*step.batch).value();
    REQUIRE(identity.first_file == first);
    REQUIRE(identity.files == attempts.back());
    REQUIRE(identity.files > 0);
    REQUIRE(identity.unit == unit++);
    first += identity.files;
    REQUIRE_FALSE(live.expired());
    step.batch.reset();
    REQUIRE(live.expired());
  } while (!park && first < f.split->files.size());
  if (!park) {
    REQUIRE(first == f.split->files.size());
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
    return;
  }
  auto next = source.try_claim();
  std::stop_source stop;
  stop.request_stop();
  REQUIRE_THROWS_AS(
    std::get<sm::preparation_job>(next).run(sm::preparation_stop_token{stop.get_token()}),
    std::system_error);
  REQUIRE(live.expired());
}

TEST_CASE("Paimon append retries the unconsumed packed file after a workspace split",
          "[scan][paimon_append][paimon_append_schedule]")
{
  SECTION("workspace split rolls back unconsumed footer bytes")
  {
    fixture f;
    f.write(5000);
    f.write(5017);
    uint64_t workspace     = 0;
    uint64_t total_footers = 0;
    {
      auto group    = f.open();
      total_footers = group->footer_bytes;
      for (auto const& src : group->sources) {
        REQUIRE(src.row_group_indices.size() > 1);
        for (auto const& rg : src.metadata->row_groups)
          for (auto const& c : rg.columns)
            if (c.meta_data.path_in_schema.front() != "unused")
              workspace += c.meta_data.total_uncompressed_size;
      }
    }
    f.limits.workspace_bytes = workspace - 1;
    scheduled_scan run;
    run.start(f.limits, {f.split}, {}, false, {}, true);
    rmm::cuda_stream stream;
    uint64_t retained_footers = 0;
    for (size_t first = 0; first < 2; ++first) {
      auto input = run.next();
      auto batch = decode_scheduled(metadata(*input),
                                    42,
                                    17,
                                    stream,
                                    cudf::get_current_device_resource_ref(),
                                    {},
                                    f.split.get());
      REQUIRE(batch->source().charge.files == 1);
      REQUIRE(batch->source().first_file == first);
      REQUIRE(batch->source().unit == first);
      REQUIRE(std::string_view{batch->source().shrink} == (first == 0 ? "workspace" : "none"));
      REQUIRE(batch->source().footer_bytes > 0);
      REQUIRE(batch->source().footer_bytes < total_footers);
      retained_footers += batch->source().footer_bytes;
      check_output(*batch, *f.split, first);
      if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
    }
    REQUIRE(retained_footers == total_footers);
    run.runner.finish();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.opened.load() == 3);
    REQUIRE(run.live.load() == 0);
  }
  SECTION("schema split shortens before row-group pruning and rolls back footer bytes")
  {
    fixture f;
    f.write(5000);
    auto const& fields = f.split->fields;
    auto const same_mapping =
      std::vector<mapped_field>{{fields[0], fields[0]}, {fields[1], fields[1]}};
    f.split->files[0].schema_id = 2;
    f.split->files[0].mapping   = same_mapping;
    auto const first_footer     = f.open(0)->footer_bytes;
    auto const path             = (fs::path(f.dir) / "1_reordered.parquet").string();
    auto res                    = f.con.Query(
      "COPY (SELECT CASE WHEN i%5!=0 THEN (i%17-6)::DECIMAL(15,2) END AS v, i%13 AS k "
                         "FROM range(2051) t(i)) TO " +
      duckdb::Value(path).ToSQLString() +
      " (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 2048, FIELD_IDS {v:11,k:41})");
    if (res->HasError()) FAIL(res->GetError());
    f.split->files.push_back(
      {path, static_cast<int64_t>(fs::file_size(path)), 2051, 2, same_mapping});
    auto const second_footer = f.open(1)->footer_bytes;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2};
    group_hooks hooks{};
    hooks.window    = 2;
    hooks.range     = append_range{41, 0, 12};
    hooks.available = [&] { return group_capacity{f.limits.host_bytes, f.limits.device_bytes, 2}; };
    hooks.register_bounds = [](uint64_t, uint64_t, uint64_t, uint64_t, packed_bounds) {};
    hooks.start_group = hooks.finish_group = [](auto const&) {};
    auto source                            = make_packed_append_source(
      {f.split},
      42,
      17,
      f.limits,
      [](auto const&) { return std::make_shared<int>(1); },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      {},
      layout);
    rmm::cuda_stream stream;
    for (size_t first = 0; first < 2; ++first) {
      auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
      size_t cursor = 0;
      auto step     = source.coalescer->advance(*prepared, cursor, 1);
      REQUIRE(step.batch);
      auto batch = decode_scheduled(
        *step.batch, 42, 17, stream, cudf::get_current_device_resource_ref(), {}, f.split.get());
      REQUIRE(batch->source().first_file == first);
      REQUIRE(batch->source().charge.files == 1);
      REQUIRE(std::string_view{batch->source().shrink} == (first == 0 ? "schema" : "none"));
      REQUIRE(batch->source().footer_bytes == (first == 0 ? first_footer : second_footer));
      check_output(*batch, *f.split, first);
    }
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));

    f.write(100, "GZIP");
    f.split->files[2].schema_id = 2;
    f.split->files[2].mapping   = same_mapping;
    auto gzip_split             = std::make_shared<append_split>(*f.split);
    gzip_split->files           = {f.split->files[1], f.split->files[2]};
    auto gzip_layout            = std::make_shared<read_layout>();
    gzip_layout->ends           = {1, 2};
    group_hooks gzip_hooks      = hooks;
    gzip_hooks.window           = 1;
    gzip_hooks.available        = [&] {
      return group_capacity{f.limits.host_bytes, f.limits.device_bytes, 1};
    };
    std::weak_ptr<int> live;
    auto gzip_source = make_packed_append_source(
      {gzip_split},
      42,
      17,
      f.limits,
      [&](auto const&) {
        auto grant = std::make_shared<int>(1);
        live       = grant;
        return grant;
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      gzip_hooks,
      {},
      gzip_layout);
    auto first_prepared = std::get<sm::preparation_job>(gzip_source.try_claim()).run({});
    size_t cursor       = 0;
    auto first_step     = gzip_source.coalescer->advance(*first_prepared, cursor, 1);
    REQUIRE(first_step.batch);
    auto first_batch = decode_scheduled(*first_step.batch,
                                        42,
                                        17,
                                        stream,
                                        cudf::get_current_device_resource_ref(),
                                        {},
                                        gzip_split.get());
    REQUIRE(first_batch->source().first_file == 0);
    REQUIRE(first_batch->source().charge.files == 1);
    REQUIRE(std::string_view{first_batch->source().shrink} == "schema");
    REQUIRE(first_batch->source().footer_bytes == second_footer);
    check_output(*first_batch, *f.split, 1);

    auto second_job = std::get<sm::preparation_job>(gzip_source.try_claim());
    REQUIRE_THROWS_WITH(second_job.run({}), "Unsupported Paimon column chunk");
    REQUIRE(live.expired());
  }
}

TEST_CASE("Paimon independent reads finish in reverse order without losing a shortened tail",
          "[scan][paimon_append][paimon_append_schedule]")
{
  bool const packed = GENERATE(false, true);
  bool const cancel = GENERATE(false, true);
  CAPTURE(packed, cancel);
  fixture f;
  f.write(5000);
  f.write(5017);
  uint64_t chunks = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources)
      for (auto const& rg : src.metadata->row_groups)
        for (auto const& c : rg.columns)
          if (c.meta_data.path_in_schema.front() != "unused")
            chunks += c.meta_data.total_uncompressed_size;
  }
  auto left = std::make_shared<append_split>(*f.split);
  if (packed) f.limits.workspace_bytes = chunks - 1;
  f.write(12);
  auto right = std::make_shared<append_split>(*f.split);
  right->split_index += 2;
  right->files     = {f.split->files.back()};
  auto const grant = next_group(left->files, 2, f.limits);
  scheduled_scan run;
  run.capacity    = 2;
  auto held       = run.runner.make_hold();
  run.before_open = [held, left](std::string_view path) {
    if (path == left->files.front().path) held->wait(10s);
  };
  run.start(f.limits, {left, right}, {}, false, {}, packed);
  auto guard = run.runner.shutdown_guard();
  REQUIRE(run.max_g == grant.device_bytes);
  REQUIRE(run.max_h == grant.host_bytes);
  REQUIRE(run.window_host == 2 * grant.host_bytes);
  REQUIRE(held->await(10s));
  auto other = run.next();
  REQUIRE(append_identity(metadata(*other))->unit == 1);
  REQUIRE(run.starts.load() == 0);
  if (cancel) {
    run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
    held->release();
    other.reset();
    run.runner.finish();
    REQUIRE(run.runner.completion.has_error());
    REQUIRE(run.live.load() == 0);
    REQUIRE_FALSE(run.published.try_acquire());
    return;
  }
  held->release();
  auto first       = run.next();
  auto const& info = metadata(*first);
  REQUIRE(append_identity(info)->unit == 0);
  REQUIRE(info.preparation_bytes() == grant.host_bytes);
  REQUIRE(append_identity(info)->execution_bytes <= grant.device_bytes);
  if (packed) REQUIRE(run.pressure.try_acquire_for(10s));
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  {
    auto b = decode_scheduled(metadata(*other), 42, 17, stream, mr, {}, right.get());
    check_output(*b, *f.split, 2);
    auto a = decode_scheduled(info, 42, 17, stream, mr, {}, left.get());
    REQUIRE(a->source().charge.files == (packed ? 1 : 2));
    REQUIRE(a->source().granted_device == grant.device_bytes);
    REQUIRE(append_identity(info)->execution_bytes == a->source().charge.device_bytes);
    REQUIRE((append_identity(info)->execution_bytes < grant.device_bytes) == packed);
    REQUIRE(a->source().charge.decode_bytes() >= f.limits.workspace_bytes);
    check_output(*a, *f.split, 0);
  }
  if (packed) {
    auto tail = run.next();
    auto c    = decode_scheduled(metadata(*tail), 42, 17, stream, mr, {}, left.get());
    REQUIRE(c->source().first_file == 1);
    REQUIRE(c->source().unit == 2);
    check_output(*c, *f.split, 1);
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE_FALSE(run.published.try_acquire());
  REQUIRE(run.live.load() == 0);
  REQUIRE(run.starts.load() == (packed ? 3 : 2));
  REQUIRE(run.finishes.load() == run.starts.load());
  REQUIRE(run.opened.load() == (packed ? 4 : 3));
}

TEST_CASE("Paimon append prepares the next footer during device materialization",
          "[scan][paimon_append][paimon_append_schedule]")
{
  sirius::util::env_guard trace{"SIRIUS_PAIMON_TRACE", "/dev/null"};
  // The barrier proves worker progress. Only the other run measures overlap.
  bool const barrier = GENERATE(true, false);
  CAPTURE(barrier);
  fixture f;
  f.limits.handle_share = 2;
  f.write(5000);
  f.write(3111);
  rmm::cuda_stream stream;
  scheduled_scan run;
  using clock = std::chrono::steady_clock;
  clock::time_point allocation, footer, ready;
  std::thread::id worker, consumer;
  run.start(f.limits, {f.split}, [&](int i) {
    if (i == 2) {
      worker = std::this_thread::get_id();
      footer = clock::now();
    }
  });
  auto guard = run.runner.shutdown_guard();
  auto first = run.next();
  REQUIRE(run.pressure.try_acquire_for(10s));
  cancel_on_allocation mr{cudf::get_current_device_resource_ref(), {}};
  std::stop_callback pulse(mr.stop.get_token(), [&] {
    consumer     = std::this_thread::get_id();
    allocation   = clock::now();
    run.capacity = 2;
    run.wake();
    if (barrier && run.published.try_acquire_for(10s)) ready = clock::now();
  });
  auto a =
    decode_scheduled(metadata(*first), 42, 17, stream, ::cuda::mr::device_resource_ref{mr}, {});
  auto done = clock::now();
  if (barrier) {
    REQUIRE(ready != clock::time_point{});
    REQUIRE(footer < ready);
    REQUIRE(ready <= done);
  } else {
    REQUIRE(run.published.try_acquire_for(10s));
  }
  REQUIRE(worker != consumer);
  REQUIRE(allocation < footer);
  REQUIRE(run.live.load() == 2);
  auto second = run.out->connector->get_next_split();
  REQUIRE(second.has_value());
  auto b = decode_scheduled(metadata(**second), 42, 17, stream, mr.upstream, {});
  if (!barrier) {
    auto ns = [](auto t) -> int64_t {
      return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    };
    auto const& decode = a->source().metrics;
    REQUIRE(b->source().timings.size() == 1);
    auto const& prep = b->source().timings.front();
    REQUIRE(prep.begin <= ns(footer));
    REQUIRE(ns(footer) < prep.ready);
    REQUIRE(decode.decode_begin < decode.retired);
    REQUIRE(decode.retired <= done);
    // A scheduler can serialize both intervals. Report the intersection,
    // including zero, without imposing a wall-clock threshold on CI.
    auto const overlap =
      std::min(prep.ready, ns(decode.retired)) - std::max(prep.begin, ns(decode.decode_begin));
    std::cout << "paimon_append decode_begin_ns=" << ns(decode.decode_begin)
              << " retired_ns=" << ns(decode.retired) << " prepare_begin_ns=" << prep.begin
              << " prepare_ready_ns=" << prep.ready
              << " overlap_ns=" << std::max<int64_t>(0, overlap) << '\n';
  }
  check_output(*a, *f.split, 0);
  check_output(*b, *f.split, 1);
  a.reset();
  b.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon scheduled decode holds its exact grant through final delivery",
          "[scan][paimon_append][paimon_append_schedule][paimon_append_retirement]")
{
  fixture f;
  f.write(4097);  // Two full row groups and a tail.
  // Charge the two fixed-width columns once for decode and once for delivery.
  auto const& parquet   = f.split->files.front();
  auto const output     = 2 * decoded_column_bytes(parquet.row_count);
  f.limits.host_bytes   = parquet.file_size + footer_allowance(parquet, f.limits);
  f.limits.device_bytes = parquet.file_size + f.limits.workspace_bytes + output;
  f.limits.grant_limit  = f.limits.device_bytes + output;
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();

  auto deliver = [&](scheduled_scan& run) {
    run.start(f.limits, {f.split});
    auto input = run.next();
    REQUIRE(metadata(*input).preparation_bytes() == f.limits.host_bytes);
    auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
    input.reset();
    run.runner.finish();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.requested_device.load() == f.limits.grant_limit);
    REQUIRE(run.starts.load() == 1);
    REQUIRE(run.finishes.load() == 1);
    REQUIRE(run.live.load() == 1);
    check_output(*batch, *f.split, 0);
    return batch;
  };

  SECTION("one byte short fails before opening")
  {
    auto limits = f.limits;
    SECTION("host") { --limits.host_bytes; }
    SECTION("decode") { --limits.device_bytes; }
    SECTION("decode plus delivery") { --limits.grant_limit; }
    scheduled_scan denied;
    REQUIRE_THROWS_AS(denied.start(limits, {f.split}), std::length_error);
    REQUIRE(denied.claims.load() == 0);
    REQUIRE(denied.opened.load() == 0);
  }
  SECTION("cancellation after taking the input cannot replay it even with a fresh token")
  {
    scheduled_scan cancelled;
    cancelled.start(f.limits, {f.split});
    auto input       = cancelled.next();
    auto const& info = metadata(*input);
    cancel_on_allocation stop{mr, {}};
    try {
      decode_scheduled(info,
                       42,
                       17,
                       stream,
                       ::cuda::mr::device_resource_ref{stop},
                       sm::preparation_stop_token{stop.stop.get_token()});
      FAIL("Cancelled decode returned a batch");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
    REQUIRE(stop.stop.stop_requested());
    REQUIRE_THROWS_WITH(decode_scheduled(info, 42, 17, stream, mr, {}),
                        "Paimon group already consumed");
    cancelled.runner.finish();
    REQUIRE(cancelled.starts.load() == 1);
    REQUIRE(cancelled.finishes.load() == 1);
    REQUIRE(cancelled.live.load() == 0);
  }
  SECTION("an unconfirmed delivery copy retains both the source and grant")
  {
    scheduled_scan run;
    auto batch                                    = deliver(run);
    std::weak_ptr<cucascade::io::datasource> file = batch->source().sources.front().datasource;
    auto view                                     = batch->view();
    sirius::op::scan::owning_table_view consumer{std::move(batch), view};
    namespace detail = sirius::op::scan::detail;
    {
      auto const cleanup = GENERATE(false, true);
      CAPTURE(cleanup);
      detail::read_retirement_test_hooks hooks(
        cleanup ? std::optional{detail::read_checkpoint::COPY} : std::nullopt, true);
      REQUIRE_THROWS_AS(consumer.release(stream, mr), sirius::unjoined_gpu_work);
      REQUIRE(hooks.checkpoint_reached == cleanup);
      auto const* retained = hooks.retained.get<detail::table_copy_state>();
      REQUIRE(retained != nullptr);
      REQUIRE(retained->source != nullptr);
      REQUIRE(retained->output != nullptr);
      REQUIRE_FALSE(file.expired());
      REQUIRE(run.live.load() == 1);
    }
    // The test hook only exposes retained storage after a real stream join.
    REQUIRE(file.expired());
    REQUIRE(run.live.load() == 0);
  }

  // The copy runs after both preparation and the running slot have drained.
  scheduled_scan run;
  auto batch = deliver(run);
  auto view  = batch->view();
  sirius::op::scan::owning_table_view consumer{std::move(batch), view};
  auto copy = consumer.release(stream, mr);
  REQUIRE(run.live.load() == 0);
  REQUIRE(copy->num_columns() == 2);
  check_fixture_rows(copy->view(), *f.split, 0, 1);
}

TEST_CASE("Paimon append retires a stopped job and late device failure before reopening",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(4097);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  {
    scheduled_scan run;
    SECTION("stop while opening the file")
    {
      f.write(279);
      auto held = run.runner.make_hold();
      run.start(f.limits, {f.split}, [held](int) { held->wait(10s); }, true);
      REQUIRE(held->await(10s));
      run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
      auto cancellation = run.runner.completion.terminal_error();
      held->release();
      run.runner.finish();
      REQUIRE(run.opened.load() == 1);
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(cancellation != nullptr);
      REQUIRE(run.runner.completion.terminal_error() == cancellation);
      REQUIRE(run.first_stop == sm::stop_reason::user_cancel);
    }
    SECTION("later metadata fails while the first output is borrowed")
    {
      auto const cancel = GENERATE(false, true);
      CAPTURE(cancel);
      f.write(279);
      f.limits.handle_share = 2;
      auto held             = run.runner.make_hold();
      run.capacity          = 2;
      run.before_open       = [held, second = f.split->files.back().path](std::string_view path) {
        if (path == second) {
          held->wait(10s);
          throw std::runtime_error("second Paimon footer");
        }
      };
      run.start(f.limits, {f.split});
      auto guard = run.runner.shutdown_guard();
      auto input = run.next();
      auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
      input.reset();
      std::weak_ptr<cucascade::io::datasource> file = batch->source().sources.front().datasource;
      REQUIRE(held->await(10s));
      REQUIRE(run.live.load() == 2);
      std::exception_ptr cancellation;
      if (cancel) {
        run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
        cancellation = run.runner.completion.terminal_error();
        REQUIRE(cancellation != nullptr);
        REQUIRE_THROWS_AS(std::rethrow_exception(cancellation), sirius::query_interrupted);
      }
      held->release();
      run.runner.finish();
      REQUIRE(run.runner.coordinator.snapshot().phase ==
              sm::preparation_coordinator::lifecycle::quiescent);
      REQUIRE(run.runner.completion.has_error());
      if (cancel) {
        REQUIRE(run.runner.completion.terminal_error() == cancellation);
      } else {
        REQUIRE(run.runner.completion.failure().detail == "second Paimon footer");
      }
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(run.starts.load() == 1);
      REQUIRE(run.finishes.load() == 1);
      REQUIRE_FALSE(file.expired());
      REQUIRE(run.live.load() == 1);
      check_output(*batch, *f.split, 0);
      batch.reset();
      REQUIRE(file.expired());
      REQUIRE(run.live.load() == 0);
      f.limits.handle_share = 4;
    }
    SECTION("throw after the device read")
    {
      run.start(f.limits, {f.split});
      auto input       = run.next();
      namespace detail = sirius::op::scan::detail;
      detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
      REQUIRE_THROWS_AS(decode_scheduled(metadata(*input), 42, 17, stream, mr, {}),
                        rmm::out_of_memory);
      REQUIRE_FALSE(take_raw_decoded_rows(metadata(*input)));
      REQUIRE(hooks.checkpoint_reached);
      run.runner.finish();
    }
    REQUIRE(run.live.load() == 0);
  }
  scheduled_scan retry;
  retry.start(f.limits, {f.split});
  auto input = retry.next();
  auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
  check_output(*batch, *f.split, 0);
  retry.runner.finish();
  REQUIRE_FALSE(retry.runner.completion.has_error());
}

TEST_CASE("Paimon append rejects an over-VRAM projection and recovers after bounded OOM",
          "[.][paimon_append_over_vram]")
{
  auto path = std::getenv("SIRIUS_TEST_PAIMON_WIDE_FILE");
  REQUIRE(path != nullptr);
  REQUIRE(fs::path(path).is_absolute());
  fixture f;
  auto const encoded = fs::file_size(path);
  REQUIRE(encoded <= f.limits.compressed_bytes);
  // Read only the footer. The successful narrow decode also checks all declared
  // fields against the file and verifies every row in the projected column.
  auto shape = f.con.Query("SELECT * FROM read_parquet(" +
                           duckdb::Value(std::string(path)).ToSQLString() + ") LIMIT 0");
  if (shape->HasError()) FAIL(shape->GetError());
  auto const width = shape->ColumnCount();
  REQUIRE(width > 1);
  constexpr int64_t rows        = 4LL << 20;
  constexpr size_t column_bytes = rows * sizeof(int64_t);
  // Generator covers devices up to 16 GiB with two extra columns for rounding.
  REQUIRE(width <= (16ULL << 30) / column_bytes + 2);
  size_t available{}, total{};
  REQUIRE(cudaMemGetInfo(&available, &total) == cudaSuccess);
  CAPTURE(encoded, width, rows, total, available, width * column_bytes, f.limits.device_bytes);
  REQUIRE(width * column_bytes > total);
  f.split->fields.clear();
  for (size_t i = 0; i < width; ++i)
    f.split->fields.push_back({static_cast<int32_t>(i), "c" + std::to_string(i), 0, 0, false});
  f.split->files.push_back({path, static_cast<int64_t>(encoded), rows, f.split->schema_id});
  {
    scheduled_scan denied;
    REQUIRE_THROWS_WITH(denied.start(f.limits, {f.split}), "Paimon file exceeds decode budget");
    REQUIRE(denied.claims.load() == 0);
    REQUIRE(denied.opened.load() == 0);
    REQUIRE(denied.live.load() == 0);
  }

  // Bound explicit read/output allocations, not CUDA-wide usage or cuDF scratch.
  // Track below the cap so a rejected allocation cannot inflate the observed peak.
  f.split->projection_count = 1;
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  for (bool limited : {true, false}) {
    auto const limit = limited ? column_bytes / 2 : f.limits.device_bytes;
    rmm::mr::statistics_resource_adaptor stats{
      cuda::mr::any_resource<cuda::mr::device_accessible>{mr}};
    rmm::mr::limiting_resource_adaptor cap{
      cuda::mr::any_resource<cuda::mr::device_accessible>{::cuda::mr::device_resource_ref{stats}},
      limit};
    // A generic OOM (for example in cuDF scratch) is not evidence of hitting this cap.
    std::atomic<size_t> rejected{};
    rmm::mr::failure_callback_resource_adaptor<> observed{
      cuda::mr::any_resource<cuda::mr::device_accessible>{::cuda::mr::device_resource_ref{cap}},
      [&](size_t bytes, void*) {
        rejected = bytes;
        return false;  // Propagate the original failure without retrying.
      },
      nullptr};
    scheduled_scan run;
    run.start(f.limits, {f.split});
    auto guard = run.runner.shutdown_guard();
    auto input = run.next();
    auto read  = [&] {
      return decode_scheduled(
        metadata(*input), 42, 17, stream, ::cuda::mr::device_resource_ref{observed}, {});
    };
    CAPTURE(limited, limit, run.requested_device.load());
    if (limited) {
      REQUIRE_THROWS_AS(read(), rmm::out_of_memory);
      REQUIRE(rejected.load() > limit);
      REQUIRE_THROWS_WITH(read(), "Paimon group already consumed");
    } else {
      auto batch = read();
      REQUIRE(rejected.load() == 0);
      REQUIRE(batch->source().row_groups == 4);
      REQUIRE(batch->view().num_columns() == 1);
      auto keys = download_required_int64(batch->view().column(0));
      REQUIRE(keys.size() == rows);
      for (int64_t i = 0; i < rows; ++i)
        if (keys[i] != i / (rows / 4)) FAIL("Incorrect wide input at row " << i);
    }
    input.reset();
    run.runner.finish();
    stream.synchronize();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.starts.load() == 1);
    REQUIRE(run.finishes.load() == 1);
    REQUIRE(run.live.load() == 0);
    REQUIRE(cap.get_allocated_bytes() == 0);
    REQUIRE(stats.get_bytes_counter().value == 0);
    auto const peak = static_cast<size_t>(stats.get_bytes_counter().peak);
    std::cout << "paimon_append encoded=" << encoded << " full_payload=" << width * column_bytes
              << " cuda_total=" << total << " cuda_free_before=" << available
              << " decode_budget=" << f.limits.device_bytes
              << " grant=" << run.requested_device.load() << " explicit_limit=" << limit
              << " explicit_peak=" << peak << " rejected_bytes=" << rejected.load() << '\n';
    REQUIRE(peak <= limit);
    if (!limited) REQUIRE(peak >= column_bytes);
  }
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
auto native_append_plan(fs::path const& root)
{
  namespace scan = sirius::op::scan;
  sirius::test::load_paimon_modules();
  std::ifstream schema(root / "schema/schema-0");
  REQUIRE(schema.good());
  std::ostringstream json;
  json << schema.rdbuf();
  scan::paimon_read_metadata binding{root.string(), "main", json.str(), 0, 2, {}};
  auto local = paimon::FileSystemFactory::Get("local", binding.path, {});
  REQUIRE(local.ok());
  scan::paimon_planning_environment environment{
    std::make_shared<int>(1),
    std::move(local).value(),
    {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
    [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); }};
  auto plan = scan::plan_paimon_append(binding, {0, 1}, environment, {});
  REQUIRE(plan->admission == scan::paimon_append_plan::decision::raw);
  REQUIRE(plan->snapshot_id == 2);
  REQUIRE(plan->raw_splits.size() == 1);
  REQUIRE(plan->descriptor(0));
  REQUIRE(plan->raw_splits.front()->files.size() == 2);
  return plan;
}

TEST_CASE("Native Append full sort charges the gathered BIGINT and DECIMAL64",
          "[scan][paimon_append][paimon_append_bounds]")
{
  namespace op = sirius::op;
  namespace pl = sirius::pipeline;
  using sirius::logical_type;
  auto plan = native_append_plan(sirius::test::paimon_reference_db() / "append_basic");
  struct restore_spill {
    sirius::compression::spill_compression_settings saved =
      sirius::compression::get_spill_compression_settings();
    ~restore_spill() { sirius::compression::set_spill_compression_settings(saved); }
  } restore;
  sirius::compression::set_spill_compression_settings({});

  // Snapshot 2 has files of three and one rows, including a null amount.
  // Four output rows plus at least one live input row cost 5 * 2 * 8 bytes.
  auto const& files = plan->raw_splits.front()->files;
  REQUIRE(std::min(files[0].row_count, files[1].row_count) == 1);
  REQUIRE(files[0].row_count + files[1].row_count == 4);
  auto check = [&](uint64_t capacity, uint64_t sample_bytes = 0) {
    auto reader = make_append_scan(
      plan,
      42,
      {2, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
      [](group_size const&) -> std::shared_ptr<void const> {
        throw std::logic_error("unexpected group");
      },
      17,
      [](auto) {},
      2,
      [capacity](auto...) { return capacity; },
      [](auto const&) {},
      [](auto const&) {},
      [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); },
      [] { return group_capacity{}; });
    op::scan::sirius_gpu_scan_operator scan(
      {logical_type::make(sirius::type_id::BIGINT), logical_type::make_decimal(12, 2)},
      4,
      reader,
      42);
    REQUIRE(scan.normalization_targets().at(1) == cudf::data_type(cudf::type_id::DECIMAL64, -2));
    op::sirius_physical_order order(scan.types, {}, {0, 1}, 4);
    cucascade::shared_data_repository repo;
    op::sirius_physical_sort_sample sample(&order, op::split_equal_keys::no, sample_bytes);
    op::sirius_physical_sort_key_sample keys(&order, sample.key_sample());
    auto pipe = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    pl::sirius_pipeline_build_state build;
    build.add_pipeline_operator(*pipe, keys);
    build.add_pipeline_operator(*pipe, order);
    build.add_pipeline_operator(*pipe, scan);
    pipe->is_ready();
    auto port          = std::make_unique<op::sirius_physical_operator::port>();
    port->type         = op::MemoryBarrierType::PIPELINE;
    port->src_pipeline = pipe;
    port->repo         = &repo;
    sample.add_port("input", std::move(port));
    keys.add_next_port_after_sink({&sample, "input"});
    check_append_sort_capacity(*pipe);
  };
  check(80);
  check(79, 1);
  REQUIRE_THROWS_WITH(check(79), "Paimon full sort exceeds GPU and HOST capacity of 79 bytes");
  sirius::compression::set_spill_compression_settings({.enabled = true});
  check(79);
}

void check_native_append_snapshot(fs::path const& root, bool require_multiple_groups)
{
  auto plan = native_append_plan(root);
  // Fixed scheduling copies the paths and one shared pointer per input, not
  // the underlying files or their mappings. Test admission without GPU work.
  uint64_t paths = 0;
  for (auto const& f : plan->raw_splits.front()->files) {
    std::string copy(f.path);
    paths += sizeof(copy) + string_copy_heap_bytes(copy);
  }
  auto const fixed = paths + sizeof(plan->raw_splits.front());
  std::weak_ptr<void const> storage;
  uint64_t peak = 0, live_bytes = 0;
  auto bind_fixed = [&](uint64_t available) {
    return make_append_scan(
      plan,
      42,
      {2, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
      [](group_size const&) -> std::shared_ptr<void const> {
        throw std::logic_error("unexpected group");
      },
      17,
      [](auto) {},
      2,
      [&](uint64_t, uint64_t, uint64_t, uint64_t bytes, uint64_t k) {
        REQUIRE(k == 0);
        REQUIRE_FALSE(storage.expired());
        REQUIRE(live_bytes == 0);
        live_bytes = bytes;
        return uint64_t{0};
      },
      [](auto const&) {},
      [](auto const&) {},
      [&](uint64_t bytes) -> std::shared_ptr<void const> {
        REQUIRE(peak == 0);
        peak = bytes;
        if (bytes > available) return {};
        auto lease = std::make_shared<uint64_t>(bytes);
        storage    = lease;
        return lease;
      });
  };
  {
    auto reader = bind_fixed(UINT64_MAX);
    REQUIRE(peak >= fixed);
    REQUIRE(live_bytes == fixed);
    REQUIRE_FALSE(storage.expired());
  }
  REQUIRE(storage.expired());
  auto const required = peak;
  peak = live_bytes = 0;
  REQUIRE_THROWS_AS(bind_fixed(required - 1), std::length_error);
  REQUIRE(peak == required);
  REQUIRE(live_bytes == 0);

  using row = std::pair<int64_t, std::optional<int64_t>>;
  std::vector<row> physical_rows;
  if (require_multiple_groups) {
    duckdb::DuckDB db{nullptr};
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    duckdb::Connection con{db};
    for (auto const& file : plan->raw_splits.front()->files) {
      CAPTURE(file.path);
      auto info =
        con.Query("SELECT count(DISTINCT row_group_id) FROM parquet_metadata(" +
                  duckdb::Value(file.path).ToSQLString() + ") WHERE row_group_num_rows > 0");
      REQUIRE(info != nullptr);
      REQUIRE_FALSE(info->HasError());
      auto chunk = info->Fetch();
      REQUIRE_FALSE(info->HasError());
      REQUIRE(chunk != nullptr);
      REQUIRE(chunk->ColumnCount() == 1);
      REQUIRE(chunk->size() == 1);
      auto const value = chunk->GetValue(0, 0);
      REQUIRE_FALSE(value.IsNull());
      auto const count = value.GetValue<int64_t>();
      auto tail        = info->Fetch();
      REQUIRE_FALSE(info->HasError());
      REQUIRE((!tail || tail->size() == 0));
      REQUIRE(count > 1);
      // Independent physical order, before the SQL multiset comparison.
      auto data = con.Query(
        "SELECT file_row_number, k, CAST(v * 100 AS BIGINT) "
        "FROM read_parquet(" +
        duckdb::Value(file.path).ToSQLString() +
        ", file_row_number=true) AS t(k, v) ORDER BY file_row_number");
      REQUIRE(data != nullptr);
      REQUIRE_FALSE(data->HasError());
      int64_t offset = 0;
      while (auto rows = data->Fetch()) {
        if (!rows->size()) break;
        for (size_t i = 0; i < rows->size(); ++i) {
          REQUIRE(rows->GetValue(0, i).GetValue<int64_t>() == offset);
          auto price = rows->GetValue(2, i);
          physical_rows.emplace_back(
            rows->GetValue(1, i).GetValue<int64_t>(),
            price.IsNull() ? std::nullopt : std::optional{price.GetValue<int64_t>()});
          ++offset;
        }
      }
      REQUIRE_FALSE(data->HasError());
      REQUIRE(offset == file.row_count);
    }
  }

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto const* space = memory.get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  rmm::cuda_stream stream;
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  bool const bulk = GENERATE(false, true);
  if (bulk) registration = sirius::io::bulk_read_registration(*ctx);
  for (uint64_t generation : {17, 18}) {
    std::weak_ptr<void const> live;
    int starts = 0, ends = 0;
    bool registered = false;
    {
      auto reader = make_append_scan(
        plan,
        42,
        {2, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
        [&](group_size const& g) {
          REQUIRE(registered);
          REQUIRE(g.files == 2);
          auto lease = std::make_shared<group_size>(g);
          live       = lease;
          return lease;
        },
        generation,
        [](auto) {},
        2,
        [&](uint64_t h, uint64_t g, uint64_t window, uint64_t resident, uint64_t k) {
          REQUIRE(k == 0);
          REQUIRE(h > 0);
          REQUIRE(g > 0);
          REQUIRE(window == 2 * h);
          REQUIRE(resident == fixed);
          registered = true;
          return uint64_t{0};
        },
        [&](auto const& lease) {
          REQUIRE(lease == live.lock());
          ++starts;
        },
        [&](auto const& lease) {
          if (lease == live.lock()) ++ends;
        },
        [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); });
      auto source = reader->make_preparation_source([ctx](std::string_view) { return ctx; });
      auto claim  = source.try_claim();
      auto input  = std::get<sm::preparation_job>(claim).run({});
      REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
      size_t cursor = 0;
      auto step     = source.coalescer->advance(*input, cursor, 1);
      REQUIRE(step.finished);
      REQUIRE(step.batch);
      REQUIRE(append_identity(*step.batch).value().scan_id == generation);
      REQUIRE(starts == 0);
      if (generation == 17) {
        std::stop_source cancel;
        cancel.request_stop();
        REQUIRE_THROWS_AS(
          reader->materialize_metadata_to_table(
            *step.batch, *space, stream, false, nullptr, {}, {1, 0, cancel.get_token()}),
          std::system_error);
        REQUIRE(starts == 0);
        REQUIRE(ends == 0);
      } else {
        auto output = reader->materialize_metadata_to_table(*step.batch, *space, stream);
        REQUIRE(starts == 1);
        REQUIRE(ends == 1);
        REQUIRE_FALSE(live.expired());
        REQUIRE(output.lineage_record);
        auto const& lineage = *output.lineage_record;
        auto const ordinals = lineage.ordinals_on(stream);
        auto const& files   = plan->raw_splits.front()->files;
        REQUIRE(lineage.domain()->files.size() == files.size());
        size_t pos = 0;
        for (size_t j = 0; j < files.size(); ++j) {
          REQUIRE(lineage.domain()->files[j].identity == files[j].path);
          for (int64_t i = 0; i < files[j].row_count; ++i) {
            REQUIRE(lineage.resolve(ordinals.at(pos)) == std::pair{j, i});
            ++pos;
          }
        }
        REQUIRE(pos == ordinals.size());
        auto table = reader->post_filter_and_project(std::move(output), *space, stream);
        stream.synchronize();
        REQUIRE(live.expired());
        auto view = table->view();
        REQUIRE(view.num_rows() == 4);
        REQUIRE(view.num_columns() == 2);
        REQUIRE(view.column(1).type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
        auto keys  = download_required_int64(view.column(0));
        auto cents = download<int64_t>(view.column(1).head(), 4);
        REQUIRE(view.column(1).nullable());
        auto valid = download<cudf::bitmask_type>(view.column(1).null_mask(), 1)[0];
        std::vector<row> rows;
        for (size_t i = 0; i != 4; ++i)
          rows.emplace_back(keys[i], valid & (1u << i) ? std::optional{cents[i]} : std::nullopt);
        if (require_multiple_groups) REQUIRE(rows == physical_rows);
        std::sort(rows.begin(), rows.end());
        REQUIRE(rows == decltype(rows){{1, 1000}, {1, 1000}, {2, std::nullopt}, {3, 500}});
        REQUIRE_THROWS_AS(reader->materialize_metadata_to_table(*step.batch, *space, stream),
                          std::logic_error);
        REQUIRE(starts == 1);
        REQUIRE(ends == 1);
      }
    }
    REQUIRE(live.expired());
  }
}

TEST_CASE("Native Append delivers the bound SDK snapshot after cancellation",
          "[scan][paimon_append][paimon_native_append]")
{
  check_native_append_snapshot(sirius::test::paimon_reference_db() / "append_basic", false);
}

TEST_CASE("Native Append delivers multiple row groups from an SDK plan",
          "[.][paimon_native_multi_rg]")
{
  auto const* root = std::getenv("SIRIUS_TEST_PAIMON_MULTI_RG_ROOT");
  REQUIRE(root != nullptr);
  REQUIRE(fs::path(root).is_absolute());
  check_native_append_snapshot(root, true);
}

#if defined(SIRIUS_PAIMON_DV) && defined(SIRIUS_PAIMON_MOR)
using partition_row   = std::vector<std::optional<int64_t>>;
using partition_route = sirius::op::scan::paimon_append_plan::decision;

void check_native_partition(std::string const& name,
                            std::vector<int32_t> const& ids,
                            std::vector<partition_row> expected,
                            std::map<int32_t, int64_t> const& filters = {},
                            partition_route route                     = partition_route::raw,
                            int64_t snapshot                          = 2)
{
  namespace scan   = sirius::op::scan;
  auto const* root = std::getenv("SIRIUS_TEST_PAIMON_PARTITION_ROOT");
  REQUIRE(root != nullptr);
  REQUIRE(fs::path(root).is_absolute());
  sirius::test::load_paimon_modules();
  auto path = fs::path(root) / name;
  std::ifstream schema(path / "schema/schema-0");
  REQUIRE(schema.good());
  std::ostringstream json;
  json << schema.rdbuf();
  scan::paimon_read_metadata binding{path.string(), "main", json.str(), 0, snapshot, {}, filters};
  auto local = paimon::FileSystemFactory::Get("local", binding.path, {});
  REQUIRE(local.ok());
  auto plan =
    scan::plan_paimon_append(binding,
                             ids,
                             {std::make_shared<int>(1),
                              std::move(local).value(),
                              {256, 256, 4 << 20, 1 << 20, 1 << 20, 1 << 20, 32 << 20},
                              [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); }},
                             {});
  REQUIRE(plan->admission == route);
  REQUIRE(plan->snapshot_id == snapshot);
  size_t grants = 0, registrations = 0, opens = 0;
  std::weak_ptr<group_size> live;
  uint64_t peak = 0, limit = UINT64_MAX, retained = 0;
  std::weak_ptr<void const> storage;
  auto bind = [&](uint64_t capacity) {
    return make_append_scan(
      plan,
      42,
      {16, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
      [&](group_size const& g) {
        REQUIRE(live.expired());
        ++grants;
        auto grant = std::make_shared<group_size>(g);
        live       = grant;
        return grant;
      },
      17,
      [](auto) {},
      2,
      [&](uint64_t, uint64_t, uint64_t, uint64_t resident, uint64_t k) {
        if (route == partition_route::merge) REQUIRE(k == 0);
        REQUIRE(resident > 0);
        REQUIRE(resident <= peak);
        retained = resident;
        ++registrations;
        return uint64_t{0};
      },
      [](auto const&) {},
      [](auto const&) {},
      [&](uint64_t bytes) -> std::shared_ptr<void const> {
        REQUIRE(peak == 0);
        peak = bytes;
        if (bytes > limit) return {};
        auto lease = std::make_shared<uint64_t>(bytes);
        storage    = lease;
        return lease;
      },
      [capacity] { return group_capacity{4 << 20, 128 << 20, 1, 1, capacity}; },
      {},
      capacity);
  };
  if (name == "dv") {
    REQUIRE_THROWS_AS(bind(0), decode_capacity_error);
    REQUIRE(storage.expired());
    REQUIRE(registrations == 0);
    REQUIRE(grants == 0);
  }
  if (name == "append_multi") {
    // Inspect the actual copied containers independently of the reservation calculation.
    auto const& inputs = plan->raw_splits;
    REQUIRE(inputs.size() > 1);
    read_layout layout;
    auto copies        = pack_append_reads(inputs, layout);
    auto const& packed = *copies.at(0);
    auto expected      = sizeof(read_group) + sizeof(read_layout) + 2 * sizeof(inputs.front()) +
                    (layout.ends.capacity() + layout.partition_breaks.capacity()) * sizeof(size_t) +
                    packed.fields.capacity() * sizeof(field) +
                    packed.partition.capacity() * sizeof(partition_value) +
                    packed.files.capacity() * sizeof(file);
    for (auto const& f : packed.fields)
      expected += field_copy_heap_bytes(f);
    for (auto const& f : packed.files) {
      expected += file_copy_heap_bytes(f);
      expected += sizeof(std::string) + string_copy_heap_bytes(f.path);
    }
    {
      auto reader = bind(plan->dv_capacity_bytes());
      REQUIRE(retained == expected);
      REQUIRE_FALSE(storage.expired());
    }
    REQUIRE(storage.expired());
    limit = peak - 1;
    peak = registrations = 0;
    REQUIRE_THROWS_AS(bind(plan->dv_capacity_bytes()), std::length_error);
    REQUIRE(peak == limit + 1);
    REQUIRE(registrations == 0);
    limit = UINT64_MAX;
  }
  peak        = 0;
  auto reader = bind(plan->dv_capacity_bytes());
  REQUIRE(reader->materialized_column_order() == std::vector<size_t>(ids.begin(), ids.end()));
  auto ctx    = sirius::test::make_test_local_ioctx();
  auto source = reader->make_preparation_source([&](std::string_view) {
    ++opens;
    return ctx;
  });
  if (route == partition_route::empty) {
    REQUIRE(peak == 0);
    REQUIRE(plan->partition_pruned_empty);
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
    REQUIRE(registrations == 0);
    REQUIRE(grants == 0);
    REQUIRE(opens == 0);
    return;
  }
  REQUIRE(registrations == 1);
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto const* space = memory.get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  rmm::cuda_stream stream;
  std::vector<partition_row> rows;
  for (;;) {
    auto claim = source.try_claim();
    if (std::holds_alternative<sm::preparation_exhausted>(claim)) break;
    REQUIRE(grants <= 4);
    auto input    = std::get<sm::preparation_job>(claim).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*input, cursor, 1);
    REQUIRE(step.batch);
    auto const group = append_identity(*step.batch);
    REQUIRE(group);
    REQUIRE(group->raw_dv == (route == partition_route::raw_dv));
    REQUIRE(group->merge == (route == partition_route::merge));
    REQUIRE_FALSE(live.expired());
    auto output = reader->materialize_metadata_to_table(*step.batch, *space, stream);
    // Neither mask compaction nor winner selection preserves input ordinals.
    if (group->raw_dv || group->merge) REQUIRE_FALSE(output.lineage_record);
    auto table = reader->post_filter_and_project(std::move(output), *space, stream);
    stream.synchronize();
    REQUIRE(live.expired());
    auto view = table->view();
    REQUIRE(size_t(view.num_columns()) == ids.size());
    REQUIRE(view.num_rows() > 0);
    auto base = rows.size();
    rows.resize(base + view.num_rows(), partition_row(ids.size()));
    for (size_t i = 0; i < ids.size(); ++i) {
      auto column = view.column(i);
      REQUIRE(column.type().id() == cudf::type_id::INT64);
      if (column.null_count() == column.size()) continue;
      auto values = download_required_int64(column);
      for (size_t j = 0; j < values.size(); ++j)
        rows[base + j][i] = values[j];
    }
  }
  std::sort(rows.begin(), rows.end());
  std::sort(expected.begin(), expected.end());
  REQUIRE(rows == expected);
}

TEST_CASE("Native Paimon preserves partitions through RAW, masks and merge",
          "[.][paimon_native_partitions]")
{
  SECTION("two constants, reordered, NULL distinct from zero")
  {
    check_native_partition("append_multi",
                           {3, 1, 2, 0},
                           {{10, 101, {}, 7},
                            {10, 108, {}, 8},
                            {10, 102, {}, 7},
                            {10, 111, {}, 11},
                            {20, 201, 0, 7},
                            {20, 209, 0, 9},
                            {20, 202, 0, 7},
                            {20, 212, 0, 12}});
  }
  SECTION("partition only")
  {
    check_native_partition("append_multi", {3}, {{10}, {10}, {10}, {10}, {20}, {20}, {20}, {20}});
  }
  SECTION("filter with no projected partition")
  {
    check_native_partition("append", {1, 0}, {{101, 7}, {102, 7}, {108, 8}, {111, 11}}, {{2, 10}});
  }
  SECTION("empty SDK filter")
  {
    check_native_partition("append", {2}, {}, {{2, 999}}, partition_route::empty);
  }
  SECTION("First Row, DV and MOR have different winners")
  {
    std::string const name = GENERATE("first", "dv", "mor");
    check_native_partition(name,
                           {0, 1, 2},
                           {{7, name == "first" ? 101 : 102, 10},
                            {8, 108, 10},
                            {11, 111, 10},
                            {7, name == "first" ? 201 : 202, 20},
                            {9, 209, 20},
                            {12, 212, 20}},
                           {},
                           name == "mor" ? partition_route::merge : partition_route::raw_dv,
                           name == "mor" ? 2 : 4);
  }
}
#endif
#endif
}  // namespace
