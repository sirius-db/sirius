// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/row_lineage.hpp"
#include "scan/paimon_deduplicate_test_helpers.hpp"
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/append_source.hpp"
#include "op/scan/paimon/sdk_merge_decode.hpp"
#include "utils/local_ioctx.hpp"
#include "utils/test_paths.hpp"
#endif

#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::paimon_parquet::dedup_test;

TEST_CASE("Paimon merges many reverse-ordered singleton files at the admitted limit",
          "[paimon_deduplicate]")
{
  int const count = GENERATE(8, 20, 32, 50);
  SECTION("singleton runs")
  {
    merge_layout plan;
    plan.decoded_bounds = true;
    auto& runs          = plan.groups.emplace_back().runs;
    sirius::op::scan::lineage_domain domain;
    std::vector<version> data;
    rows expected;
    for (int i = 0; i < count; ++i) {
      auto path = std::to_string(i);
      runs.push_back({plan.files.size()});
      domain.file_runs.push_back({plan.files.size(), 0, 1});
      domain.files.push_back({path, 1});
      plan.files.push_back({path, 1, {}, {}});
      data.push_back({count - i, i, 0, count - i});
      expected.emplace_back(i + 1, i + 1);
    }
    rmm::cuda_stream stream;
    std::weak_ptr<int> lease;
    merge_stats stats{};
    auto grant  = deduplicate_workspace(plan, count);
    auto result = merge_owned(plan,
                              domain,
                              leased_input(lease, data),
                              count,
                              grant,
                              grant,
                              ::cuda::stream_ref{stream},
                              cudf::get_current_device_resource_ref(),
                              {},
                              stats);
    REQUIRE(stats.merge_inputs == runs.size());
    REQUIRE(stats.packed_rows == 0);
    REQUIRE(download(result.view()) == expected);
  }
  SECTION("fragmented multi-file runs with nullable wide payloads")
  {
    {
      merge_layout plan;
      plan.decoded_bounds = true;
      plan.payload = {{merge_field::bigint}, {merge_field::decimal64, -2}, {merge_field::date}};
      auto& runs   = plan.groups.emplace_back().runs;
      runs.resize(count);
      sirius::op::scan::lineage_domain domain;
      std::vector<version> data;
      for (int half = 0; half < 2; ++half) {
        for (int i = 0; i < count; ++i) {
          auto const ordinal = plan.files.size();
          auto const path    = std::to_string(ordinal);
          runs[i].push_back(ordinal);
          domain.file_runs.push_back({ordinal, 0, 2});
          domain.files.push_back({path, 2});
          plan.files.push_back({path, 2, {}, {}});
          int64_t const base_key = half * 4 + 1;
          data.push_back({base_key,
                          i,
                          0,
                          i * 10 + half * 2 + 1,
                          -(i * 100 + half * 2 + 1),
                          i * 10 + half * 2 + 11});
          data.push_back({base_key + 1,
                          i,
                          static_cast<int8_t>(i == count - 1 && half == 1 ? 3 : 2),
                          i * 10 + half * 2 + 2,
                          -(i * 100 + half * 2 + 2),
                          i * 10 + half * 2 + 12});
        }
      }
      std::weak_ptr<int> lease;
      rmm::cuda_stream stream;
      merge_stats stats{};
      auto const grant = deduplicate_workspace(plan, count);
      auto result      = merge_owned(plan,
                                domain,
                                leased_input(lease, data, 4, true),
                                count,
                                grant,
                                grant,
                                ::cuda::stream_ref{stream},
                                cudf::get_current_device_resource_ref(),
                                     {},
                                stats);
      auto const t     = result.view();
      int const w      = count - 1;
      auto const sref  = ::cuda::stream_ref{stream};
      REQUIRE(stats.merge_inputs == static_cast<uint64_t>(count));
      REQUIRE(stats.packed_rows == static_cast<uint64_t>(data.size()));
      REQUIRE(stats.output_rows == 3);
      REQUIRE(t.num_columns() == 4);
      REQUIRE(t.column(0).null_count() == 0);
      REQUIRE(t.column(1).null_count() == 0);
      REQUIRE(t.column(2).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
      REQUIRE(t.column(2).null_count() == 3);
      REQUIRE(t.column(3).type().id() == cudf::type_id::TIMESTAMP_DAYS);
      REQUIRE(t.column(3).null_count() == 0);
      REQUIRE(copy_col<int64_t>(t.column(0), sref) == std::vector<int64_t>{1, 2, 5});
      REQUIRE(copy_col<int64_t>(t.column(1), sref) ==
              std::vector<int64_t>{w * 10 + 1, w * 10 + 2, w * 10 + 3});
      REQUIRE(copy_col<int32_t>(t.column(3), sref) ==
              std::vector<int32_t>{w * 10 + 11, w * 10 + 12, w * 10 + 13});
      auto const mask = copy_mask(t.column(2), sref);
      for (cudf::size_type j = 0; j < t.num_rows(); ++j) {
        auto const bit = static_cast<std::size_t>(t.column(2).offset() + j);
        REQUIRE(((mask[bit / 32] >> (bit % 32)) & 1U) == 0U);
      }
    }
    if (count == 32) {
      constexpr int per_file = 1024;
      merge_layout plan;
      plan.decoded_bounds = true;
      plan.payload = {{merge_field::bigint}, {merge_field::decimal64, -2}, {merge_field::date}};
      auto& runs   = plan.groups.emplace_back().runs;
      runs.resize(count);
      sirius::op::scan::lineage_domain domain;
      std::vector<version> data;
      data.reserve(static_cast<std::size_t>(2 * count * per_file));
      for (int half = 0; half < 2; ++half) {
        for (int r = 0; r < count; ++r) {
          auto const ordinal = plan.files.size();
          auto const path    = std::to_string(ordinal);
          runs[r].push_back(ordinal);
          domain.file_runs.push_back({ordinal, 0, per_file});
          domain.files.push_back({path, per_file});
          plan.files.push_back({path, per_file, {}, {}});
          for (int j = 0; j < per_file; ++j) {
            int const k         = half * per_file + j;
            int const win       = (k * 7 + 3) % count;
            int64_t const seq   = (r == win) ? (1000 + r) : (r - 500);
            int8_t const w_kind = (k % 4 == 0) ? 3 : (k % 4 == 1) ? 1 : (k % 4 == 2) ? 0 : 2;
            int8_t const kind   = (r == win) ? w_kind : static_cast<int8_t>((r + k) % 4);
            data.push_back(
              {k, seq, kind, r * 100000LL + k, -(r * 100000LL + k * 10 + 5), r * 10000 + k});
          }
        }
      }
      std::shared_ptr<cudf::table> input =
        upload(data, 4, cudf::get_current_device_resource_ref(), true);
      std::vector<cudf::bitmask_type> cents_bits((data.size() + 31) / 32, 0);
      std::vector<std::size_t> winners(2 * per_file, data.size());
      cudf::size_type input_nulls = 0;
      for (std::size_t idx = 0; idx < data.size(); ++idx) {
        auto const& row = data[idx];
        auto& winner    = winners.at(row.key);
        if (winner == data.size() || row.sequence > data[winner].sequence) winner = idx;

        // Vary validity by source file, four-kind cycle and output mask word
        // (two of every four keys survive). Both visible kinds see both states.
        if ((idx / per_file + idx / 4 + idx / 64) % 2 != 0)
          cents_bits[idx / 32] |= (cudf::bitmask_type{1} << (idx % 32));
        else
          ++input_nulls;
      }
      rmm::cuda_stream stream;
      auto const sref = ::cuda::stream_ref{stream};
      auto& cents_col = input->get_column(4);
      REQUIRE(cudaMemcpyAsync(cents_col.mutable_view().null_mask(),
                              cents_bits.data(),
                              cents_bits.size() * sizeof(cudf::bitmask_type),
                              cudaMemcpyHostToDevice,
                              stream.value()) == cudaSuccess);
      stream.synchronize();
      cents_col.set_null_count(input_nulls);
      auto view = input->view();
      merge_stats stats{};
      auto const grant = deduplicate_workspace(plan, count);
      REQUIRE(grant == 8'518'656);
      using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
      rmm::mr::statistics_resource_adaptor tracker{
        resource{cudf::get_current_device_resource_ref()}};
      auto run = [&](uint64_t bytes) {
        // Share this exact upload (including its varied validity mask) across both calls.
        return merge_owned(plan,
                           domain,
                           sirius::op::scan::owning_table_view{input, view},
                           count,
                           bytes,
                           bytes,
                           sref,
                           rmm::device_async_resource_ref{tracker},
                           {},
                           stats);
      };
      REQUIRE_THROWS_MATCHES(run(grant - 1),
                             std::length_error,
                             Catch::Matchers::Message("Paimon MERGE workspace limit"));
      REQUIRE(tracker.get_bytes_counter().peak == 0);
      REQUIRE(stats.groups == 0);
      auto result     = run(grant);
      auto const peak = tracker.get_bytes_counter().peak;
      CAPTURE(peak, grant);
      REQUIRE(peak > 0);
      REQUIRE(peak <= static_cast<int64_t>(grant));
      auto const t = result.view();
      REQUIRE(stats.merge_inputs == static_cast<uint64_t>(count));
      REQUIRE(stats.packed_rows == static_cast<uint64_t>(data.size()));
      REQUIRE(stats.output_rows == static_cast<uint64_t>(per_file));
      REQUIRE(t.num_rows() == per_file);
      REQUIRE(t.num_columns() == 4);
      auto const keys                = copy_col<int64_t>(t.column(0), sref);
      auto const values              = copy_col<int64_t>(t.column(1), sref);
      auto const cents               = copy_col<int64_t>(t.column(2), sref);
      auto const days                = copy_col<int32_t>(t.column(3), sref);
      auto const mask                = copy_mask(t.column(2), sref);
      cudf::size_type expected_nulls = 0;
      int out_row                    = 0;
      bool seen[2][2]{};
      for (auto const winner : winners) {
        REQUIRE(winner < data.size());
        auto const& row = data[winner];
        if (row.kind != 0 && row.kind != 2) continue;
        REQUIRE(out_row < t.num_rows());
        bool const want_valid = ((cents_bits[winner / 32] >> (winner % 32)) & 1U) != 0U;
        auto const bit        = static_cast<std::size_t>(t.column(2).offset() + out_row);
        bool const got_valid  = ((mask[bit / 32] >> (bit % 32)) & 1U) != 0U;
        REQUIRE(keys[out_row] == row.key);
        REQUIRE(values[out_row] == row.value);
        REQUIRE(days[out_row] == row.day);
        REQUIRE(got_valid == want_valid);
        seen[row.kind == 2][want_valid] = true;
        if (want_valid)
          REQUIRE(cents[out_row] == row.cents);
        else
          ++expected_nulls;
        ++out_row;
      }
      for (auto const& kind : seen) {
        REQUIRE(kind[0]);
        REQUIRE(kind[1]);
      }
      REQUIRE(out_row == per_file);
      REQUIRE(t.column(2).null_count() == expected_nulls);
      result = {};
      CHECK(tracker.get_bytes_counter().value == 0);
    }
  }
}

TEST_CASE("Paimon keeps overlapping bucket keys local to each partition descriptor",
          "[paimon_deduplicate]")
{
  auto resolve = [](int partition, int physical) {
    auto prefix = [](int p) { return "p=" + std::to_string(p) + "/bucket-0/"; };
    auto path   = prefix(partition);
    int old_key = partition == 10 ? 8 : 9;
    int new_key = old_key + 3;
    merge_layout layout{{{path + "old", 2, 7, old_key}, {path + "new", 2, 7, new_key}},
                        {{{{0}, {1}}}}};
    auto file = prefix(physical);
    sirius::op::scan::lineage_domain domain{{{file + "old", 2}, {file + "new", 2}},
                                            {{0, 0, 2}, {1, 0, 2}}};
    std::weak_ptr<int> grant;
    auto input  = leased_input(grant,
                               {{7, 0, 0, physical * 10 + 1},
                                {old_key, 1, 0, physical * 10 + old_key},
                                {7, 2, 0, physical * 10 + 2},
                                {new_key, 3, 0, physical * 10 + new_key}});
    auto budget = deduplicate_workspace(layout, 2);
    merge_stats stats{};
    return merge_owned(layout,
                       domain,
                       std::move(input),
                       2,
                       budget,
                       budget,
                       cudf::get_default_stream(),
                       cudf::get_current_device_resource_ref(),
                       {},
                       stats);
  };
  REQUIRE_THROWS_WITH(resolve(10, 20), "Paimon MERGE file identity mismatch");
  auto first  = resolve(10, 10);
  auto second = resolve(20, 20);
  REQUIRE(download(second.view()) == rows{{7, 202}, {9, 209}, {12, 212}});
  REQUIRE(download(first.view()) == rows{{7, 102}, {8, 108}, {11, 111}});
}

TEST_CASE("Paimon validates decoded runs before concatenating physical sections",
          "[paimon_deduplicate]")
{
  merge_layout layout{
    {{"b", 1, {}, {}}, {"c", 1, {}, {}}, {"a", 1, {}, {}}, {"d", 1, {}, {}}, {"e", 1, {}, {}}},
    {{{{2, 0}, {1}}}, {{{3}, {4}}}}};
  layout.decoded_bounds = true;
  sirius::op::scan::lineage_domain domain{{{"b", 1}, {"c", 1}, {"a", 1}, {"d", 1}, {"e", 1}},
                                          {{0, 0, 1}, {1, 0, 1}, {2, 0, 1}, {3, 0, 1}, {4, 0, 1}}};
  std::vector<version> data{
    {2, 1, 0, 20}, {1, 2, 2, 11}, {1, 1, 0, 10}, {3, 1, 0, 30}, {3, 2, 3, 31}};
  std::weak_ptr<int> grant;
  merge_stats stats{};
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  auto const limit = deduplicate_workspace(layout, 2);
  auto run         = [&](uint64_t bytes) {
    return merge_owned(layout,
                       domain,
                       leased_input(grant, data),
                       2,
                       bytes,
                       bytes,
                       cudf::get_default_stream(),
                       rmm::device_async_resource_ref{tracker},
                               {},
                       stats);
  };
  SECTION("nonempty sections retain descriptor order")
  {
    data.back().kind = 2;
    REQUIRE_THROWS_MATCHES(
      run(limit - 1), std::length_error, Catch::Matchers::Message("Paimon MERGE workspace limit"));
    REQUIRE(grant.expired());
    REQUIRE(tracker.get_bytes_counter().peak == 0);
    auto output = run(limit);
    REQUIRE(download(output.view()) == rows{{1, 11}, {2, 20}, {3, 31}});
    CHECK(stats.output_rows == 3);
    CHECK_FALSE(grant.expired());
  }
  SECTION("a deleted section contributes zero rows")
  {
    auto output = run(limit);
    REQUIRE(download(output.view()) == rows{{1, 11}, {2, 20}});
    CHECK(stats.groups == 2);
    CHECK(stats.runs == 4);
    CHECK(stats.input_rows == 5);
    CHECK_FALSE(grant.expired());
  }
  SECTION("a tie in the last section cannot publish the first section")
  {
    data.back().sequence = 1;
    REQUIRE_THROWS_WITH(run(limit), "Paimon MERGE ambiguous sequence");
    CHECK(stats.groups == 0);
  }
  SECTION("overlap between sections is an error even for a losing version")
  {
    data[3] = {2, 1, 0, 30};
    REQUIRE_THROWS_WITH(run(limit), "Paimon MERGE unordered run or section");
    CHECK(stats.groups == 0);
  }
  auto const peak = tracker.get_bytes_counter().peak;
  CAPTURE(peak, limit);
  CHECK(peak > 0);
  CHECK(peak <= static_cast<int64_t>(limit));
  CHECK(tracker.get_bytes_counter().value == 0);
  REQUIRE(grant.expired());
}

TEST_CASE("Paimon retires a complete merge before publishing stats and releasing its grant",
          "[paimon_deduplicate]")
{
  namespace scan = sirius::op::scan;
  using scan::detail::read_checkpoint;
  using scan::detail::read_retirement_test_hooks;
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  auto mr     = rmm::device_async_resource_ref{tracker};
  auto stream = cudf::get_default_stream();
  merge_layout layout{{{"a", 2, 1, 2}, {"b", 1, 2, 2}}, {{{{0}, {1}}}}};
  scan::lineage_domain domain{{{"a", 2}, {"b", 1}}, {{0, 0, 2}, {1, 0, 1}}};
  merge_stats stats{99};
  std::weak_ptr<int> grant;
  auto const reserved       = deduplicate_workspace(layout, 2);
  std::vector<version> seed = {{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}};

  auto run = [&](uint64_t budget) {
    return merge_owned(
      layout, domain, leased_input(grant, seed), 2, reserved, budget, stream, mr, {}, stats);
  };
  SECTION("workspace refusal returns the grant")
  {
    for (auto requested : {reserved - 1, reserved + 1}) {
      REQUIRE_THROWS_MATCHES(
        run(requested),
        std::length_error,
        Catch::Matchers::Message("Paimon MERGE workspace does not match reservation"));
      REQUIRE(grant.expired());
    }
    REQUIRE_THROWS_MATCHES(merge_owned(layout,
                                       domain,
                                       leased_input(grant, seed),
                                       2,
                                       reserved - 1,
                                       reserved - 1,
                                       stream,
                                       mr,
                                       {},
                                       stats),
                           std::length_error,
                           Catch::Matchers::Message("Paimon MERGE workspace limit"));
    REQUIRE(grant.expired());
  }
  SECTION("late failure drains and returns the grant")
  {
    read_retirement_test_hooks fault{read_checkpoint::PAYLOAD};
    REQUIRE_THROWS_AS(run(reserved), rmm::out_of_memory);
    REQUIRE(fault.checkpoint_reached);
    REQUIRE(grant.expired());
  }
  SECTION("endpoint copy failure retains the grant when completion is unknown")
  {
    read_retirement_test_hooks fault{read_checkpoint::COUNTS_COPY, true};
    REQUIRE_THROWS_AS(run(reserved), sirius::unjoined_gpu_work);
    REQUIRE(fault.checkpoint_reached);
    REQUIRE(fault.retained.has_value());
    REQUIRE_FALSE(grant.expired());
    REQUIRE(tracker.get_allocations_counter().value >= 7);
    REQUIRE(tracker.get_bytes_counter().value > 0);
  }
  SECTION("unconfirmed completion during compaction retains live mask and kind buffers")
  {
    constexpr int n = 4096;
    merge_layout single{{{"a", n, {}, {}}}, {{{{0}}}}};
    single.decoded_bounds = true;
    scan::lineage_domain single_domain{{{"a", n}}, {{0, 0, n}}};
    std::vector<version> data;
    data.reserve(n);
    for (int i = 0; i < n; ++i)
      data.push_back({i, 1, 0, i});
    auto const budget = deduplicate_workspace(single, 1);
    std::stop_source stop;
    interrupt_state interrupt_cfg{mr, stop, static_cast<std::size_t>(n) * sizeof(int64_t)};
    auto interrupt = interrupt_resource(interrupt_cfg);
    {
      read_retirement_test_hooks fault{std::nullopt, true};
      REQUIRE_THROWS_AS(merge_owned(single,
                                    single_domain,
                                    leased_input(grant, data),
                                    1,
                                    budget,
                                    budget,
                                    stream,
                                    rmm::device_async_resource_ref{interrupt},
                                    sirius::scan_manager::preparation_stop_token{stop.get_token()},
                                    stats),
                        sirius::unjoined_gpu_work);
      REQUIRE(stop.stop_requested());
      REQUIRE(fault.retained.has_value());
      REQUIRE_FALSE(grant.expired());
      REQUIRE(tracker.get_allocations_counter().value >= 9);
      REQUIRE(tracker.get_bytes_counter().value >=
              static_cast<int64_t>(n + 2 * n * sizeof(int64_t)));
    }
    REQUIRE(grant.expired());
    REQUIRE(tracker.get_bytes_counter().value == 0);
  }
  SECTION("single decoded section skips endpoint copy while enforcing run order")
  {
    auto single_layout           = layout;
    single_layout.files          = {{"a", 2, {}, {}}, {"b", 1, {}, {}}};
    single_layout.decoded_bounds = true;
    read_retirement_test_hooks skip{read_checkpoint::COUNTS_COPY};
    auto const single = deduplicate_workspace(single_layout, 2);
    {
      merge_stats local{};
      auto result = merge_owned(
        single_layout, domain, leased_input(grant, seed), 2, single, single, stream, mr, {}, local);
      REQUIRE_FALSE(skip.checkpoint_reached);
      REQUIRE(download(result.view()) == rows{{1, 10}});
    }
    REQUIRE(grant.expired());
    single_layout.groups = {{{{0, 1}}}};
    auto const one_run   = deduplicate_workspace(single_layout, 1);
    REQUIRE_THROWS_WITH(merge_owned(single_layout,
                                    domain,
                                    leased_input(grant, seed),
                                    1,
                                    one_run,
                                    one_run,
                                    stream,
                                    mr,
                                    {},
                                    stats),
                        "Paimon MERGE unordered run");
    REQUIRE_FALSE(skip.checkpoint_reached);
  }
  SECTION("unconfirmed completion retains the grant")
  {
    read_retirement_test_hooks fault{read_checkpoint::PAYLOAD, true};
    REQUIRE_THROWS_AS(run(reserved), sirius::unjoined_gpu_work);
    REQUIRE(fault.checkpoint_reached);
    REQUIRE(fault.retained.has_value());
    REQUIRE_FALSE(grant.expired());
  }
  SECTION("withhold stats on unconfirmed join or late stop")
  {
    constexpr int n = 4096;
    merge_layout single{{{"a", n, {}, {}}}, {{{{0}}}}};
    single.decoded_bounds = true;
    std::vector<version> data;
    data.reserve(n);
    for (int i = 0; i < n; ++i)
      data.push_back({i, 1, 0, i});
    auto table = upload(data);
    std::vector<decoded_merge_file> files{{"a", {table->view()}}};
    auto const budget = deduplicate_workspace(single, files, 1);
    {
      read_retirement_test_hooks fault{std::nullopt, true};
      REQUIRE_THROWS_AS(deduplicate_groups(single, files, 1, budget, stream, mr, {}, &stats),
                        sirius::unjoined_gpu_work);
      REQUIRE(fault.retained.has_value());
      REQUIRE(stats.runs == 99);
      REQUIRE(stats.output_rows == 0);
      REQUIRE(tracker.get_bytes_counter().value > 0);
    }
    REQUIRE(tracker.get_bytes_counter().value == 0);
    {
      std::stop_source stop;
      interrupt_state interrupt_cfg{mr, stop, static_cast<std::size_t>(n) * sizeof(int64_t)};
      auto interrupt = interrupt_resource(interrupt_cfg);
      REQUIRE_THROWS_AS(
        deduplicate_groups(single,
                           files,
                           1,
                           budget,
                           stream,
                           rmm::device_async_resource_ref{interrupt},
                           sirius::scan_manager::preparation_stop_token{stop.get_token()},
                           &stats),
        std::system_error);
      REQUIRE(stop.stop_requested());
      REQUIRE(stats.runs == 99);
      REQUIRE(stats.output_rows == 0);
      REQUIRE(tracker.get_bytes_counter().value == 0);
    }
    for (bool owned : {false, true}) {
      CAPTURE(owned);
      struct post_check_state {
        rmm::device_async_resource_ref upstream;
        std::stop_source& source;
        void* initial_kind = nullptr;
      };
      std::stop_source stop;
      post_check_state late_cfg{mr, stop};
      rmm::mr::callback_memory_resource late_stop{
        [](::cuda::stream_ref s, std::size_t bytes, std::size_t align, void* arg) -> void* {
          auto& c = *static_cast<post_check_state*>(arg);
          auto* p = c.upstream.allocate(s, bytes, align);
          if (!c.initial_kind && bytes > 0) c.initial_kind = p;
          return p;
        },
        [](::cuda::stream_ref s, void* p, std::size_t bytes, std::size_t align, void* arg) {
          auto& c = *static_cast<post_check_state*>(arg);
          if (p != nullptr && p == c.initial_kind) c.source.request_stop();
          c.upstream.deallocate(s, p, bytes, align);
        },
        &late_cfg,
        &late_cfg};
      auto token        = sirius::scan_manager::preparation_stop_token{stop.get_token()};
      auto resource_ref = rmm::device_async_resource_ref{late_stop};
      if (!owned) {
        REQUIRE_THROWS_AS(
          deduplicate_groups(single, files, 1, budget, stream, resource_ref, token, &stats),
          std::system_error);
      } else {
        scan::lineage_domain one_file{{{"a", n}}, {{0, 0, n}}};
        auto bytes = deduplicate_workspace(single, 1);
        REQUIRE_THROWS_AS(merge_owned(single,
                                      one_file,
                                      leased_input(grant, data),
                                      1,
                                      bytes,
                                      bytes,
                                      stream,
                                      resource_ref,
                                      token,
                                      stats),
                          std::system_error);
        REQUIRE(grant.expired());
      }
      REQUIRE(stop.stop_requested());
      REQUIRE(stats.runs == 99);
      REQUIRE(stats.output_rows == 0);
      REQUIRE(tracker.get_bytes_counter().value == 0);
    }
  }
  REQUIRE(grant.expired());
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
  REQUIRE(stats.runs == 99);
  REQUIRE(stats.output_rows == 0);
  {
    auto result = run(reserved);
    REQUIRE_FALSE(grant.expired());
    REQUIRE(stats.runs == 2);
    REQUIRE(stats.groups == 1);
    REQUIRE(stats.input_rows == 3);
    REQUIRE(stats.output_rows == 1);
    REQUIRE(download(result.view()) == rows{{1, 10}});
  }
  REQUIRE(grant.expired());
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
}

#ifdef SIRIUS_PAIMON_MOR
TEST_CASE("Paimon independent merge grants retire out of order", "[paimon_deduplicate]")
{
  using namespace std::chrono_literals;
  int device{};
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  auto mr = cudf::get_current_device_resource_ref();
  rmm::cuda_stream slow_stream, fast_stream;
  namespace sm = sirius::scan_manager;
  auto const dir =
    std::filesystem::canonical(sirius::test::test_project_root() / "test/cpp/scan/data/paimon");
  auto io = sirius::test::make_test_local_ioctx();
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto const planner = std::this_thread::get_id();
  struct probe {
    std::atomic<unsigned> builds{}, worker_calls{};
    std::weak_ptr<int> backing, lease;
    group_size granted;
    uint64_t peak{}, resident{};
    merge_file const* inventory{};
  };
  auto prepare = [&](int64_t snapshot, probe& log, ::cuda::stream_ref stream) {
    auto split =
      std::make_shared<append_split>(append_split{snapshot,
                                                  0,
                                                  0,
                                                  {{0, "o_orderkey", 0, 0, false},
                                                   {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                                                   {2147483645, "_VALUE_KIND", 0, 0, false, true},
                                                   {1, "o_custkey", 0, 0, true},
                                                   {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                                                  {{(dir / "mor-b.parquet").string(), 1698, 51, 0}},
                                                  append_split::eligibility::merge,
                                                  append_split::mapping::field_ids,
                                                  4});
    if (snapshot == 2) split->files.push_back({(dir / "mor-a.parquet").string(), 1717, 51, 0});
    keyed_read keyed;
    keyed.merge = [&, split](size_t index) {
      if (std::this_thread::get_id() != planner) ++log.worker_calls;
      if (index || ++log.builds != 1 || log.backing.expired())
        throw std::logic_error("unexpected layout construction");
      merge_layout plan;
      plan.names = {"o_orderkey", "o_custkey"};
      auto& runs = plan.groups.emplace_back().runs;
      runs.reserve(split->files.size());
      plan.files.reserve(split->files.size());
      for (auto const& f : split->files) {
        runs.push_back({plan.files.size()});
        plan.files.push_back({f.path, f.row_count, 2, 994, f.file_size});
      }
      log.inventory = plan.files.data();
      return plan;
    };
    group_hooks hooks;
    hooks.reserve_resident = [&](uint64_t bytes) {
      log.peak     = bytes;
      auto backing = std::make_shared<int>();
      log.backing  = backing;
      return backing;
    };
    hooks.window      = 1;
    hooks.start_group = hooks.finish_group = [](auto const&) {};
    hooks.register_bounds                  = [&](
                              uint64_t, uint64_t, uint64_t, uint64_t bytes, packed_bounds bounds) {
      REQUIRE(bounds.device_per_host == 0);
      REQUIRE(bounds.sort_live_rows == 0);
      log.resident = bytes;
    };
    auto source = make_append_source(
      {split},
      42,
      snapshot,
      limits,
      [&](group_size const& g) {
        log.granted = g;
        auto lease  = std::make_shared<int>();
        log.lease   = lease;
        return lease;
      },
      [](auto) {},
      [&](std::string_view) { return io; },
      std::move(keyed),
      std::move(hooks));
    REQUIRE(log.builds.load() == 1);
    REQUIRE(log.peak > log.resident);
    auto claim = source.try_claim();
    auto input = std::get<sm::preparation_job>(claim).run({});
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
    auto decoded  = decode_scheduled(*input, 42, snapshot, stream, mr, {}, split.get());
    auto const& g = decoded->source();
    REQUIRE(g.merge_plan);
    REQUIRE(g.merge_plan->files.data() == log.inventory);
    REQUIRE(merge_layout_host_bytes(*g.merge_plan) <= log.resident);
    REQUIRE(merge_layout_host_bytes(*g.merge_plan) <= merge_layout_host_bound(*split));
    REQUIRE(g.charge.reduction_bytes == log.granted.reduction_bytes);
    REQUIRE(g.charge.delivery_bytes == log.granted.delivery_bytes);
    REQUIRE(g.charge.device_bytes == log.granted.device_bytes);
    REQUIRE(g.granted_device == log.granted.device_bytes);
    REQUIRE(g.sources.size() == split->files.size());
    return decoded;
  };

  // Corrupt one handoff field after a real decode, before dispatch to a worker.
  // Both objects were created mutable by this fixture and the decoder.
  for (bool short_grant : {false, true}) {
    CAPTURE(short_grant);
    probe log;
    auto stream  = ::cuda::stream_ref{fast_stream};
    auto decoded = prepare(2, log, stream);
    auto& source = const_cast<prepared_group&>(decoded->source());
    if (short_grant) {
      REQUIRE(source.granted_device > 0);
      --source.granted_device;
    } else {
      auto& fields = const_cast<append_split&>(*source.split).fields;
      fields[1].id = fields[2].id;
    }
    merge_stats stats{99};
    auto run = [&] {
      return merge_decoded(
        std::move(decoded), limits.files, log.granted.reduction_bytes, stream, mr, {}, stats);
    };
    auto const* reason =
      short_grant ? "Incomplete Paimon MERGE reservation" : "Paimon MERGE projection mismatch";
    REQUIRE_THROWS_WITH(run(), reason);
    REQUIRE(stats.runs == 99);
    REQUIRE(stats.output_rows == 0);
    REQUIRE(log.lease.expired());
    REQUIRE(log.backing.expired());
  }

  for (bool cancel : {false, true}) {
    CAPTURE(cancel);
    probe first, second;
    auto a                = prepare(1, first, ::cuda::stream_ref{slow_stream});
    auto b                = prepare(2, second, ::cuda::stream_ref{fast_stream});
    auto const slow_bytes = first.granted.reduction_bytes;
    auto const fast_bytes = second.granted.reduction_bytes;
    REQUIRE(fast_bytes > slow_bytes);
    auto const base = a->view();
    auto original =
      download(cudf::table_view{std::vector<cudf::column_view>{base.column(0), base.column(3)}});
    REQUIRE(original.size() == 51);
    REQUIRE(original.front() == rows::value_type(2, 207));
    REQUIRE(original.back() == rows::value_type(994, 800));
    rows expected;
    for (auto [key, value] : original) {
      if (key == 2 || key == 3) continue;
      expected.emplace_back(key, key == 4 ? 407 : value);
    }
    merge_stats slow_stats{99}, fast_stats{};
    std::stop_source allocated, stop;
    std::promise<void> entered, resume;
    auto ready     = entered.get_future();
    auto release   = resume.get_future();
    bool timed_out = false;
    std::stop_callback pause{allocated.get_token(), [&] {
                               entered.set_value();
                               timed_out = release.wait_for(30s) != std::future_status::ready;
                             }};
    using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
    rmm::mr::statistics_resource_adaptor tracker{resource{mr}};
    interrupt_state state{rmm::device_async_resource_ref{tracker}, allocated, 1};
    auto blocked = interrupt_resource(state);
    auto pending = std::async(std::launch::async, [&] {
      if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("task device unavailable");
      return merge_decoded(std::move(a),
                           limits.files,
                           slow_bytes,
                           ::cuda::stream_ref{slow_stream},
                           rmm::device_async_resource_ref{blocked},
                           sirius::scan_manager::preparation_stop_token{stop.get_token()},
                           slow_stats);
    });
    REQUIRE(ready.wait_for(30s) == std::future_status::ready);
    {
      auto result = merge_decoded(std::move(b),
                                  limits.files,
                                  fast_bytes,
                                  ::cuda::stream_ref{fast_stream},
                                  mr,
                                  {},
                                  fast_stats);
      REQUIRE(pending.wait_for(0s) == std::future_status::timeout);
      REQUIRE_FALSE(first.lease.expired());
      REQUIRE_FALSE(first.backing.expired());
      REQUIRE_FALSE(second.lease.expired());
      REQUIRE_FALSE(second.backing.expired());
      REQUIRE(fast_stats.input_rows == 102);
      REQUIRE(fast_stats.runs == 2);
      REQUIRE(fast_stats.output_rows == expected.size());
      REQUIRE(download(result.view()) == expected);
      if (cancel) stop.request_stop();
      resume.set_value();
      if (cancel) {
        try {
          pending.get();
          FAIL("cancelled group published a result");
        } catch (std::system_error const& e) {
          REQUIRE(e.code() == std::errc::operation_canceled);
        }
        REQUIRE(slow_stats.runs == 99);
        REQUIRE(slow_stats.output_rows == 0);
      } else {
        auto late = pending.get();
        REQUIRE_FALSE(first.lease.expired());
        REQUIRE_FALSE(first.backing.expired());
        REQUIRE(slow_stats.input_rows == 51);
        REQUIRE(slow_stats.output_rows == 51);
        REQUIRE(download(late.view()) == original);
      }
      REQUIRE_FALSE(timed_out);
      REQUIRE(tracker.get_bytes_counter().peak > 0);
      REQUIRE(tracker.get_bytes_counter().peak <= static_cast<int64_t>(slow_bytes));
      REQUIRE(tracker.get_bytes_counter().value == 0);
      REQUIRE(first.lease.expired());
      REQUIRE(first.backing.expired());
      REQUIRE_FALSE(second.lease.expired());
      REQUIRE_FALSE(second.backing.expired());
      REQUIRE(download(result.view()) == expected);
    }
    REQUIRE(second.lease.expired());
    REQUIRE(second.backing.expired());
    for (auto* log : {&first, &second}) {
      REQUIRE(log->builds.load() == 1);
      REQUIRE(log->worker_calls.load() == 0);
    }
  }
}
#endif
}  // namespace
