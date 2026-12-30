// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/row_lineage.hpp"
#include "scan/paimon_deduplicate_test_helpers.hpp"

#include <cudf/copying.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <system_error>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::paimon_parquet::dedup_test;

TEST_CASE("Paimon GPU merges signed versions before filtering or dropping retractions",
          "[paimon_deduplicate]")
{
  merge_layout p{{{"a", 3, 1, 3}, {"b", 2, 1, 2}, {"c", 1, 1, 1}, {"d", 1, 4, 4}, {"e", 1, 5, 5}},
                 {{{{1, 3}, {0}, {2}}}, {{{4}}}}};
  auto budget    = deduplicate_workspace(p, 3, [](std::size_t i) { return i == 0 ? 2 : 1; });
  auto stream    = cudf::get_default_stream();
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  auto mr            = rmm::device_async_resource_ref{tracker};
  constexpr auto min = std::numeric_limits<int64_t>::min();
  std::vector<version> data{{1, min, 0, 107},
                            {2, -2, 0, 207},
                            {3, -9, 0, 307},
                            {1, -2, 2, 108},
                            {2, -1, 1, 207},
                            {1, -3, 0, 507},
                            {4, 1, 3, 407},
                            {5, 0, 0, 8}};
  merge_stats stats{99};
  std::stop_source stop;
  auto run = [&](int null_column = -1) {
    auto table  = upload(data, null_column);
    auto pieces = cudf::slice(table->view(), {0, 1, 1, 3, 3, 5, 5, 6, 6, 7, 7, 8}, stream);
    std::vector<decoded_merge_file> files{{"a", {pieces[0], pieces[1]}},
                                          {"b", {pieces[2]}},
                                          {"c", {pieces[3]}},
                                          {"d", {pieces[4]}},
                                          {"e", {pieces[5]}}};
    try {
      auto result =
        deduplicate_groups(p,
                           files,
                           3,
                           budget,
                           stream,
                           mr,
                           sirius::scan_manager::preparation_stop_token{stop.get_token()},
                           &stats);
      REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
      return result;
    } catch (...) {
      if (cudaStreamSynchronize(stream.get()) != cudaSuccess)
        throw std::runtime_error("failed to drain MERGE stream");
      throw;
    }
  };
  rows const visible{{1, 108}, {3, 307}, {5, 8}};
  auto verify_reopen = [&] {
    REQUIRE(stats.runs == 99);
    REQUIRE(stats.groups == 0);
    REQUIRE(stats.input_rows == 0);
    REQUIRE(stats.output_rows == 0);
    REQUIRE(stats.merge_inputs == 0);
    REQUIRE(stats.packed_rows == 0);
    REQUIRE(tracker.get_bytes_counter().value == 0);
    REQUIRE(download(run()) == visible);
    REQUIRE(stats.runs == 4);
  };
  SECTION("all kinds with obsolete hit and negative winner")
  {
    auto result = download(run());
    REQUIRE(stats.runs == 4);
    REQUIRE(stats.groups == 2);
    REQUIRE(stats.input_rows == 8);
    REQUIRE(stats.merge_inputs == 3);
    REQUIRE(stats.packed_rows == 3);
    REQUIRE(stats.output_rows == 3);
    REQUIRE(result == visible);
    std::erase_if(result, [](auto row) { return row.second % 100 != 7; });
    REQUIRE(result == rows{{3, 307}});
  }
  SECTION("a retraction at the first row suppresses all older adds and the final add survives")
  {
    data[3].kind = 1;
    data[6].kind = 2;
    REQUIRE(download(run()) == rows{{3, 307}, {4, 407}, {5, 8}});
    REQUIRE(stats.output_rows == 3);
  }
  SECTION("reinsert after delete across three runs")
  {
    data[5] = {1, -3, 3, 107};
    data[3] = {1, -2, 0, 607};
    REQUIRE(download(run()) == rows{{1, 607}, {3, 307}, {5, 8}});
  }
  struct bad_case {
    char const* name;
    char const* expected;
    std::function<void()> mutate;
    bool check_stats = false;
  };
  for (auto const& c : {
         bad_case{"equal losing versions",
                  "Paimon MERGE ambiguous sequence",
                  [&] { data[5].sequence = min; },
                  true},
         bad_case{"equal winning versions",
                  "Paimon MERGE ambiguous sequence",
                  [&] { data[5].sequence = -2; }},
         bad_case{
           "negative row kind on loser", "Paimon MERGE unknown kind", [&] { data[0].kind = -1; }},
         bad_case{"unknown row kind", "Paimon MERGE unknown kind", [&] { data[6].kind = 4; }},
         bad_case{"equal keys inside a batch with unchanged file endpoints",
                  "Paimon MERGE unordered run",
                  [&] { data[1].key = data[2].key; }},
         bad_case{"cross-batch disorder", "Paimon MERGE unordered run", [&] { data[1].key = 0; }},
         bad_case{"same key on both sides of a batch boundary within one run",
                  "Paimon MERGE unordered run",
                  [&] { data[1].key = data[0].key; }},
         bad_case{"wrong endpoint", "Paimon MERGE key bounds", [&] { data[2].key = 9; }},
         bad_case{"wrong file identity",
                  "Paimon MERGE file identity",
                  [&] { p.files[0].path = "unexpected"; }},
       }) {
    DYNAMIC_SECTION(c.name)
    {
      c.mutate();
      REQUIRE_THROWS_WITH(run(), c.expected);
      if (c.check_stats) REQUIRE(stats.runs == 99);
    }
  }
  SECTION("a delete tied with an update must fail before retry")
  {
    data[5] = {1, -2, 3, 107};
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE ambiguous sequence");
    data[5].sequence = -3;
    verify_reopen();
  }
  SECTION("a bad first group fails before retry")
  {
    data[0].kind = 4;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unknown kind");
    data[0].kind = 0;
    verify_reopen();
  }
  SECTION("failure in a later group publishes no partial count")
  {
    data.back().kind = 127;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unknown kind");
    data.back().kind = 0;
    verify_reopen();
  }
  SECTION("a fully retracted group does not end the split")
  {
    data[3].kind = 3;
    data[2].kind = 1;
    auto groups  = run();
    REQUIRE(groups.size() == 2);
    REQUIRE(groups.front()->num_rows() == 0);
    REQUIRE(download(groups.back()->view()) == rows{{5, 8}});
    REQUIRE(stats.runs == 4);
  }
  SECTION("allocator refuses a request, then a fresh grant succeeds")
  {
    rmm::mr::limiting_resource_adaptor tiny{resource{mr}, 1};
    mr = rmm::device_async_resource_ref{tiny};
    REQUIRE_THROWS_AS(run(), rmm::out_of_memory);
    mr = rmm::device_async_resource_ref{tracker};
    verify_reopen();
  }
  SECTION("signed extrema")
  {
    data[0].sequence = std::numeric_limits<int64_t>::max();
    REQUIRE(download(run()) == rows{{1, 107}, {3, 307}, {5, 8}});
  }
  SECTION("null system fields")
  {
    for (int i = 0; i < 3; ++i)
      REQUIRE_THROWS_WITH(run(i), "Paimon MERGE type or null");
  }
  SECTION("nullable payload")
  {
    auto groups = run(3);
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0]->view().column(1).null_count() == 2);
    REQUIRE(groups[1]->view().column(1).null_count() == 1);
  }
  SECTION("one byte short rejects the entire split, then retry at exact grant")
  {
    --budget;
    REQUIRE_THROWS_AS(run(), std::length_error);
    ++budget;
    verify_reopen();
  }
  SECTION("partial file")
  {
    p.files[0].row_count++;
    p.files[0].max_key = 4;
    budget             = deduplicate_workspace(p, 3, [](std::size_t i) { return i == 0 ? 2 : 1; });
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE incomplete file");
  }
  SECTION("all deleted")
  {
    for (auto& row : data)
      row.kind = 3;
    auto groups = run();
    REQUIRE(groups.size() == 2);
    REQUIRE(groups.front()->num_rows() == 0);
    REQUIRE(groups.back()->num_rows() == 0);
  }
  SECTION("stop requested from the device allocator")
  {
    interrupt_state state{mr, stop, 1};
    auto interrupt = interrupt_resource(state);
    mr             = rmm::device_async_resource_ref{interrupt};
    REQUIRE_THROWS_AS(run(), std::system_error);
    REQUIRE(stop.stop_requested());
    stop = std::stop_source{};
    mr   = state.upstream;
    verify_reopen();
  }
  SECTION("cancel before admission")
  {
    stop.request_stop();
    REQUIRE_THROWS_AS(run(), std::system_error);
    stop = std::stop_source{};
    verify_reopen();
  }
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
}

TEST_CASE("Paimon applies a stale-value filter after version resolution", "[paimon_deduplicate]")
{
  std::vector<std::vector<version>> writes{
    {{1, 1, 0, 107}, {2, 1, 0, 207}, {3, 1, 0, 307}, {4, 1, 0, 401}},
    {{1, 2, 2, 108}, {2, 2, 3, 207}, {3, 2, 3, 307}, {4, 2, 2, 407}},
    {{2, 3, 0, 607}, {4, 3, 2, 408}},
    {{1, 2, 0, 108}, {2, 3, 0, 607}, {4, 3, 0, 408}}};
  rows original{{1, 107}, {2, 207}, {3, 307}, {4, 401}};
  rows changed{{1, 108}, {4, 407}};
  rows restored{{1, 108}, {2, 607}, {4, 408}};
  auto stream = cudf::get_default_stream();
  auto verify = [&](std::vector<int> history, rows const& expected, rows const& filtered) {
    merge_layout plan;
    plan.groups.emplace_back();
    std::vector<std::unique_ptr<cudf::table>> owners;
    for (auto i : history) {
      auto const& write = writes.at(i);
      auto& owner       = owners.emplace_back(upload(write));
      plan.groups.front().runs.push_back({plan.files.size()});
      plan.files.push_back(
        {std::to_string(i), owner->num_rows(), write.front().key, write.back().key});
    }
    std::vector<decoded_merge_file> files;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      auto view = owners[i]->view();
      auto cut  = history[i] == 0 ? 2 : 1;
      files.push_back(
        {plan.files[i].path, cudf::slice(view, {0, cut, cut, view.num_rows()}, stream)});
    }
    auto out    = deduplicate(plan,
                           files,
                           3,
                           deduplicate_workspace(plan, files, 3),
                           stream,
                           cudf::get_current_device_resource_ref(),
                              {});
    auto result = download(out->view());
    REQUIRE(result == expected);
    std::erase_if(result, [](auto r) { return r.second % 100 != 7; });
    REQUIRE(result == filtered);
  };
  verify({0}, original, {{1, 107}, {2, 207}, {3, 307}});
  verify({1, 0}, changed, {{4, 407}});
  verify({0, 2, 1}, restored, {{2, 607}});
  verify({3}, restored, {{2, 607}});
  verify({0, 1}, changed, {{4, 407}});
}

TEST_CASE("Paimon releases partial merge allocations while retaining decoded inputs",
          "[paimon_deduplicate]")
{
  constexpr int n = 65536;
  merge_layout plan{{{"base", n, 0, n - 1}, {"delta", n, 0, n - 1}}, {{{{0}, {1}}}}};
  auto const workspace = deduplicate_workspace(plan, 2, [](std::size_t) { return 2; });
  REQUIRE(workspace < (16ULL << 20));
  auto stream    = cudf::get_default_stream();
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  auto mr = rmm::device_async_resource_ref{tracker};
  std::vector<version> data;
  rows expected;
  for (int i = 0; i < n; ++i)
    data.push_back({i, 1, 0, 107});
  for (int i = 0; i < n; ++i)
    data.push_back({i, 2, static_cast<int8_t>(i % 2 ? 2 : 3), 108});
  for (int i = 1; i < n; i += 2)
    expected.emplace_back(i, 108);
  bool const interleaved = GENERATE(false, true);
  CAPTURE(interleaved);
  if (interleaved) std::rotate(data.begin() + n / 2, data.begin() + n, data.begin() + n + 1);
  auto input          = upload(data, -1, mr);
  auto const retained = tracker.get_bytes_counter().value;
  REQUIRE(retained >= 2 * n * 25);
  auto const middle = interleaved ? n / 2 + 1 : n;
  auto batches =
    cudf::slice(input->view(), {0, n / 2, n / 2, middle, middle, n + 1, n + 1, 2 * n}, stream);
  if (interleaved) std::swap(batches[1], batches[2]);
  std::vector<decoded_merge_file> files{{"base", {batches[0], batches[1]}},
                                        {"delta", {batches[2], batches[3]}}};
  merge_stats stats{99};
  std::stop_source stop;
  auto run = [&](auto& limit) {
    std::unique_ptr<cudf::table> result;
    try {
      result = deduplicate(plan,
                           files,
                           2,
                           workspace,
                           stream,
                           rmm::device_async_resource_ref{limit},
                           sirius::scan_manager::preparation_stop_token{stop.get_token()},
                           &stats);
    } catch (...) {
      if (cudaStreamSynchronize(stream.get()) != cudaSuccess)
        throw std::runtime_error("failed to drain MERGE stream");
      throw;
    }
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
    return result;
  };
  constexpr int64_t small = 32 * n;
  rmm::mr::limiting_resource_adaptor tight{resource{mr}, small};
  REQUIRE_THROWS_AS(run(tight), rmm::out_of_memory);
  REQUIRE(stats.runs == 99);
  REQUIRE(tight.get_allocated_bytes() == 0);
  REQUIRE(tracker.get_bytes_counter().value == retained);
  auto const failed_peak = tracker.get_bytes_counter().peak;
  REQUIRE(failed_peak >= retained + n);
  REQUIRE(failed_peak <= retained + small);

  auto const large = static_cast<int64_t>(workspace);
  rmm::mr::limiting_resource_adaptor retry{resource{mr}, workspace};
  interrupt_state state{rmm::device_async_resource_ref{retry}, stop, 2 * n * sizeof(int64_t)};
  auto interrupt = interrupt_resource(state);
  REQUIRE_THROWS_AS(run(interrupt), std::system_error);
  REQUIRE(stop.stop_requested());
  REQUIRE(stats.runs == 99);
  REQUIRE(retry.get_allocated_bytes() == 0);
  REQUIRE(tracker.get_bytes_counter().value == retained);
  stop        = std::stop_source{};
  auto result = run(retry);
  REQUIRE(stats.runs == 2);
  REQUIRE(tracker.get_bytes_counter().peak > failed_peak);
  REQUIRE(tracker.get_bytes_counter().peak - retained <= large);
  REQUIRE(download(result->view()) == expected);
  REQUIRE(stats.merge_inputs == 2);
  REQUIRE(stats.packed_rows == (interleaved ? 2 * n : 0));
  REQUIRE(retry.get_allocated_bytes() >= expected.size() * 2 * sizeof(int64_t));
  result.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(retry.get_allocated_bytes() == 0);
  REQUIRE(tracker.get_bytes_counter().value == retained);
  input.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
}

TEST_CASE("Paimon admits independent batches under the full four-run packing grant",
          "[paimon_deduplicate]")
{
  constexpr int n = 16384;
  auto stream     = cudf::get_default_stream();
  merge_layout plan;
  auto& runs = plan.groups.emplace_back().runs;
  std::vector<std::unique_ptr<cudf::table>> owners;
  std::vector<decoded_merge_file> files;
  rows expected;
  for (int r : {1, 3, 0, 2}) {
    auto path = std::to_string(r);
    runs.push_back({files.size()});
    plan.files.push_back({path, n, 0, n - 1});
    auto& file = files.emplace_back(decoded_merge_file{path, {}});
    for (int first : {0, n / 2}) {
      std::vector<version> batch;
      for (int i = first; i < first + n / 2; ++i) {
        batch.push_back({i, r, 0, i + r});
        if (r == 3) expected.emplace_back(i, i + 3);
      }
      file.batches.push_back(owners.emplace_back(upload(batch))->view());
    }
  }
  auto grant = deduplicate_workspace(plan, files, 4);
  REQUIRE(grant > deduplicate_workspace(plan, 4));
  REQUIRE(grant < (8ULL << 20));
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::limiting_resource_adaptor cap{resource{cudf::get_current_device_resource_ref()}, grant};
  merge_stats stats{};
  auto run = [&](uint64_t bytes) {
    return deduplicate(
      plan, files, 4, bytes, stream, rmm::device_async_resource_ref{cap}, {}, &stats);
  };
  REQUIRE_THROWS_AS(run(grant - 1), std::length_error);
  REQUIRE(cap.get_allocated_bytes() == 0);
  REQUIRE(stats.runs == 0);
  auto result = run(grant);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(stats.merge_inputs == 4);
  REQUIRE(stats.packed_rows == 4 * n);
  REQUIRE(download(result->view()) == expected);
  result.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(cap.get_allocated_bytes() == 0);
}

TEST_CASE("Paimon keeps every winning column and its own validity across sorted runs",
          "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();
  merge_layout plan;
  plan.payload = {{merge_field::bigint}, {merge_field::decimal64, -2}, {merge_field::date}};
  auto& group  = plan.groups.emplace_back();
  std::vector<std::unique_ptr<cudf::table>> owners;
  std::vector<decoded_merge_file> files;
  std::map<int64_t, version> latest;
  std::mt19937 random{2903};
  constexpr auto lo = std::numeric_limits<int64_t>::min();
  constexpr auto hi = std::numeric_limits<int64_t>::max();
  for (int r : {2, 0, 3, 1}) {
    auto& run = group.runs.emplace_back();
    for (int part = 0; part < 2; ++part) {
      std::vector<version> data;
      for (int j = part * 32; j < (part + 1) * 32; ++j) {
        if ((j == 63 && r == 3) || (j >= 3 && j < 63 && random() % 4 == 0)) continue;
        auto key  = j == 0 ? lo : j == 63 ? hi : j;
        auto kind = static_cast<int8_t>(random() % 4);
        if (j == 0 || j == 63) kind = 2;
        if (j == 1) kind = r == 2 ? 3 : 0;
        if (j == 2) kind = r == 3 ? 3 : 0;
        version row{key, r, kind, r * 1000 + j, -r * 1000 - j, r * 100 - j};
        data.push_back(row);
        auto [it, inserted] = latest.emplace(key, row);
        if (!inserted && it->second.sequence < row.sequence) it->second = row;
      }
      REQUIRE(data.size() > 2);
      auto& owner = owners.emplace_back(upload(data, r % 2 ? 3 : 4, mr, true));
      auto n      = owner->num_rows();
      auto index  = files.size();
      run.push_back(index);
      plan.files.push_back({std::to_string(index), n, data.front().key, data.back().key});
      files.push_back({std::to_string(index), cudf::slice(owner->view(), {0, 2, 2, n}, stream)});
    }
  }
  merge_stats stats{};
  auto grant     = deduplicate_workspace(plan, files, 4);
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::limiting_resource_adaptor cap{resource{mr}, grant};
  auto resolve = [&] {
    return deduplicate(
      plan, files, 4, grant, stream, rmm::device_async_resource_ref{cap}, {}, &stats);
  };
  SECTION("incompatible decimal scale")
  {
    plan.payload[1].scale = -3;
    REQUIRE_THROWS_WITH(resolve(), "Paimon MERGE type or null");
  }
  SECTION("missing projected value")
  {
    plan.payload.pop_back();
    REQUIRE_THROWS_WITH(resolve(), "Paimon MERGE batch shape");
  }
  SECTION("row-wise reference including delete and reinsert")
  {
    auto result = resolve();
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
    REQUIRE(stats.merge_inputs == 4);
    REQUIRE(stats.packed_rows == stats.input_rows);
    REQUIRE(stats.input_rows > 0);
    auto t = result->view();
    REQUIRE(t.num_columns() == 4);
    REQUIRE(t.column(0).type().id() == cudf::type_id::INT64);
    REQUIRE(t.column(1).type().id() == cudf::type_id::INT64);
    REQUIRE(t.column(2).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    REQUIRE(t.column(3).type().id() == cudf::type_id::TIMESTAMP_DAYS);
    auto keys   = copy_col<int64_t>(t.column(0), stream);
    auto values = copy_col<int64_t>(t.column(1), stream);
    auto cents  = copy_col<int64_t>(t.column(2), stream);
    auto days   = copy_col<int32_t>(t.column(3), stream);
    int i       = 0;
    for (auto const& [key, row] : latest) {
      if (row.kind == 1 || row.kind == 3) continue;
      REQUIRE(i < t.num_rows());
      REQUIRE(keys[i] == key);
      REQUIRE(days[i] == row.day);
      bool has_value = row.sequence % 2 == 0;
      REQUIRE(cudf::get_element(t.column(1), i, stream)->is_valid(stream) == has_value);
      REQUIRE(cudf::get_element(t.column(2), i, stream)->is_valid(stream) != has_value);
      if (has_value)
        REQUIRE(values[i] == row.value);
      else
        REQUIRE(cents[i] == row.cents);
      ++i;
    }
    REQUIRE(i == t.num_rows());
    REQUIRE(keys.front() == lo);
    REQUIRE(keys.back() == hi);
  }
}

TEST_CASE("Paimon slices complete physical files before following merge runs",
          "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  merge_layout layout{{{"delta", 2, 1, 3}, {"base", 3, 1, 3}}, {{{{1}, {0}}}}};
  sirius::op::scan::lineage_domain domain{{{"delta", 2}, {"base", 3}},
                                          {{0, 0, 1}, {0, 1, 1}, {1, 0, 3}}};
  auto table = upload({{1, 2, 2, 10}, {3, 2, 3, 30}, {1, 1, 0, 11}, {2, 1, 0, 22}, {3, 1, 0, 33}});
  auto split = [&] { return split_merge_input(layout, domain, table->view(), stream); };
  SECTION("overlapping keys across two files with fragmented lineage")
  {
    auto files = split();
    REQUIRE(files.size() == 2);
    REQUIRE(files[0].batches.size() == 1);
    REQUIRE(files[0].batches[0].num_rows() == 2);
    REQUIRE(files[1].batches.at(0).column(0).data<int64_t>() ==
            table->view().column(0).data<int64_t>() + 2);
    auto result = deduplicate(layout,
                              files,
                              2,
                              deduplicate_workspace(layout, files, 2),
                              stream,
                              cudf::get_current_device_resource_ref(),
                              {});
    REQUIRE(download(result->view()) == rows{{1, 10}, {2, 22}});
  }
  struct slice_error {
    char const* name;
    char const* expected;
    std::function<void()> mutate;
  };
  for (auto const& c : {
         slice_error{"reordered physical files",
                     "Paimon MERGE file identity mismatch",
                     [&] { std::swap(domain.files[0], domain.files[1]); }},
         slice_error{"overlap with unchanged total length",
                     "Invalid Paimon MERGE row range",
                     [&] { domain.file_runs[1].first = 0; }},
         slice_error{
           "gap", "Invalid Paimon MERGE row range", [&] { domain.file_runs[1].first = 2; }},
         slice_error{"missing final rows",
                     "Incomplete Paimon MERGE file",
                     [&] { --domain.file_runs.back().count; }},
         slice_error{"extra file run",
                     "Extra Paimon MERGE input",
                     [&] { domain.file_runs.push_back({0, 0, 1}); }},
         slice_error{"reordered file runs",
                     "Incomplete Paimon MERGE file",
                     [&] { std::swap(domain.file_runs[0], domain.file_runs[2]); }},
       }) {
    DYNAMIC_SECTION(c.name)
    {
      c.mutate();
      REQUIRE_THROWS_WITH(split(), c.expected);
    }
  }
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

TEST_CASE("Paimon packs hundreds of nonadjacent batches under the workspace cap",
          "[paimon_deduplicate]")
{
  constexpr int n = 512;
  merge_layout plan{{{"a", n, 0, n - 1}}, {{{{0}}}}};
  std::vector<version> data;
  rows expected;
  std::vector<cudf::size_type> ranges;
  for (int i = 0; i < n; ++i) {
    data.push_back({i, 0, 0, i});
    data.push_back({-1, 0, 0, -1});
    ranges.push_back(2 * i);
    ranges.push_back(2 * i + 1);
    expected.emplace_back(i, i);
  }
  auto table = upload(data);
  rmm::cuda_stream stream;
  std::vector<decoded_merge_file> files{
    {"a", cudf::slice(table->view(), ranges, ::cuda::stream_ref{stream})}};
  auto grant = deduplicate_workspace(plan, files, 1);
  REQUIRE(grant == deduplicate_workspace(plan, 1, merge_storage::independent_batches));
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::limiting_resource_adaptor cap{resource{cudf::get_current_device_resource_ref()}, grant};
  merge_stats stats{};
  auto result = deduplicate(plan,
                            files,
                            1,
                            grant,
                            ::cuda::stream_ref{stream},
                            rmm::device_async_resource_ref{cap},
                            {},
                            &stats);
  REQUIRE(cudaStreamSynchronize(::cuda::stream_ref{stream}.get()) == cudaSuccess);
  REQUIRE(stats.packed_rows == n);
  REQUIRE(download(result->view()) == expected);
}

TEST_CASE("Paimon packs fragmented date runs and checks every section boundary",
          "[paimon_deduplicate]")
{
  merge_layout plan{{{"a", 2, 1, 2}, {"b", 2, 3, 4}, {"c", 2, 5, 6}, {"d", 2, 7, 8}},
                    {{{{0, 1}}}, {{{2, 3}}}}};
  plan.payload   = {{merge_field::date}};
  auto stream    = cudf::get_default_stream();
  using resource = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  merge_stats stats{99};
  auto run = [&](int first_key) {
    std::vector<version> input;
    for (int k = 1; k <= 8; ++k) {
      // Omit every other row so that even a single run has to be packed.
      input.push_back({k == 5 ? first_key : k, 1, 0, 0, 0, -k});
      input.push_back({});
    }
    auto table = upload(input, -1, cudf::get_current_device_resource_ref(), true);
    auto v     = table->view();
    cudf::table_view dates{
      std::vector<cudf::column_view>{v.column(0), v.column(1), v.column(2), v.column(5)}};
    std::vector<decoded_merge_file> files;
    int i = 0;
    for (auto const& f : plan.files) {
      files.push_back({f.path, cudf::slice(dates, {i, i + 1, i + 2, i + 3}, stream)});
      i += 4;
    }
    auto const grant = deduplicate_workspace(plan, files, 1);
    rmm::mr::limiting_resource_adaptor cap{resource{rmm::device_async_resource_ref{tracker}},
                                           grant};
    auto reduce = [&](uint64_t bytes) {
      return deduplicate_groups(
        plan, files, 1, bytes, stream, rmm::device_async_resource_ref{cap}, {}, &stats);
    };
    REQUIRE_THROWS_MATCHES(reduce(grant - 1),
                           std::length_error,
                           Catch::Matchers::Message("Paimon MERGE workspace limit"));
    REQUIRE(stats.runs == 99);
    REQUIRE(tracker.get_bytes_counter().peak == 0);
    auto outputs = reduce(grant);
    REQUIRE(outputs.size() == 2);
    REQUIRE(stats.packed_rows == 8);
    REQUIRE(stats.merge_inputs == 0);
    REQUIRE(stats.output_rows == 8);
    for (int section = 0; section < 2; ++section) {
      auto t = outputs[section]->view();
      auto k = 4 * section + 1;
      REQUIRE(t.num_columns() == 2);
      REQUIRE(t.column(1).type().id() == cudf::type_id::TIMESTAMP_DAYS);
      REQUIRE(copy_col<int64_t>(t.column(0), stream) ==
              std::vector<int64_t>{k, k + 1, k + 2, k + 3});
      REQUIRE(copy_col<int32_t>(t.column(1), stream) ==
              std::vector<int32_t>{-k, -k - 1, -k - 2, -k - 3});
    }
    auto const peak = tracker.get_bytes_counter().peak;
    CAPTURE(peak, grant);
    REQUIRE(peak > 0);
    REQUIRE(peak <= static_cast<int64_t>(grant));
  };
  SECTION("explicit file bounds and one fragmented run per section") { run(5); }
  SECTION("only decoded endpoints reveal equal adjacent section keys")
  {
    plan.decoded_bounds = true;
    for (auto& file : plan.files) {
      file.min_key.reset();
      file.max_key.reset();
    }
    REQUIRE_THROWS_WITH(run(4), "Paimon MERGE unordered run or section");
    REQUIRE(stats.runs == 99);
    REQUIRE(stats.output_rows == 0);
    REQUIRE(tracker.get_bytes_counter().peak > 0);
  }
  REQUIRE(tracker.get_bytes_counter().value == 0);
}

TEST_CASE("Paimon suppresses an older insert across a selection boundary", "[paimon_deduplicate]")
{
  // In merged order the delete and its older insert straddle a 1024-row
  // boundary. Both inputs are nonzero-offset slices of the same allocation.
  constexpr int n = 1024;
  merge_layout plan{{{"base", n + 1, 0, n}, {"delta", 1, n - 1, n - 1}}, {{{{0}, {1}}}}};
  std::vector<version> data{{-1, 0, -1, 0}};
  rows expected;
  for (int i = 0; i <= n; ++i) {
    data.push_back({i, 1, 0, i + 1});
    if (i != n - 1) expected.emplace_back(i, i + 1);
  }
  data.push_back({n - 1, 2, 3, 0});
  auto stream = cudf::get_default_stream();
  auto input  = upload(data);
  auto parts  = cudf::slice(input->view(), {1, n + 2, n + 2, n + 3}, stream);
  std::vector<decoded_merge_file> files{{"base", {parts[0]}}, {"delta", {parts[1]}}};
  merge_stats stats{99};
  auto run = [&] {
    return deduplicate(plan,
                       files,
                       2,
                       deduplicate_workspace(plan, files, 2),
                       stream,
                       cudf::get_current_device_resource_ref(),
                       {},
                       &stats);
  };
  SECTION("neither the older insert nor the prefix sentinel survives")
  {
    auto output = run();
    REQUIRE(download(output->view()) == expected);
    REQUIRE(stats.input_rows == n + 2);
    REQUIRE(stats.output_rows == n);
  }
  SECTION("empty input cannot reach adjacent comparison")
  {
    files[1].batches = cudf::slice(input->view(), {1, 1}, stream);
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE batch shape");
    REQUIRE(stats.runs == 99);
  }
}

TEST_CASE("Paimon single-row merge keeps an insert in its own group", "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  merge_layout layout{{{"only", 1, 7, 7}}, {{{{0}}}}};
  auto table = upload({{7, 0, 0, 17}});
  std::vector<decoded_merge_file> files{{"only", {table->view()}}};
  auto result = deduplicate(layout,
                            files,
                            1,
                            deduplicate_workspace(layout, files, 1),
                            stream,
                            cudf::get_current_device_resource_ref(),
                            {});
  REQUIRE(download(result->view()) == rows{{7, 17}});
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

TEST_CASE("Paimon merges touching endpoints across interleaved multi-file runs",
          "[paimon_deduplicate]")
{
  merge_layout plan{{{"a", 2, 1, 2}, {"b", 2, 2, 3}, {"c", 2, 3, 4}, {"d", 2, 4, 5}},
                    {{{{0, 2}, {1, 3}}}}};
  auto stream = cudf::get_default_stream();
  std::vector<version> data{{1, 1, 0, 10},
                            {2, -1, 2, 20},
                            {2, -2, 3, 21},
                            {3, 9, 3, 31},
                            {3, 8, 0, 30},
                            {4, 4, 1, 40},
                            {4, 5, 0, 41},
                            {5, 1, 0, 50}};
  bool const reverse = GENERATE(false, true);
  CAPTURE(reverse);
  if (reverse) std::reverse(plan.groups.front().runs.begin(), plan.groups.front().runs.end());
  auto input = upload(data);
  std::vector<decoded_merge_file> files;
  cudf::size_type i = 0;
  for (auto const& f : plan.files) {
    files.push_back({f.path, cudf::slice(input->view(), {i, i + 1, i + 1, i + 2}, stream)});
    i += 2;
  }
  merge_stats stats{};
  auto result = deduplicate(plan,
                            files,
                            2,
                            deduplicate_workspace(plan, files, 2),
                            stream,
                            cudf::get_current_device_resource_ref(),
                            {},
                            &stats);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(download(result->view()) == rows{{1, 10}, {2, 20}, {4, 41}, {5, 50}});
  REQUIRE(stats.merge_inputs == 2);
  REQUIRE(stats.packed_rows == 8);
}

TEST_CASE("Paimon one run preserves file and batch boundaries", "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  merge_layout plan{{{"a", 2, 1, 2}, {"b", 2, 3, 4}}, {{{{0, 1}}}}};
  auto table = upload({{1, 0, 0, 11}, {2, 0, 0, 22}, {3, 0, 2, 33}, {4, 0, 3, 44}});
  auto v     = cudf::slice(table->view(), {0, 2, 2, 3, 3, 4}, stream);
  std::vector<decoded_merge_file> files{{"a", {v[0]}}, {"b", {v[1], v[2]}}};
  merge_stats stats{};
  auto run = [&] {
    return deduplicate(plan,
                       files,
                       1,
                       deduplicate_workspace(plan, files, 1),
                       stream,
                       cudf::get_current_device_resource_ref(),
                       {},
                       &stats);
  };
  files[0].batches.push_back(cudf::slice(table->view(), {0, 0}, stream).front());
  REQUIRE_THROWS_WITH(run(), "Paimon MERGE batch shape");
  files[0].batches.pop_back();
  auto original       = files[0].batches[0];
  files[0].batches[0] = cudf::table_view{
    {original.column(0), original.column(1), original.column(3), original.column(2)}};
  REQUIRE_THROWS_WITH(run(), "Paimon MERGE type or null");
  files[0].batches[0] = original;
  rows expected{{1, 11}, {2, 22}, {3, 33}};
  REQUIRE(download(run()->view()) == expected);
  REQUIRE(stats.merge_inputs == 0);
  REQUIRE(stats.packed_rows == 0);
  // Same data and adjacent offsets. Only the first slice uses an all-null mask.
  // Borrowing it across the boundary would also null out the third winner.
  {
    auto masked = upload({{1, 0, 0, 11}, {2, 0, 0, 22}, {3, 0, 2, 33}, {4, 0, 3, 44}}, 3);
    auto value  = original.column(3);
    cudf::column_view nulls{
      value.type(), value.size(), value.head(), masked->view().column(3).null_mask(), value.size()};
    files[0].batches[0] =
      cudf::table_view{{original.column(0), original.column(1), original.column(2), nulls}};
    auto result = run();
    REQUIRE(stats.packed_rows == 4);
    auto out = result->view().column(1);
    REQUIRE(out.size() == 3);
    REQUIRE(out.null_count() == 2);
    REQUIRE((copy_mask(out, stream).front() & 7U) == 4U);
    REQUIRE(copy_col<int64_t>(out, stream).back() == 33);
    files[0].batches[0] = original;
  }
  auto other = upload({{3, 0, 2, 303}});
  auto c     = v[1];
  files[1].batches[0] =
    cudf::table_view{{c.column(0), c.column(1), c.column(2), other->view().column(3)}};
  expected.back().second = 303;
  REQUIRE(download(run()->view()) == expected);
  REQUIRE(stats.merge_inputs == 0);
  REQUIRE(stats.packed_rows == 4);
  files[1].batches[0] = c;
  std::swap(files[1].batches[0], files[1].batches[1]);
  REQUIRE_THROWS_WITH(run(), "Paimon MERGE unordered run");
  std::swap(files[1].batches[0], files[1].batches[1]);
  std::swap(plan.groups.front().runs.front()[0], plan.groups.front().runs.front()[1]);
  REQUIRE_THROWS_AS(run(), std::invalid_argument);
  plan.groups = {{{{0}}}, {{{1}}}};
  REQUIRE_THROWS_WITH(run(), "Expected one Paimon merge group");
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}
}  // namespace
