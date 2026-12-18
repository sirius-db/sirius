// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/deduplicate.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <system_error>
#include <utility>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using rows = std::vector<std::pair<int64_t, int64_t>>;
struct version {
  int64_t key, sequence;
  int8_t kind;
  int64_t value;
};

std::unique_ptr<cudf::table> upload(
  std::vector<version> const& data,
  int null_column                   = -1,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
{
  auto stream = cudf::get_default_stream();
  std::vector<std::unique_ptr<cudf::column>> cols;
  auto add = [&]<typename T>(T version::* field, cudf::type_id id) {
    std::vector<T> host;
    for (auto row : data)
      host.push_back(row.*field);
    auto col = cudf::make_fixed_width_column(cudf::data_type{id},
                                             static_cast<cudf::size_type>(host.size()),
                                             null_column == static_cast<int>(cols.size())
                                               ? cudf::mask_state::ALL_NULL
                                               : cudf::mask_state::UNALLOCATED,
                                             stream,
                                             mr);
    REQUIRE(cudaMemcpyAsync(col->mutable_view().head(),
                            host.data(),
                            host.size() * sizeof(T),
                            cudaMemcpyHostToDevice,
                            stream.get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
    cols.push_back(std::move(col));
  };
  add(&version::key, cudf::type_id::INT64);
  add(&version::sequence, cudf::type_id::INT64);
  add(&version::kind, cudf::type_id::INT8);
  add(&version::value, cudf::type_id::INT64);
  return std::make_unique<cudf::table>(std::move(cols));
}

rows download(cudf::table_view t)
{
  REQUIRE(t.num_columns() == 2);
  auto stream = cudf::get_default_stream();
  rows out(t.num_rows());
  for (int i = 0; i < 2; ++i) {
    auto c = t.column(i);
    REQUIRE(c.type().id() == cudf::type_id::INT64);
    REQUIRE_FALSE(c.has_nulls());
    if (out.empty()) continue;
    std::vector<int64_t> data(out.size());
    REQUIRE(cudaMemcpyAsync(data.data(),
                            c.data<int64_t>(),
                            data.size() * sizeof(int64_t),
                            cudaMemcpyDeviceToHost,
                            stream.get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
    for (size_t j = 0; j < out.size(); ++j)
      (i ? out[j].second : out[j].first) = data[j];
  }
  return out;
}

TEST_CASE("Paimon GPU merges signed versions before filtering or dropping retractions",
          "[paimon_deduplicate]")
{
  merge_layout p{{{"a", 3, 1, 3}, {"b", 2, 1, 2}, {"c", 1, 1, 1}, {"d", 1, 4, 4}, {"e", 1, 5, 5}},
                 {{{{1, 3}, {0}, {2}}}, {{{4}}}}};
  auto budget    = deduplicate_workspace(p, 3);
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
      auto result = deduplicate(p,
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
    REQUIRE(tracker.get_bytes_counter().value == 0);
    REQUIRE(download(run()->view()) == visible);
    REQUIRE(stats.runs == 4);
  };
  SECTION("all kinds with obsolete hit and negative winner")
  {
    auto result = download(run()->view());
    REQUIRE(stats.runs == 4);
    REQUIRE(result == visible);
    std::erase_if(result, [](auto row) { return row.second % 100 != 7; });
    rows hits{{3, 307}};
    REQUIRE(result == hits);
  }
  SECTION("reinsert after delete across three runs")
  {
    // File order is deliberately different from version order. The first
    // batch contains the stale hit, the last run holds the intermediate delete.
    data[5] = {1, -3, 3, 107};
    data[3] = {1, -2, 0, 607};
    rows expected{{1, 607}, {3, 307}, {5, 8}};
    REQUIRE(download(run()->view()) == expected);
  }
  SECTION("equal losing versions")
  {
    data[5].sequence = min;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE ambiguous sequence");
    REQUIRE(stats.runs == 99);
  }
  SECTION("equal winning versions")
  {
    data[5].sequence = -2;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE ambiguous sequence");
  }
  SECTION("a delete tied with an update must fail before retry")
  {
    data[5] = {1, -2, 3, 107};
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE ambiguous sequence");
    data[5].sequence = -3;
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
    // Key 1 has older inserts. Dropping its winning delete early revives it.
    data[3].kind = 3;
    data[2].kind = 1;
    rows expected{{5, 8}};
    REQUIRE(download(run()->view()) == expected);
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
    rows expected{{1, 107}, {3, 307}, {5, 8}};
    REQUIRE(download(run()->view()) == expected);
  }
  SECTION("negative row kind on loser")
  {
    data[0].kind = -1;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unknown kind");
  }
  SECTION("unknown row kind")
  {
    data[6].kind = 4;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unknown kind");
  }
  SECTION("null system fields")
  {
    for (int i = 0; i < 3; ++i)
      REQUIRE_THROWS_WITH(run(i), "Paimon MERGE type or null");
  }
  SECTION("nullable payload") { REQUIRE(run(3)->view().column(1).null_count() == 3); }
  SECTION("cross-batch disorder")
  {
    data[1].key = 0;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unordered run");
  }
  SECTION("same key on both sides of a batch boundary within one run")
  {
    data[1].key = data[0].key;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unordered run");
  }
  SECTION("wrong endpoint")
  {
    data[2].key = 9;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE key bounds");
  }
  SECTION("wrong file identity")
  {
    p.files[0].path = "unexpected";
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE file identity");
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
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE incomplete file");
  }
  SECTION("all deleted")
  {
    for (auto& row : data)
      row.kind = 3;
    REQUIRE(run()->num_rows() == 0);
  }
  SECTION("stop requested from the device allocator")
  {
    struct context {
      rmm::device_async_resource_ref upstream;
      std::stop_source& source;
    } state{mr, stop};
    rmm::mr::callback_memory_resource interrupt{
      [](::cuda::stream_ref s, std::size_t n, std::size_t align, void* arg) -> void* {
        auto& c = *static_cast<context*>(arg);
        auto p  = c.upstream.allocate(s, n, align);
        c.source.request_stop();
        return p;
      },
      [](::cuda::stream_ref s, void* p, std::size_t n, std::size_t align, void* arg) {
        static_cast<context*>(arg)->upstream.deallocate(s, p, n, align);
      },
      &state,
      &state};
    mr = rmm::device_async_resource_ref{interrupt};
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

TEST_CASE("Paimon Q15 resolves a repeated key before value filtering", "[paimon_deduplicate]")
{
  // Three writes followed by compaction. Payloads intentionally include stale
  // matches, a delete that must win, and a reinsert that must survive.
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
      auto n            = owner->num_rows();
      plan.groups.front().runs.push_back({plan.files.size()});
      plan.files.push_back({std::to_string(i), n, write.front().key, write.back().key});
    }
    std::vector<decoded_merge_file> files;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      auto view = owners[i]->view();
      // Key 2 moves from the first batch to the second on delete, then
      // back to the first on reinsert. Batch-local reduction loses this history.
      auto cut = history[i] == 0 ? 2 : 1;
      files.push_back(
        {plan.files[i].path, cudf::slice(view, {0, cut, cut, view.num_rows()}, stream)});
    }
    auto out    = deduplicate(plan,
                           files,
                           3,
                           deduplicate_workspace(plan, 3),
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
  // Two fragmented runs. The additional grant can hold one joined run
  // (25 bytes/row) but not both. No returned table exists at this point.
  constexpr int n = 65536;
  merge_layout plan{{{"base", n, 0, n - 1}, {"delta", n, 0, n - 1}}, {{{{0}, {1}}}}};
  auto const workspace = deduplicate_workspace(plan, 2);
  auto stream          = cudf::get_default_stream();
  using resource       = cuda::mr::any_resource<cuda::mr::device_accessible>;
  rmm::mr::statistics_resource_adaptor tracker{resource{cudf::get_current_device_resource_ref()}};
  auto mr = rmm::device_async_resource_ref{tracker};
  std::vector<version> data;
  rows expected;
  for (int i = 0; i < n; ++i)
    data.push_back({i, 1, 0, 107});
  for (int i = 0; i < n; ++i) {
    auto const kind = static_cast<int8_t>(i % 2 ? 2 : 3);
    data.push_back({i, 2, kind, 108});
  }
  for (int i = 1; i < n; i += 2)
    expected.emplace_back(i, 108);
  auto input          = upload(data, -1, mr);
  auto const retained = tracker.get_bytes_counter().value;
  REQUIRE(retained >= 2 * n * 25);
  auto batches = cudf::slice(input->view(), {0, n / 2, n / 2, n, n, n + 1, n + 1, 2 * n}, stream);
  std::vector<decoded_merge_file> files{{"base", {batches[0], batches[1]}},
                                        {"delta", {batches[2], batches[3]}}};
  merge_stats stats{99};
  // The logical check admits both attempts. Limit the actual requests
  // above the retained input and measure only bytes routed through mr.
  auto run = [&](rmm::mr::limiting_resource_adaptor& limit) {
    std::unique_ptr<cudf::table> result;
    try {
      result = deduplicate(
        plan, files, 2, workspace, stream, rmm::device_async_resource_ref{limit}, {}, &stats);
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
  REQUIRE(failed_peak >= retained + 25 * n);
  REQUIRE(failed_peak <= retained + small);

  constexpr int64_t large = 64 * 1024 * 1024;
  rmm::mr::limiting_resource_adaptor retry{resource{mr}, large};
  auto result = run(retry);
  REQUIRE(stats.runs == 2);
  REQUIRE(tracker.get_bytes_counter().peak > failed_peak);
  REQUIRE(tracker.get_bytes_counter().peak <= retained + large);
  REQUIRE(download(result->view()) == expected);
  REQUIRE(retry.get_allocated_bytes() >= expected.size() * 2 * sizeof(int64_t));
  result.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(retry.get_allocated_bytes() == 0);
  REQUIRE(tracker.get_bytes_counter().value == retained);
  input.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
}
}  // namespace
