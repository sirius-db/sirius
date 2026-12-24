// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/row_lineage.hpp"
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/append_source.hpp"
#include "op/scan/paimon/sdk_merge_decode.hpp"
#include "utils/local_ioctx.hpp"
#endif

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <random>
#include <system_error>
#include <thread>
#include <utility>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using rows = std::vector<std::pair<int64_t, int64_t>>;
struct interrupt_state {
  rmm::device_async_resource_ref upstream;
  std::stop_source& source;
  size_t threshold;
};
auto interrupt_resource(interrupt_state& state)
{
  return rmm::mr::callback_memory_resource{
    [](::cuda::stream_ref s, std::size_t n, std::size_t align, void* arg) -> void* {
      auto& c = *static_cast<interrupt_state*>(arg);
      auto p  = c.upstream.allocate(s, n, align);
      if (n >= c.threshold) c.source.request_stop();
      return p;
    },
    [](::cuda::stream_ref s, void* p, std::size_t n, std::size_t align, void* arg) {
      static_cast<interrupt_state*>(arg)->upstream.deallocate(s, p, n, align);
    },
    &state,
    &state};
}

struct version {
  int64_t key, sequence;
  int8_t kind;
  int64_t value;
  int64_t cents{};
  int32_t day{};
};

std::unique_ptr<cudf::table> upload(
  std::vector<version> const& data,
  int null_column                   = -1,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool wide                         = false)
{
  auto stream = cudf::get_default_stream();
  std::vector<std::unique_ptr<cudf::column>> cols;
  auto add = [&]<typename T>(T version::* field, cudf::type_id id, int32_t scale = 0) {
    std::vector<T> host;
    for (auto row : data)
      host.push_back(row.*field);
    auto col = cudf::make_fixed_width_column(
      id == cudf::type_id::DECIMAL64 ? cudf::data_type{id, scale} : cudf::data_type{id},
      static_cast<cudf::size_type>(host.size()),
      null_column == static_cast<int>(cols.size()) ? cudf::mask_state::ALL_NULL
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
  if (wide) {
    add(&version::cents, cudf::type_id::DECIMAL64, -2);
    add(&version::day, cudf::type_id::TIMESTAMP_DAYS);
  }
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

rows download(std::vector<std::unique_ptr<cudf::table>> const& groups)
{
  rows out;
  for (auto const& group : groups) {
    auto part = download(group->view());
    out.insert(out.end(), part.begin(), part.end());
  }
  return out;
}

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
    // Only b+d are nonadjacent. The second group has no merge.
    REQUIRE(stats.merge_inputs == 3);
    REQUIRE(stats.packed_rows == 3);
    REQUIRE(stats.output_rows == 3);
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
    REQUIRE(download(run()) == expected);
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
    // Key 1 has older inserts. Dropping its winning delete early revives it.
    data[3].kind = 3;
    data[2].kind = 1;
    rows expected{{5, 8}};
    auto groups = run();
    REQUIRE(groups.size() == 2);
    REQUIRE(groups.front()->num_rows() == 0);
    REQUIRE(download(groups.back()->view()) == expected);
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
    REQUIRE(download(run()) == expected);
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
  SECTION("nullable payload")
  {
    auto groups = run(3);
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0]->view().column(1).null_count() == 2);
    REQUIRE(groups[1]->view().column(1).null_count() == 1);
  }
  SECTION("equal keys inside a batch with unchanged file endpoints")
  {
    data[1].key = data[2].key;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unordered run");
  }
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
  // The decoder retains both fragmented runs throughout failure and retry.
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
  for (int i = 0; i < n; ++i) {
    auto const kind = static_cast<int8_t>(i % 2 ? 2 : 3);
    data.push_back({i, 2, kind, 108});
  }
  for (int i = 1; i < n; i += 2)
    expected.emplace_back(i, 108);
  // Place the first delta row between the two base batches to force
  // both runs through packing under the same grant as adjacent slices.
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
  // The logical check admits both attempts. Limit the actual requests
  // above the retained input and measure only bytes routed through mr.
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
  // Wait for an allocation as large as a packed or merged BIGINT column. The
  // earlier scalar and per-chunk validation buffers are much smaller.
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
  // Two files per run, two batches per file. Even runs have null amounts,
  // odd runs have null BIGINTs. The endpoints force both validity transitions.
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
    auto host = [&]<class T>(int column, T) {
      auto col = t.column(column);
      std::vector<T> values(t.num_rows());
      REQUIRE(cudaMemcpy(values.data(),
                         col.head<T>() + col.offset(),
                         values.size() * sizeof(T),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      return values;
    };
    auto keys   = host(0, int64_t{});
    auto values = host(1, int64_t{});
    auto cents  = host(2, int64_t{});
    auto days   = host(3, int32_t{});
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
    rows expected{{1, 10}, {2, 22}};
    auto result = deduplicate(layout,
                              files,
                              2,
                              deduplicate_workspace(layout, files, 2),
                              stream,
                              cudf::get_current_device_resource_ref(),
                              {});
    REQUIRE(download(result->view()) == expected);
  }
  SECTION("reordered physical files")
  {
    std::swap(domain.files[0], domain.files[1]);
    REQUIRE_THROWS_WITH(split(), "Paimon MERGE file identity mismatch");
  }
  SECTION("overlap with unchanged total length")
  {
    domain.file_runs[1].first = 0;
    REQUIRE_THROWS_WITH(split(), "Invalid Paimon MERGE row range");
  }
  SECTION("gap")
  {
    domain.file_runs[1].first = 2;
    REQUIRE_THROWS_WITH(split(), "Invalid Paimon MERGE row range");
  }
  SECTION("missing final rows")
  {
    --domain.file_runs.back().count;
    REQUIRE_THROWS_WITH(split(), "Incomplete Paimon MERGE file");
  }
  SECTION("extra file run")
  {
    domain.file_runs.push_back({0, 0, 1});
    REQUIRE_THROWS_WITH(split(), "Extra Paimon MERGE input");
  }
  SECTION("reordered file runs")
  {
    std::swap(domain.file_runs[0], domain.file_runs[2]);
    REQUIRE_THROWS_WITH(split(), "Incomplete Paimon MERGE file");
  }
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

sirius::op::scan::owning_table_view leased_input(std::weak_ptr<int>& grant,
                                                 std::vector<version> const& data)
{
  struct owner {
    std::shared_ptr<int> lease;
    std::unique_ptr<cudf::table> table;
  };
  owner input{std::make_shared<int>(0), upload(data)};
  grant     = input.lease;
  auto view = input.table->view();
  return sirius::op::scan::owning_table_view{std::move(input), view};
}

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
    auto copy_col = []<class T>(cudf::column_view col, T, rmm::cuda_stream const& s) {
      std::vector<T> out(col.size());
      REQUIRE(cudaMemcpyAsync(out.data(),
                              col.head<T>() + col.offset(),
                              out.size() * sizeof(T),
                              cudaMemcpyDeviceToHost,
                              s.value()) == cudaSuccess);
      s.synchronize();
      return out;
    };
    auto copy_mask = [](cudf::column_view col, rmm::cuda_stream const& s) {
      REQUIRE(col.null_mask() != nullptr);
      std::size_t const words = (static_cast<std::size_t>(col.offset() + col.size()) + 31) / 32;
      std::vector<cudf::bitmask_type> out(words);
      REQUIRE(cudaMemcpyAsync(out.data(),
                              col.null_mask(),
                              out.size() * sizeof(cudf::bitmask_type),
                              cudaMemcpyDeviceToHost,
                              s.value()) == cudaSuccess);
      s.synchronize();
      return out;
    };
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
      struct wide_owner {
        std::shared_ptr<int> lease;
        std::unique_ptr<cudf::table> table;
      };
      wide_owner input{std::make_shared<int>(0),
                       upload(data, 4, cudf::get_current_device_resource_ref(), true)};
      auto view = input.table->view();
      rmm::cuda_stream stream;
      merge_stats stats{};
      auto const grant = deduplicate_workspace(plan, count);
      auto result      = merge_owned(plan,
                                domain,
                                sirius::op::scan::owning_table_view{std::move(input), view},
                                count,
                                grant,
                                grant,
                                ::cuda::stream_ref{stream},
                                cudf::get_current_device_resource_ref(),
                                     {},
                                stats);
      auto const t     = result.view();
      int const w      = count - 1;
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
      REQUIRE(copy_col(t.column(0), int64_t{}, stream) == std::vector<int64_t>{1, 2, 5});
      REQUIRE(copy_col(t.column(1), int64_t{}, stream) ==
              std::vector<int64_t>{w * 10 + 1, w * 10 + 2, w * 10 + 3});
      REQUIRE(copy_col(t.column(3), int32_t{}, stream) ==
              std::vector<int32_t>{w * 10 + 11, w * 10 + 12, w * 10 + 13});
      auto const mask = copy_mask(t.column(2), stream);
      for (cudf::size_type j = 0; j < t.num_rows(); ++j) {
        auto const bit = static_cast<std::size_t>(t.column(2).offset() + j);
        REQUIRE(((mask[bit / 32] >> (bit % 32)) & 1U) == 0U);
      }
    }
    if (count == 32) {
      // 65,536 packed rows across 32 two-file runs exercise multi-MiB cuDF merge
      // buffers under merge_owned's exact limiting_resource_adaptor cap.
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
      struct wide_owner {
        std::shared_ptr<int> lease;
        std::unique_ptr<cudf::table> table;
      };
      wide_owner input{std::make_shared<int>(0),
                       upload(data, 4, cudf::get_current_device_resource_ref(), true)};
      std::vector<cudf::bitmask_type> cents_bits((data.size() + 31) / 32, 0);
      cudf::size_type input_nulls = 0;
      for (std::size_t idx = 0; idx < data.size(); ++idx) {
        if ((data[idx].sequence & 1) != 0)
          cents_bits[idx / 32] |= (cudf::bitmask_type{1} << (idx % 32));
        else
          ++input_nulls;
      }
      rmm::cuda_stream stream;
      auto& cents_col = input.table->get_column(4);
      REQUIRE(cudaMemcpyAsync(cents_col.mutable_view().null_mask(),
                              cents_bits.data(),
                              cents_bits.size() * sizeof(cudf::bitmask_type),
                              cudaMemcpyHostToDevice,
                              stream.value()) == cudaSuccess);
      stream.synchronize();
      cents_col.set_null_count(input_nulls);
      auto view = input.table->view();
      merge_stats stats{};
      auto const grant = deduplicate_workspace(plan, count);
      REQUIRE(grant > (8ULL << 20));
      auto result  = merge_owned(plan,
                                domain,
                                sirius::op::scan::owning_table_view{std::move(input), view},
                                count,
                                grant,
                                grant,
                                ::cuda::stream_ref{stream},
                                cudf::get_current_device_resource_ref(),
                                 {},
                                stats);
      auto const t = result.view();
      REQUIRE(stats.merge_inputs == static_cast<uint64_t>(count));
      REQUIRE(stats.packed_rows == static_cast<uint64_t>(data.size()));
      REQUIRE(stats.output_rows == static_cast<uint64_t>(per_file));
      REQUIRE(t.num_rows() == per_file);
      REQUIRE(t.num_columns() == 4);
      auto const keys                = copy_col(t.column(0), int64_t{}, stream);
      auto const values              = copy_col(t.column(1), int64_t{}, stream);
      auto const cents               = copy_col(t.column(2), int64_t{}, stream);
      auto const days                = copy_col(t.column(3), int32_t{}, stream);
      auto const mask                = copy_mask(t.column(2), stream);
      cudf::size_type expected_nulls = 0;
      int out_row                    = 0;
      for (int k = 0; k < 2 * per_file; ++k) {
        if (k % 4 < 2) continue;
        int const win         = (k * 7 + 3) % count;
        bool const want_valid = ((1000 + win) & 1) != 0;
        auto const bit        = static_cast<std::size_t>(t.column(2).offset() + out_row);
        bool const got_valid  = ((mask[bit / 32] >> (bit % 32)) & 1U) != 0U;
        REQUIRE(keys[out_row] == k);
        REQUIRE(values[out_row] == win * 100000LL + k);
        REQUIRE(days[out_row] == win * 10000 + k);
        REQUIRE(got_valid == want_valid);
        if (want_valid)
          REQUIRE(cents[out_row] == -(win * 100000LL + k * 10 + 5));
        else
          ++expected_nulls;
        ++out_row;
      }
      REQUIRE(out_row == per_file);
      REQUIRE(t.column(2).null_count() == expected_nulls);
    }
  }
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
  auto run = [&] {
    auto bytes = deduplicate_workspace(layout, 2);
    return merge_owned(layout,
                       domain,
                       leased_input(grant, data),
                       2,
                       bytes,
                       bytes,
                       cudf::get_default_stream(),
                       cudf::get_current_device_resource_ref(),
                       {},
                       stats);
  };
  SECTION("a deleted section contributes zero rows")
  {
    auto output = run();
    REQUIRE(download(output.view()) == rows{{1, 11}, {2, 20}});
    CHECK(stats.groups == 2);
    CHECK(stats.runs == 4);
    CHECK(stats.input_rows == 5);
    CHECK_FALSE(grant.expired());
  }
  SECTION("a tie in the last section cannot publish the first section")
  {
    data.back().sequence = 1;
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE ambiguous sequence");
    CHECK(stats.groups == 0);
  }
  SECTION("overlap between sections is an error even for a losing version")
  {
    data[3] = {2, 1, 0, 30};
    REQUIRE_THROWS_WITH(run(), "Paimon MERGE unordered run or section");
    CHECK(stats.groups == 0);
  }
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
  auto const reserved = deduplicate_workspace(layout, 2);

  auto run = [&](uint64_t budget) {
    auto input = leased_input(grant, {{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}});
    return merge_owned(
      layout, domain, std::move(input), 2, reserved, budget, stream, mr, {}, stats);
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
    REQUIRE_THROWS_MATCHES(
      merge_owned(layout,
                  domain,
                  leased_input(grant, {{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}}),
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
    // Both the endpoint scratch and the three kind scalars stay retained until retired.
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
      auto result = merge_owned(single_layout,
                                domain,
                                leased_input(grant, {{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}}),
                                2,
                                single,
                                single,
                                stream,
                                mr,
                                {},
                                local);
      REQUIRE_FALSE(skip.checkpoint_reached);
      REQUIRE(download(result.view()) == rows{{1, 10}});
    }
    REQUIRE(grant.expired());
    single_layout.groups = {{{{0, 1}}}};
    auto const one_run   = deduplicate_workspace(single_layout, 1);
    REQUIRE_THROWS_WITH(
      merge_owned(single_layout,
                  domain,
                  leased_input(grant, {{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}}),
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
  SECTION("standalone group reduction withholds stats on unconfirmed join or late stop")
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
    // Requesting stop during output-column allocation in apply_retention_mask is
    // caught by reduce_validated_groups's post-compaction check() before stats update.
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
    // Requesting stop when state.kinds.clear() frees the initial kind scalar after
    // reduce_validated_groups's final check() exercises deduplicate_groups's
    // post-retire_reads stop check before *stats publication.
    {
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
      REQUIRE_THROWS_AS(
        deduplicate_groups(single,
                           files,
                           1,
                           budget,
                           stream,
                           rmm::device_async_resource_ref{late_stop},
                           sirius::scan_manager::preparation_stop_token{stop.get_token()},
                           &stats),
        std::system_error);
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
    rows expected{{1, 10}};
    REQUIRE(download(result.view()) == expected);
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
    std::filesystem::canonical(std::filesystem::path(__FILE__).parent_path() / "data/paimon");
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
  // Two independent scans of the same bucket at different snapshots. The
  // second adds a newer run that retracts key 2. Both use split index zero.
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
    hooks.register_bounds                  = [&](uint64_t, uint64_t, uint64_t, uint64_t bytes) {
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
    // Block once inside the first grant, after its first real allocation.
    // Use a separate stop source for the rendezvous, never the query token.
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
  rows expected{{7, 17}};
  REQUIRE(download(result->view()) == expected);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

TEST_CASE("Paimon merges touching endpoints across interleaved multi-file runs",
          "[paimon_deduplicate]")
{
  // Physical order a,b,c,d. Only a+c and b+d are strictly ordered.
  // Both file boundaries and batch boundaries compete across runs.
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
  rows expected{{1, 10}, {2, 20}, {4, 41}, {5, 50}};
  REQUIRE(download(result->view()) == expected);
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
  auto empty = cudf::slice(table->view(), {0, 0}, stream);
  files[0].batches.push_back(empty.front());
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
  // Key storage alone cannot prove that payloads can be borrowed.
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
