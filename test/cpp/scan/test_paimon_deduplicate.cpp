// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/row_lineage.hpp"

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
#include <map>
#include <random>
#include <system_error>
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
  // The decoder retains both fragmented runs throughout failure and retry.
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
  // Wait for an allocation as large as a full merged BIGINT column. The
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
  REQUIRE(retry.get_allocated_bytes() >= expected.size() * 2 * sizeof(int64_t));
  result.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(retry.get_allocated_bytes() == 0);
  REQUIRE(tracker.get_bytes_counter().value == retained);
  input.reset();
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  REQUIRE(tracker.get_bytes_counter().value == 0);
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
  auto resolve = [&] {
    return deduplicate(plan, files, 4, deduplicate_workspace(plan, 4), stream, mr, {});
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
    auto t = result->view();
    REQUIRE(t.num_columns() == 4);
    REQUIRE(t.column(0).type().id() == cudf::type_id::INT64);
    REQUIRE(t.column(1).type().id() == cudf::type_id::INT64);
    REQUIRE(t.column(2).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    REQUIRE(t.column(3).type().id() == cudf::type_id::TIMESTAMP_DAYS);
    auto host = [&]<class T>(int column, T) {
      std::vector<T> values(t.num_rows());
      REQUIRE(cudaMemcpy(values.data(),
                         t.column(column).head(),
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
                              deduplicate_workspace(layout, 2),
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

TEST_CASE("Paimon retires a complete merge before publishing stats and releasing its grant",
          "[paimon_deduplicate]")
{
  namespace scan = sirius::op::scan;
  using scan::detail::read_checkpoint;
  using scan::detail::read_retirement_test_hooks;
  auto stream = cudf::get_default_stream();
  merge_layout layout{{{"a", 2, 1, 2}, {"b", 1, 2, 2}}, {{{{0}, {1}}}}};
  scan::lineage_domain domain{{{"a", 2}, {"b", 1}}, {{0, 0, 2}, {1, 0, 1}}};
  merge_stats stats{99};
  std::weak_ptr<int> grant;
  struct owner {
    std::shared_ptr<int> lease;
    std::unique_ptr<cudf::table> table;
  };
  auto run = [&](uint64_t budget) {
    owner input{std::make_shared<int>(0), upload({{1, 1, 0, 10}, {2, 1, 0, 20}, {2, 2, 3, 0}})};
    grant     = input.lease;
    auto view = input.table->view();
    return merge_owned(layout,
                       domain,
                       scan::owning_table_view{std::move(input), view},
                       2,
                       budget,
                       stream,
                       cudf::get_current_device_resource_ref(),
                       {},
                       stats);
  };
  constexpr uint64_t available = 1ULL << 20;
  SECTION("workspace refusal returns the grant")
  {
    REQUIRE_THROWS_AS(run(deduplicate_workspace(layout, 2) - 1), std::length_error);
    REQUIRE(grant.expired());
  }
  SECTION("late failure drains and returns the grant")
  {
    read_retirement_test_hooks fault{read_checkpoint::PAYLOAD};
    REQUIRE_THROWS_AS(run(available), rmm::out_of_memory);
    REQUIRE(fault.checkpoint_reached);
    REQUIRE(grant.expired());
  }
  SECTION("unconfirmed completion retains the grant")
  {
    read_retirement_test_hooks fault{read_checkpoint::PAYLOAD, true};
    REQUIRE_THROWS_AS(run(available), sirius::unjoined_gpu_work);
    REQUIRE(fault.checkpoint_reached);
    REQUIRE(fault.retained.has_value());
    REQUIRE_FALSE(grant.expired());
  }
  REQUIRE(grant.expired());
  REQUIRE(stats.runs == 99);
  REQUIRE(stats.output_rows == 0);
  {
    auto result = run(available);
    REQUIRE_FALSE(grant.expired());
    REQUIRE(stats.runs == 2);
    REQUIRE(stats.groups == 1);
    REQUIRE(stats.input_rows == 3);
    REQUIRE(stats.output_rows == 1);
    rows expected{{1, 10}};
    REQUIRE(download(result.view()) == expected);
  }
  REQUIRE(grant.expired());
}

TEST_CASE("Paimon single-row merge keeps an insert in its own group", "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  merge_layout layout{{{"only", 1, 7, 7}}, {{{{0}}}}};
  auto table  = upload({{7, 0, 0, 17}});
  auto result = deduplicate(layout,
                            {{"only", {table->view()}}},
                            1,
                            deduplicate_workspace(layout, 1),
                            stream,
                            cudf::get_current_device_resource_ref(),
                            {});
  rows expected{{7, 17}};
  REQUIRE(download(result->view()) == expected);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

TEST_CASE("Paimon one run preserves file and batch boundaries", "[paimon_deduplicate]")
{
  auto stream = cudf::get_default_stream();
  merge_layout plan{{{"a", 2, 1, 2}, {"b", 2, 3, 4}}, {{{{0, 1}}}}};
  auto table = upload({{1, 0, 0, 11}, {2, 0, 0, 22}, {3, 0, 2, 33}, {4, 0, 3, 44}});
  auto v     = cudf::slice(table->view(), {0, 2, 2, 3, 3, 4}, stream);
  std::vector<decoded_merge_file> files{{"a", {v[0]}}, {"b", {v[1], v[2]}}};
  auto run = [&] {
    return deduplicate(plan,
                       files,
                       1,
                       deduplicate_workspace(plan, 1),
                       stream,
                       cudf::get_current_device_resource_ref(),
                       {});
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
  std::swap(files[1].batches[0], files[1].batches[1]);
  REQUIRE_THROWS_WITH(run(), "Paimon MERGE key bounds");
  std::swap(files[1].batches[0], files[1].batches[1]);
  std::swap(plan.groups.front().runs.front()[0], plan.groups.front().runs.front()[1]);
  REQUIRE_THROWS_AS(run(), std::invalid_argument);
  plan.groups = {{{{0}}}, {{{1}}}};
  REQUIRE_THROWS_WITH(run(), "Expected one Paimon merge group");
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}
}  // namespace
