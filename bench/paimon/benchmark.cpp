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

#include "merge.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <iostream>
using namespace paimon_bench;
namespace {
void check(cudaError_t status)
{
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

cudf::table upload(fixture const& f, cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  auto add = [&]<typename T>(T row::* field, cudf::type_id type) {
    std::vector<T> host;
    host.reserve(f.data.size());
    for (auto const& r : f.data)
      host.push_back(r.*field);
    auto col = cudf::make_fixed_width_column(
      cudf::data_type{type}, host.size(), cudf::mask_state::UNALLOCATED, stream, mr);
    check(cudaMemcpyAsync(col->mutable_view().head(),
                          host.data(),
                          host.size() * sizeof(T),
                          cudaMemcpyHostToDevice,
                          stream.get()));
    check(cudaStreamSynchronize(stream.get()));
    columns.push_back(std::move(col));
  };
  add(&row::key, cudf::type_id::INT64);
  add(&row::sequence, cudf::type_id::INT64);
  add(&row::kind, cudf::type_id::INT8);
  add(&row::value, cudf::type_id::INT64);
  return cudf::table{std::move(columns)};
}
void verify(cudf::table_view out, result const& expected)
{
  require(out.num_columns() == 2 && static_cast<size_t>(out.num_rows()) == expected.size(),
          "output shape");
  std::vector<int64_t> values(expected.size());
  for (int i = 0; i < 2; ++i) {
    auto col = out.column(i);
    require(col.type().id() == cudf::type_id::INT64 && !col.has_nulls(), "output type");
    if (values.empty()) continue;
    check(cudaMemcpy(
      values.data(), col.data<int64_t>(), values.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < values.size(); ++j)
      require(values[j] == (i ? expected[j].second : expected[j].first), "incorrect winner");
  }
}

void check_failures()
{
  auto stream   = cudf::get_default_stream();
  auto upstream = cudf::get_current_device_resource_ref();
  rmm::mr::statistics_resource_adaptor stats{
    cuda::mr::any_resource<cuda::mr::device_accessible>{upstream}};
  auto mr = rmm::device_async_resource_ref{stats};
  check_invalid([&](fixture const& bad) {
    auto raw = upload(bad, stream, upstream);
    resolve(raw.view(), bad.plan, method::narrow, stream, mr);
  });
  auto f   = history();
  auto raw = upload(f, stream, upstream);
  std::stop_source stop;
  stop.request_stop();
  try {
    resolve(raw.view(), f.plan, method::narrow, stream, mr, stop.get_token());
    throw std::logic_error("cancel ignored");
  } catch (std::runtime_error const& e) {
    require(std::string_view(e.what()) == "merge stopped", "unexpected stop reason");
  }
  rmm::mr::limiting_resource_adaptor tiny{cuda::mr::any_resource<cuda::mr::device_accessible>{mr},
                                          1};
  try {
    resolve(raw.view(), f.plan, method::narrow, stream, rmm::device_async_resource_ref{tiny});
    throw std::logic_error("allocation limit ignored");
  } catch (rmm::out_of_memory const&) {
  }
  check(cudaStreamSynchronize(stream.get()));
  require(stats.get_bytes_counter().value == 0, "failed merge retained bytes");
  auto again = resolve(raw.view(), f.plan, method::narrow, stream, mr);
  check(cudaStreamSynchronize(stream.get()));
  verify(again->view(), {{1, 2}, {3, 42}, {5, 9}});
}

void compare(char const* name, fixture const& f, int repeats)
{
  auto expected = reference(f);
  auto stream   = cudf::get_default_stream();
  auto upstream = cudf::get_current_device_resource_ref();
  auto raw      = upload(f, stream, upstream);
  using clock   = std::chrono::steady_clock;
  for (int i = 0; i <= repeats; ++i) {
    for (int j = 0; j < 3; ++j) {
      auto algorithm = static_cast<method>((i + j) % 3);
      rmm::mr::statistics_resource_adaptor stats{
        cuda::mr::any_resource<cuda::mr::device_accessible>{upstream}};
      auto start = clock::now();
      auto out =
        resolve(raw.view(), f.plan, algorithm, stream, rmm::device_async_resource_ref{stats});
      check(cudaStreamSynchronize(stream.get()));
      auto us = std::chrono::duration<double, std::micro>(clock::now() - start).count();
      verify(out->view(), expected);
      out.reset();
      check(cudaStreamSynchronize(stream.get()));
      auto bytes = stats.get_bytes_counter();
      require(bytes.value == 0 && bytes.peak > 0, "resource accounting");
      if (i > 0) {
        char const* methods[] = {"narrow", "full", "sort"};
        std::cout << name << ',' << methods[static_cast<int>(algorithm)] << ',' << i << ','
                  << f.data.size() << ',' << expected.size() << ',' << us << ',' << bytes.peak
                  << '\n';
      }
    }
  }
}
}  // namespace

int main()
try {
  std::cout << "case,algorithm,iteration,physical,visible,wall_us,peak_resource_bytes\n";
  check_failures();
  compare("history", history(), 1);
  fixture deleted;
  deleted.add({{4, 3, 3, 77}}, 1);
  compare("deleted", deleted, 1);
  compare("two_sparse", workload(2, 100, 0, false), 5);
  compare("four_dense", workload(4, 1, 0, false), 5);
  compare("four_deletes", workload(4, 1, 4, false), 5);
  compare("sixteen_skew", workload(16, 1, 4, true), 5);
  return 0;
} catch (std::exception const& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
