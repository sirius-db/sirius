// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "catch.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/row_lineage.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <stop_token>
#include <utility>
#include <vector>

namespace sirius::op::scan::paimon_parquet::dedup_test {

using rows = std::vector<std::pair<int64_t, int64_t>>;

struct interrupt_state {
  rmm::device_async_resource_ref upstream;
  std::stop_source& source;
  size_t threshold;
};

inline auto interrupt_resource(interrupt_state& state)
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

inline std::unique_ptr<cudf::table> upload(
  std::vector<version> const& data,
  int null_column                   = -1,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool wide                         = false)
{
  auto stream = cudf::get_default_stream();
  std::vector<std::unique_ptr<cudf::column>> cols;
  auto add = [&]<typename T>(T version::* field, cudf::type_id id, int32_t scale = 0) {
    std::vector<T> host;
    host.reserve(data.size());
    for (auto const& row : data)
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

template <class T>
std::vector<T> copy_col(cudf::column_view col, ::cuda::stream_ref stream)
{
  std::vector<T> out(col.size());
  if (!out.empty()) {
    REQUIRE(cudaMemcpyAsync(out.data(),
                            col.head<T>() + col.offset(),
                            out.size() * sizeof(T),
                            cudaMemcpyDeviceToHost,
                            stream.get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  }
  return out;
}

inline std::vector<cudf::bitmask_type> copy_mask(cudf::column_view col, ::cuda::stream_ref stream)
{
  REQUIRE(col.null_mask() != nullptr);
  std::size_t const words = (static_cast<std::size_t>(col.offset() + col.size()) + 31) / 32;
  std::vector<cudf::bitmask_type> out(words);
  REQUIRE(cudaMemcpyAsync(out.data(),
                          col.null_mask(),
                          out.size() * sizeof(cudf::bitmask_type),
                          cudaMemcpyDeviceToHost,
                          stream.get()) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  return out;
}

inline rows download(cudf::table_view t)
{
  REQUIRE(t.num_columns() == 2);
  auto stream = cudf::get_default_stream();
  rows out(t.num_rows());
  for (int i = 0; i < 2; ++i) {
    auto c = t.column(i);
    REQUIRE(c.type().id() == cudf::type_id::INT64);
    REQUIRE_FALSE(c.has_nulls());
    auto data = copy_col<int64_t>(c, stream);
    for (size_t j = 0; j < out.size(); ++j)
      (i ? out[j].second : out[j].first) = data[j];
  }
  return out;
}

inline rows download(std::vector<std::unique_ptr<cudf::table>> const& groups)
{
  rows out;
  for (auto const& group : groups) {
    auto part = download(group->view());
    out.insert(out.end(), part.begin(), part.end());
  }
  return out;
}

struct leased_table_owner {
  std::shared_ptr<int> lease;
  std::unique_ptr<cudf::table> table;
};

inline sirius::op::scan::owning_table_view leased_input(std::weak_ptr<int>& grant,
                                                        std::vector<version> const& data,
                                                        int null_column = -1,
                                                        bool wide       = false)
{
  leased_table_owner input{
    std::make_shared<int>(0),
    upload(data, null_column, cudf::get_current_device_resource_ref(), wide)};
  grant     = input.lease;
  auto view = input.table->view();
  return sirius::op::scan::owning_table_view{std::move(input), view};
}

}  // namespace sirius::op::scan::paimon_parquet::dedup_test
