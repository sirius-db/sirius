/*
 * Copyright 2025, Sirius Contributors.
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

// test
#include <catch.hpp>

// sirius
#include <../../../src/cuda/vss/cagra_index.hpp>

// cudf
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

// raft
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {

using sirius::vss::build_cagra_index_from_batches;
using sirius::vss::search_cagra_index;
using Metric = cuvs::distance::DistanceType;

// A Sirius-style ARRAY<FLOAT>[dim] column over rows [first, first + n_rows) of @p values.
std::unique_ptr<cudf::column> make_fixed_size_float_list(std::vector<float> const& values,
                                                         cudf::size_type first,
                                                         cudf::size_type n_rows,
                                                         cudf::size_type dim)
{
  auto child = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, n_rows * dim, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(child->mutable_view().data<float>(),
             values.data() + static_cast<std::size_t>(first) * dim,
             sizeof(float) * static_cast<std::size_t>(n_rows) * dim,
             cudaMemcpyHostToDevice);

  std::vector<int32_t> offsets(n_rows + 1);
  for (cudf::size_type i = 0; i <= n_rows; ++i) {
    offsets[i] = i * dim;
  }
  auto offsets_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows + 1, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(offsets_col->mutable_view().data<int32_t>(),
             offsets.data(),
             sizeof(int32_t) * offsets.size(),
             cudaMemcpyHostToDevice);

  return cudf::make_lists_column(n_rows,
                                 std::move(offsets_col),
                                 std::move(child),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

template <typename T>
std::vector<T> to_host(cudf::column_view const& col)
{
  std::vector<T> host(col.size());
  cudaMemcpy(host.data(), col.data<T>(), sizeof(T) * host.size(), cudaMemcpyDeviceToHost);
  return host;
}

float host_distance(float const* a, float const* b, cudf::size_type dim, Metric metric)
{
  float dot = 0, aa = 0, bb = 0, sq = 0;
  for (cudf::size_type d = 0; d < dim; ++d) {
    dot += a[d] * b[d];
    aa += a[d] * a[d];
    bb += b[d] * b[d];
    sq += (a[d] - b[d]) * (a[d] - b[d]);
  }
  return metric == Metric::CosineExpanded ? 1.0f - dot / std::sqrt(aa * bb) : std::sqrt(sq);
}

}  // namespace

TEST_CASE("build_cagra_index_from_batches + search over padded rows in several batches", "[vss]")
{
  // dim 10 is not a multiple of four floats, so the index stores each row at a stride of 12.
  constexpr cudf::size_type dim    = 10;
  constexpr cudf::size_type n_rows = 3000;
  constexpr std::int64_t k         = 5;
  auto const stream                = cudf::get_default_stream();
  auto const mr                    = cudf::get_current_device_resource_ref();

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> values(static_cast<std::size_t>(n_rows) * dim);
  std::generate(values.begin(), values.end(), [&] { return uniform(gen); });

  // Uneven batches, one of them empty: neighbour ids are rows of their concatenation.
  auto const batch0 = make_fixed_size_float_list(values, 0, 1000, dim);
  auto const batch1 = make_fixed_size_float_list(values, 1000, 0, dim);
  auto const batch2 = make_fixed_size_float_list(values, 1000, 2000, dim);

  // Queries are dataset rows on both sides of each batch boundary.
  std::vector<std::int64_t> const query_rows = {0, 999, 1000, 2999};
  auto const n_queries                       = static_cast<cudf::size_type>(query_rows.size());
  std::vector<float> query_values;
  for (auto row : query_rows) {
    query_values.insert(
      query_values.end(), values.begin() + row * dim, values.begin() + (row + 1) * dim);
  }
  auto const query_col = make_fixed_size_float_list(query_values, 0, n_queries, dim);
  auto const queries   = raft::make_device_matrix_view<const float, std::int64_t>(
    query_col->child(1).view().data<float>(), n_queries, dim);

  auto const metric = GENERATE(Metric::L2SqrtExpanded, Metric::CosineExpanded);
  auto const index =
    build_cagra_index_from_batches({batch0->view(), batch1->view(), batch2->view()},
                                   dim,
                                   /*graph_degree=*/32,
                                   /*intermediate_graph_degree=*/64,
                                   metric,
                                   mr,
                                   stream);

  raft::device_resources res{stream};
  auto const result    = search_cagra_index(res, *index, queries, k, /*itopk_size=*/0, mr);
  auto const neighbors = to_host<std::int64_t>(result.neighbors->view());
  auto const distances = to_host<float>(result.distances->view());
  REQUIRE(neighbors.size() == static_cast<std::size_t>(n_queries * k));

  std::size_t found = 0;
  for (cudf::size_type q = 0; q < n_queries; ++q) {
    auto const* query = values.data() + query_rows[q] * dim;

    // Exact top-k on the host.
    std::vector<float> exact(n_rows);
    for (cudf::size_type r = 0; r < n_rows; ++r) {
      exact[r] =
        host_distance(query, values.data() + static_cast<std::size_t>(r) * dim, dim, metric);
    }
    std::vector<std::int64_t> order(n_rows);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](auto a, auto b) {
      return exact[a] < exact[b];
    });

    // A dataset row's nearest neighbour is itself.
    REQUIRE(neighbors[q * k] == query_rows[q]);
    for (std::int64_t j = 0; j < k; ++j) {
      auto const id = neighbors[q * k + j];
      REQUIRE(id >= 0);
      REQUIRE(id < n_rows);
      // The reported distance is the metric's, for the row the id names.
      REQUIRE(distances[q * k + j] == Approx(exact[id]).margin(1e-3));
      if (j > 0) { REQUIRE(distances[q * k + j] >= distances[q * k + j - 1]); }
      found += std::find(order.begin(), order.begin() + k, id) != order.begin() + k;
    }
  }
  // A graph search is approximate, but on 3,000 rows it finds nearly all of the exact top-k.
  REQUIRE(found >= static_cast<std::size_t>(n_queries * k) - 2);
}
