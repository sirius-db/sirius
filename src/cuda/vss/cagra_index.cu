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

#include "cagra_index.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "vss/scoped_device_resource.hpp"
#include "vss/size_limits.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/count.h>

#include <cuvs/neighbors/cagra.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::vss {

namespace {

using padded_dataset_t = cuvs::device_padded_dataset<float, std::int64_t>;
// [n_rows, dim] with each row padded out to cuVS's 16-byte row alignment.
using padded_matrix_t = padded_dataset_t::data_type;

/// What the cache holds for a CAGRA index: the graph and the padded vectors it searches.
struct cagra_index {
  // cuVS's index keeps a non-owning view of the dataset, so the dataset is declared first and
  // destroyed last.
  std::unique_ptr<const padded_dataset_t> dataset;
  cuvs::neighbors::cagra::device_padded_index<float, std::uint32_t> index;
  // CAGRA has no Euclidean metric: an "l2" index is built on squared L2, which ranks neighbours
  // identically, and the root is taken of the distances it reports.
  bool sqrt_distances;
};

}  // namespace

std::unique_ptr<any_cuvs_index> build_cagra_index_from_batches(
  std::vector<cudf::column_view> const& batches,
  std::int64_t dim,
  std::size_t graph_degree,
  std::size_t intermediate_graph_degree,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref index_mr,
  ::cuda::stream_ref stream)
{
  std::int64_t n_rows = 0;
  for (auto const& batch : batches) {
    n_rows += static_cast<std::int64_t>(batch.size());
  }
  if (n_rows == 0) {
    throw std::invalid_argument("build_cagra_index_from_batches: no rows to index");
  }

  bool const sqrt_distances = metric == cuvs::distance::DistanceType::L2SqrtExpanded;
  cuvs::neighbors::cagra::index_params index_params;
  index_params.metric       = sqrt_distances ? cuvs::distance::DistanceType::L2Expanded : metric;
  index_params.graph_degree = graph_degree;
  index_params.intermediate_graph_degree = intermediate_graph_degree;
  index_params.graph_build_params = cuvs::neighbors::cagra::graph_build_params::nn_descent_params(
    intermediate_graph_degree, index_params.metric);

  // As for IVF-Flat: allocate the index and its build scratch through the reservation's resource,
  // on the caller's stream.
  auto index = [&] {
    scoped_current_device_resource route{index_mr};
    raft::device_resources res{stream};

    // One padded matrix, each batch's rows copied to the head of theirs. The tail is zeroed
    // rather than left alone: cuVS builds the graph over the whole padded row, so the padding
    // has to add nothing to a distance. With dim a multiple of four there is no tail.
    padded_matrix_t vectors{
      res,
      padded_matrix_t::mapping_type{raft::make_extents<std::int64_t>(n_rows, dim)},
      padded_matrix_t::container_policy_type{}};
    auto const stride = static_cast<std::size_t>(vectors.mapping().stride(0));
    if (stride != static_cast<std::size_t>(dim)) {
      RAFT_CUDA_TRY(cudaMemsetAsync(vectors.data_handle(),
                                    0,
                                    vectors.mapping().required_span_size() * sizeof(float),
                                    stream.get()));
    }
    std::int64_t base = 0;
    for (auto const& batch : batches) {
      auto const rows = list_column_as_dataset_view(batch, dim);
      if (rows.extent(0) == 0) { continue; }
      raft::copy_matrix(vectors.data_handle() + base * stride,
                        stride,
                        rows.data_handle(),
                        static_cast<std::size_t>(dim),
                        static_cast<std::size_t>(dim),
                        static_cast<std::size_t>(rows.extent(0)),
                        raft::resource::get_cuda_stream(res));
      base += rows.extent(0);
    }
    auto dataset = std::make_unique<const padded_dataset_t>(std::move(vectors));

    auto graph = cuvs::neighbors::cagra::build(res, index_params, dataset->view());
    raft::resource::sync_stream(res);
    return cagra_index{std::move(dataset), std::move(graph), sqrt_distances};
  }();

  return make_cuvs_index(std::move(index));
}

knn_result search_cagra_index(raft::device_resources const& res,
                              any_cuvs_index const& index,
                              dataset_matrix_view queries,
                              std::int64_t k,
                              std::size_t itopk_size,
                              rmm::device_async_resource_ref mr)
{
  auto const* holder = dynamic_cast<cuvs_index_holder<cagra_index> const*>(&index);
  if (holder == nullptr) {
    throw std::invalid_argument("search_cagra_index: pinned index is not a CAGRA index");
  }
  auto const& cagra    = holder->index;
  auto const stream    = raft::resource::get_cuda_stream(res);
  auto const n_queries = queries.extent(0);
  auto const out_size  = column_size(n_queries * k, "vector search top-k");

  auto neighbors_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);
  auto distances_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);
  auto neighbors = raft::make_device_matrix_view<std::int64_t, std::int64_t, raft::row_major>(
    neighbors_col->mutable_view().data<std::int64_t>(), n_queries, k);
  auto distances = raft::make_device_matrix_view<float, std::int64_t, raft::row_major>(
    distances_col->mutable_view().data<float>(), n_queries, k);

  cuvs::neighbors::cagra::search_params search_params;
  if (itopk_size > 0) { search_params.itopk_size = itopk_size; }
  search_params.itopk_size = std::max(search_params.itopk_size, static_cast<std::size_t>(k));
  cuvs::neighbors::cagra::search(res, search_params, cagra.index, queries, neighbors, distances);

  // A slot the search could not fill carries an id past the dataset. Nothing downstream expects
  // one, so it is an error here rather than an out-of-range row there.
  auto const n_rows = static_cast<std::int64_t>(cagra.index.size());
  auto const unfilled =
    thrust::count_if(rmm::exec_policy(stream),
                     neighbors.data_handle(),
                     neighbors.data_handle() + out_size,
                     [n_rows] __device__(std::int64_t id) { return id < 0 || id >= n_rows; });
  if (unfilled > 0) {
    throw std::runtime_error(
      "search_cagra_index: the index returned fewer than k=" + std::to_string(k) +
      " neighbours for some rows; lower k or raise itopk_size");
  }

  if (cagra.sqrt_distances) {
    raft::linalg::map(res, distances, raft::sqrt_op{}, raft::make_const_mdspan(distances));
  }

  return knn_result{std::move(neighbors_col), std::move(distances_col), n_queries, k};
}

}  // namespace sirius::vss
