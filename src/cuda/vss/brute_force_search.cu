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

#include "cuda/vss/brute_force_search.hpp"
#include "vss/size_limits.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cuvs/neighbors/brute_force.hpp>

#include <cstdlib>
#include <string_view>

namespace sirius::vss {

namespace bf = cuvs::neighbors::brute_force;

struct brute_force_index::impl {
  bf::index<float, float> index;
  dataset_matrix_view dataset;
  cuvs::distance::DistanceType metric;
};

brute_force_index::brute_force_index(std::unique_ptr<impl> pimpl) : _pimpl(std::move(pimpl)) {}
brute_force_index::brute_force_index(brute_force_index&&) noexcept            = default;
brute_force_index& brute_force_index::operator=(brute_force_index&&) noexcept = default;
brute_force_index::~brute_force_index()                                       = default;

brute_force_index brute_force_build(raft::device_resources const& res,
                                    dataset_matrix_view dataset,
                                    cuvs::distance::DistanceType metric)
{
  bf::index_params index_params;
  index_params.metric = metric;
  // With the non-owning dataset view this stores a reference to Sirius-owned memory and
  // precomputes norms. Enqueued on res's stream.
  return brute_force_index{std::make_unique<brute_force_index::impl>(
    brute_force_index::impl{bf::build(res, index_params, dataset), dataset, metric})};
}

knn_result brute_force_knn(raft::device_resources const& res,
                           brute_force_index const& index,
                           dataset_matrix_view queries,
                           int64_t k,
                           rmm::device_async_resource_ref mr)
{
  auto const& idx      = *index._pimpl;
  auto const n_rows    = idx.dataset.extent(0);
  auto const n_queries = queries.extent(0);

  CUDF_EXPECTS(idx.dataset.extent(1) == queries.extent(1),
               "VSS dataset and query dimensionality must match");
  CUDF_EXPECTS(k >= 1 && k <= n_rows, "VSS k must satisfy 1 <= k <= n_rows");

#ifdef SIRIUS_ENABLE_FAISS_KERNEL
  // Read once: this is on the per-corpus-chunk path, so a getenv per call would show up.
  static bool const use_faiss = [] {
    const char* v = std::getenv("SIRIUS_VSS_KERNEL");
    return v != nullptr && std::string_view{v} == "faiss";
  }();
  // FAISS has no separable build step, so a prebuilt index buys it nothing; it re-reads the
  // dataset view the index borrowed.
  if (use_faiss) { return brute_force_knn_faiss(res, idx.dataset, queries, k, idx.metric, mr); }
#endif

  // Everything runs on res's stream so the search, the output allocations, and
  // the caller's downstream work all order on that single stream. res is
  // caller-owned and reused across chunks, so its handle setup is paid once.
  auto const stream = raft::resource::get_cuda_stream(res);

  // Allocate flattened [n_queries * k] outputs through the caller's resource
  // (mr) so they are reserved against the owning memory space.
  auto const out_size = column_size(n_queries * k, "vector search top-k");
  auto neighbors_col  = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);
  auto distances_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);

  auto neighbors_view = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
    neighbors_col->mutable_view().data<int64_t>(), n_queries, k);
  auto distances_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
    distances_col->mutable_view().data<float>(), n_queries, k);

  bf::search_params search_params;
  bf::search(res, search_params, idx.index, queries, neighbors_view, distances_view);

  // The search runs async on res's stream.
  return knn_result{std::move(neighbors_col), std::move(distances_col), n_queries, k};
}

knn_result brute_force_knn(raft::device_resources const& res,
                           dataset_matrix_view dataset,
                           dataset_matrix_view queries,
                           int64_t k,
                           cuvs::distance::DistanceType metric,
                           rmm::device_async_resource_ref mr)
{
#ifdef SIRIUS_ENABLE_FAISS_KERNEL
  static bool const use_faiss = [] {
    const char* v = std::getenv("SIRIUS_VSS_KERNEL");
    return v != nullptr && std::string_view{v} == "faiss";
  }();
  // Build the index only to hand it a dataset view FAISS would ignore; skip it.
  if (use_faiss) {
    CUDF_EXPECTS(dataset.extent(1) == queries.extent(1),
                 "VSS dataset and query dimensionality must match");
    CUDF_EXPECTS(k >= 1 && k <= dataset.extent(0), "VSS k must satisfy 1 <= k <= n_rows");
    return brute_force_knn_faiss(res, dataset, queries, k, metric, mr);
  }
#endif
  auto const index = brute_force_build(res, dataset, metric);
  return brute_force_knn(res, index, queries, k, mr);
}

knn_result brute_force_f16_topk(raft::device_resources const& res,
                                std::uint16_t const* x,
                                float const* x_sq,
                                int64_t n,
                                std::uint16_t const* q,
                                int64_t m,
                                int64_t d,
                                int64_t k,
                                bool take_sqrt,
                                rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(k >= 1 && k <= n, "VSS k must satisfy 1 <= k <= n_rows");
  auto const metric   = take_sqrt ? cuvs::distance::DistanceType::L2SqrtExpanded
                                  : cuvs::distance::DistanceType::L2Expanded;
  auto const stream   = raft::resource::get_cuda_stream(res);
  auto const out_size = column_size(m * k, "vector join top-k");
  auto neighbors      = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);
  auto distances = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, out_size, cudf::mask_state::UNALLOCATED, stream, mr);
  if (m == 0) { return knn_result{std::move(neighbors), std::move(distances), m, k}; }

  // Borrow the rows and their norms for this call. Unlike the FP32 search, no over-search to
  // k = 65: since NVIDIA/cuvs#3041 cuVS sends half with k <= 64 to its tiled GEMM path rather
  // than fusedL2Knn.
  bf::index<half, float> const index{
    res,
    raft::make_device_matrix_view<const half, int64_t>(reinterpret_cast<half const*>(x), n, d),
    raft::make_device_vector_view<const float, int64_t>(x_sq, n),
    metric};
  bf::search(
    res,
    bf::search_params{},
    index,
    raft::make_device_matrix_view<const half, int64_t>(reinterpret_cast<half const*>(q), m, d),
    raft::make_device_matrix_view<int64_t, int64_t>(
      neighbors->mutable_view().data<int64_t>(), m, k),
    raft::make_device_matrix_view<float, int64_t>(distances->mutable_view().data<float>(), m, k));
  return knn_result{std::move(neighbors), std::move(distances), m, k};
}

}  // namespace sirius::vss
