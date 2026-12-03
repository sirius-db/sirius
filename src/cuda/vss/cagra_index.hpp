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

#pragma once

#include "cuda/vss/brute_force_search.hpp"
#include "vss/cuvs_index_cache.hpp"

#include <cudf/column/column_view.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sirius::vss {

/// cuVS's default graph degrees.
inline constexpr std::size_t cagra_default_graph_degree              = 64;
inline constexpr std::size_t cagra_default_intermediate_graph_degree = 128;

/// GPU bytes to reserve for building a CAGRA index with NN-descent.
///
/// The padded copy of the vectors is held throughout. Beside it the build peaks either in
/// NN-descent (32 ids and 32 distances a row, plus norms and list sizes) or in the pruning that
/// follows, which holds the NN-descent graph, the pruned graph and its reverse on the device.
/// The finished graph is smaller than either.
[[nodiscard]] inline std::size_t cagra_reservation_bytes(std::int64_t n_rows,
                                                         std::int64_t dim,
                                                         std::size_t graph_degree,
                                                         std::size_t intermediate_graph_degree)
{
  auto const rows = static_cast<std::size_t>(n_rows);
  auto const stride =
    cuvs::neighbors::cagra_required_row_width<float>(static_cast<std::uint32_t>(dim));
  std::size_t const dataset_bytes = rows * stride * sizeof(float);
  std::size_t const nn_descent_bytes =
    rows * (32 * (sizeof(std::uint32_t) + sizeof(float)) + sizeof(float) + 16);
  std::size_t const prune_bytes =
    rows * (intermediate_graph_degree + 2 * graph_degree) * sizeof(std::uint32_t);
  return dataset_bytes + std::max(nn_descent_bytes, prune_bytes) + (std::size_t{64} << 20);
}

/// Build a CAGRA index over the dataset held as many separate FLOAT32 LIST @p batches (each
/// unsliced, gap-free, fixed width @p dim). The graph is built with NN-descent on one GPU.
///
/// CAGRA searches a dataset whose rows start on 16-byte boundaries, i.e. a row stride of @p dim
/// rounded up to a multiple of four floats. The batches have to be gathered into one matrix for
/// the index anyway, so they are copied once into a zero-padded `[n_rows, stride]` matrix that the
/// index owns; neighbour ids are rows of that matrix, i.e. dataset rows in @p batches order.
///
/// Same ownership contract as @ref build_ivf_flat_index_from_batches: everything allocates
/// through @p index_mr on @p stream, the build is synchronous, and @p batches are only read
/// during it.
///
/// \param batches                   Fixed-width FLOAT32 LIST columns holding the dataset vectors.
/// \param dim                       Vector dimensionality.
/// \param graph_degree              Degree of the search graph.
/// \param intermediate_graph_degree Degree of the NN-descent graph it is pruned from.
/// \param metric                    L2SqrtExpanded or CosineExpanded.
/// \param index_mr                  Reservation-backed device resource the index allocates through.
/// \param stream                    Stream the build runs on; the index's buffers are bound to it.
std::unique_ptr<any_cuvs_index> build_cagra_index_from_batches(
  std::vector<cudf::column_view> const& batches,
  std::int64_t dim,
  std::size_t graph_degree,
  std::size_t intermediate_graph_degree,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref index_mr,
  ::cuda::stream_ref stream);

/// Search a pinned CAGRA index (held type-erased in @p index) for the @p k nearest neighbours of
/// every row of @p queries, nearest first. Distances are in the metric the index was built for.
///
/// Throws if the search could not fill @p k neighbours for some query, which a graph search can
/// fail to do when @p k is close to the dataset size.
///
/// \param index      Type-erased CAGRA index (throws if it is not one).
/// \param queries    [n_queries, dim] FLOAT32 query matrix on the device.
/// \param k          Neighbours per query (1 <= k <= n_rows).
/// \param itopk_size Candidates CAGRA retains while searching (accuracy/speed knob); 0 takes
///                   cuVS's default, and anything below @p k is raised to it.
knn_result search_cagra_index(raft::device_resources const& res,
                              any_cuvs_index const& index,
                              dataset_matrix_view queries,
                              std::int64_t k,
                              std::size_t itopk_size,
                              rmm::device_async_resource_ref mr);

}  // namespace sirius::vss
