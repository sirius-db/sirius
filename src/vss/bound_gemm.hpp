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

#include "vss/exact_rows.hpp"

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <vector>

// A GEMM whose epilogue keeps only the pairs under a per-row bound, run by cuVS's sparse epsilon
// neighborhood. A ranked search that writes every score and then selects from them moves
// m x n x 12 bytes for m x k answers; with a bound that already sits near each row's k-th
// distance, almost every score is rejected and one bit per pair is all the GEMM writes. cuVS
// appends the pairs that pass straight into the candidate buffer, and counts the ones past its end.
namespace sirius::vss {

/// (probe row, corpus id, squared distance) triples appended by the bound-filtered search.
struct bound_candidates {
  bound_candidates(int64_t capacity, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  rmm::device_uvector<int32_t> rows;
  rmm::device_uvector<int64_t> ids;
  rmm::device_uvector<float> distances;
  /// Pairs that passed, including any that did not fit: count > capacity() means the buffer
  /// overflowed and the triples past capacity() were dropped.
  rmm::device_uvector<unsigned long long> count;
  /// Scratch of the search: where cuVS writes each pair's probe-row position before the pair is
  /// finished into a triple, and the count as it stood when the slice being searched began.
  rmm::device_uvector<int64_t> pair_rows;
  rmm::device_uvector<unsigned long long> mark;

  int64_t capacity() const { return static_cast<int64_t>(rows.size()); }
};

/// True when bound_filter_int8 can search vectors of this width.
bool bound_filter_int8_supports(int64_t dim);

/**
 * @brief Append every pair (rows[i], j) whose squared L2 distance is <= bound[rows[i]].
 *
 * @p x is the slice, @p n rows of shifted int8 (value - 128) with int32 squared norms @p x_sq;
 * @p probe and @p probe_sq are the whole probe side in the same encoding, read through @p rows
 * (m probe rows). Dots are exact int32, so the distances are exact. A passing pair is appended
 * as (rows[i], id, distance) with id = id_map[j] when @p id_map is given, else id_base + j.
 * The search is cuVS's sparse epsilon neighborhood, whose scratch comes from the current device
 * resource. cuVS forms its own norms to decide what passes; @p x_sq and @p probe_sq give each kept
 * pair's distance.
 */
void bound_filter_int8(int8_t const* x,
                       int32_t const* x_sq,
                       int64_t n,
                       int64_t id_base,
                       int64_t const* id_map,
                       int8_t const* probe,
                       int32_t const* probe_sq,
                       int64_t const* rows,
                       int64_t m,
                       int64_t dim,
                       float const* bound,
                       bound_candidates& out,
                       ::cuda::stream_ref stream);

/// One slice of a grouped bounded search: probe rows @p rows (@p m of them) against @p n corpus
/// rows starting at @p x, with norms @p x_sq and ids id_base + j (or id_map[j]).
struct bound_slice {
  void const* x;
  void const* x_sq;
  int64_t n;
  int64_t id_base;
  int64_t const* id_map;
  int64_t const* rows;
  int64_t m;
};

/**
 * @brief bound_filter_int8 (or, with @p f16, bound_filter_f16 with no slack) over many slices,
 * one cuVS search per slice. Every slice's buffers must stay valid until the searches complete.
 */
void bound_filter_group(std::vector<bound_slice> const& slices,
                        bool f16,
                        void const* probe,
                        void const* probe_sq,
                        int64_t dim,
                        float const* bound,
                        bound_candidates& out,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr);

/// True when bound_filter_f16 can search vectors of this width.
bool bound_filter_f16_supports(int64_t dim);

/// The per-row slack a bounded FP16 search adds to its bound; see bound_filter_f16.
struct float16_slack {
  float a{0}, b{0}, c{0}, x_max{0};
};

/**
 * @brief bound_filter_int8 for IEEE half vectors, with FP32 norms @p x_sq / @p probe_sq of the
 * half-rounded rows.
 *
 * A pair passes when its distance, computed from the half rows, is <= bound[row] plus
 * slack.a |q| x_max + slack.b (|q| + x_max)^2 + slack.c (|q| + x_max). Callers pass a bound that
 * already covers the rounding (float16_bound_limit) and a zero slack; what passes are the
 * candidates exact_distances re-scores. Ids are id_base + j (layout rows). As in
 * bound_filter_int8, cuVS decides what passes from norms of its own.
 */
void bound_filter_f16(std::uint16_t const* x,
                      float const* x_sq,
                      int64_t n,
                      int64_t id_base,
                      std::uint16_t const* probe,
                      float const* probe_sq,
                      int64_t const* rows,
                      int64_t m,
                      int64_t dim,
                      float const* bound,
                      float16_slack const& slack,
                      bound_candidates& out,
                      ::cuda::stream_ref stream);

/**
 * @brief distances[i] = |probe[r] - x[ids[i]]|^2 in FP32, r = rows[i] (or i / k when @p rows is
 * null), with x read where @p source says. Pairs with ids[i] < 0 are left alone.
 * With @p certain_below, a pair whose current distance is <= certain_below[its row] -- a filter
 * distance already proven to be within the caller's limit -- is not re-scored but set to
 * @p certain_value.
 */
void exact_distances(float const* probe,
                     int32_t const* rows,
                     int64_t k,
                     int64_t const* ids,
                     float* distances,
                     int64_t n_pairs,
                     exact_rows const& source,
                     int64_t dim,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr,
                     float const* certain_below = nullptr,
                     float certain_value        = 0.f);

/// out = rows start, start + stride, ... (count of them) of the column @p source reads, FP32
/// [count x dim] on the device: a strided sample taken without moving the rest of the column.
void gather_exact_rows(exact_rows const& source,
                       int64_t start,
                       int64_t stride,
                       int64_t count,
                       int64_t dim,
                       float* out,
                       ::cuda::stream_ref stream);

/// bound[r] = the largest of row r's k distances (+inf when any is a miss).
void row_max_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream);

/// Every one of the n entries becomes a miss: id -1 at +inf.
void fill_misses(float* distances, int64_t* ids, int64_t n, ::cuda::stream_ref stream);

/// ids[i] = id_map[ids[i]] for every ids[i] >= 0.
void map_ids(int64_t* ids, int64_t n, int64_t const* id_map, ::cuda::stream_ref stream);

/**
 * @brief Merge the first @p n_candidates of @p candidates into a nearest-first [n_rows x k]
 * accumulator and lower bound[r] to row r's new k-th distance where that is smaller.
 *
 * On equal distances an accumulator entry ranks before a candidate, the order fold_topk_rows
 * gives. A candidate must not repeat a pair already in the accumulator.
 */
void merge_bound_candidates(float* acc_distances,
                            int64_t* acc_neighbors,
                            int64_t n_rows,
                            int64_t k,
                            bound_candidates const& candidates,
                            int64_t n_candidates,
                            float* bound,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr);

/// bound[r] = acc_distances[r * k + k - 1].
void kth_distance_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream);

/// d[i] = sqrt(d[i]) for i in [0, n).
void sqrt_in_place(float* d, int64_t n, ::cuda::stream_ref stream);

/// Most sample rows seed_bound_int8 reads per probe row.
constexpr int kSeedSample = 1024;

/**
 * @brief bound[r] = the k-th smallest code distance from probe row r to the count[r] int8 rows
 * (norms @p x_sq) starting at layout row first[r]. +inf when count[r] < k. count[r] <= kSeedSample.
 * Rows are visited in @p order (a permutation of [0, n), nullptr for 0..n-1): rows that share a
 * sample, run together, find it in cache.
 * For UINT8 rows (stored shifted) the code distance is the exact distance, so this is an upper
 * bound on row r's k-th nearest distance over any corpus holding those rows; for INT8 codes,
 * int8_seed_upper_bound turns it into one.
 */
void seed_bound_int8(int8_t const* x,
                     int32_t const* x_sq,
                     int8_t const* probe,
                     int32_t const* probe_sq,
                     int64_t const* first,
                     int32_t const* count,
                     int64_t const* order,
                     int64_t n,
                     int64_t dim,
                     int k,
                     float* bound,
                     ::cuda::stream_ref stream);

/**
 * @brief seed_bound_int8 over FLOAT16 rows (IEEE half bits, FP32 norms of the rounded rows in
 * @p x_sq): bound[r] = the k-th smallest FP16-computed distance |q̂|² + |x̂|² - 2 q̂·x̂, with the
 * dot accumulated in FP32. float16_seed_upper_bound turns it into an FP32 upper bound.
 */
void seed_bound_f16(uint16_t const* x,
                    float const* x_sq,
                    uint16_t const* probe,
                    float const* probe_sq,
                    int64_t const* first,
                    int32_t const* count,
                    int64_t const* order,
                    int64_t n,
                    int64_t dim,
                    int k,
                    float* bound,
                    ::cuda::stream_ref stream);

/// d[i] *= factor for i in [0, n).
void scale_in_place(float* d, int64_t n, float factor, ::cuda::stream_ref stream);

/// Each of the @p n rows of @p x (@p dim components) divided by its L2 norm, into @p out (which
/// may be @p x). A zero row stays zero.
void normalize_rows(float const* x, int64_t n, int64_t dim, float* out, ::cuda::stream_ref stream);

/// bound[i] = value for i in [0, n): the fixed radius a threshold join searches with.
void fill_bound(float* bound, int64_t n, float value, ::cuda::stream_ref stream);

/// The pairs a radius join keeps from a candidate buffer, in buffer order.
struct radius_pairs {
  rmm::device_uvector<int32_t> rows;
  rmm::device_uvector<int64_t> ids;
  rmm::device_uvector<float> distances;
};

/**
 * @brief The first @p n_candidates of @p candidates whose distance is <= @p max_distance, with
 * ids mapped through @p id_map when it is given and distances square-rooted when @p take_sqrt.
 * Blocks until the count is known, so the result is sized exactly.
 */
radius_pairs take_within(bound_candidates const& candidates,
                         int64_t n_candidates,
                         float max_distance,
                         int64_t const* id_map,
                         bool take_sqrt,
                         ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr);

}  // namespace sirius::vss
