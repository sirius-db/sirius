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

#include "vss/bound_gemm.hpp"

#include <cudf/utilities/error.hpp>

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_fp16.h>
#include <cuvs/neighbors/epsilon_neighborhood.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace sirius::vss {

namespace {

constexpr int kFilterThreads = 256;

unsigned filter_grid(int64_t n)
{
  return static_cast<unsigned>(
    std::clamp<int64_t>((n + kFilterThreads - 1) / kFilterThreads, 1, 65535));
}

/// The probe rows a slice searches, gathered into q [m x dim], and each one's radius: its bound
/// plus the slack. A negative row is searched with no radius, so nothing passes for it.
template <class T, class N>
__global__ void gather_probe_kernel(T const* __restrict__ probe,
                                    N const* __restrict__ probe_sq,
                                    int64_t const* __restrict__ rows,
                                    int64_t m,
                                    int dim,
                                    float const* __restrict__ bound,
                                    float16_slack slack,
                                    T* __restrict__ q,
                                    float* __restrict__ radius)
{
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < m * dim;
       e += stride) {
    int64_t const i = e / dim, row = rows[i];
    int const c = static_cast<int>(e % dim);
    q[e]        = row >= 0 ? probe[row * dim + c] : T{};
    if (c == 0) {
      float limit = -INFINITY;
      if (row >= 0) {
        auto const qn = sqrtf(static_cast<float>(probe_sq[row]));
        limit         = bound[row] + slack.a * qn * slack.x_max +
                slack.b * (qn + slack.x_max) * (qn + slack.x_max) + slack.c * (qn + slack.x_max);
      }
      radius[i] = limit;
    }
  }
}

/// Append the pairs cuVS kept as (probe row, corpus id, distance), the distance formed again from
/// the rows and their norms: exact for int8, the FP32 sum of the half products for FP16. Pair e
/// goes to slot *count + e, in cuVS's order (by probe row, then corpus row), so a search appends
/// the same triples in the same order every time; add_count_kernel then moves the count on.
template <class T, class N>
__global__ void append_pairs_kernel(int64_t const* __restrict__ pair_rows,
                                    int64_t const* __restrict__ pair_cols,
                                    int64_t n_pairs,
                                    T const* __restrict__ q,
                                    T const* __restrict__ x,
                                    N const* __restrict__ probe_sq,
                                    N const* __restrict__ x_sq,
                                    int64_t const* __restrict__ rows,
                                    int64_t id_base,
                                    int64_t const* __restrict__ id_map,
                                    int dim,
                                    int32_t* __restrict__ out_rows,
                                    int64_t* __restrict__ out_ids,
                                    float* __restrict__ out_d,
                                    unsigned long long const* count,
                                    unsigned long long capacity)
{
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < n_pairs;
       e += stride) {
    auto const p = *count + static_cast<unsigned long long>(e);
    if (p >= capacity) { continue; }
    int64_t const i = pair_rows[e], xj = pair_cols[e], row = rows[i];
    float dist = 0.f;
    if constexpr (sizeof(T) == 1) {
      int32_t dot = 0;
      for (int c = 0; c < dim; ++c) {
        dot += static_cast<int32_t>(q[i * dim + c]) * static_cast<int32_t>(x[xj * dim + c]);
      }
      dist = static_cast<float>(probe_sq[row] + x_sq[xj] - 2 * dot);
    } else {
      float dot = 0.f;
      for (int c = 0; c < dim; ++c) {
        dot += __half2float(q[i * dim + c]) * __half2float(x[xj * dim + c]);
      }
      dist = probe_sq[row] + x_sq[xj] - 2.f * dot;
    }
    out_rows[p] = static_cast<int32_t>(row);
    out_ids[p]  = id_map != nullptr ? id_map[xj] : id_base + xj;
    out_d[p]    = dist;
  }
}

__global__ void add_count_kernel(unsigned long long* count, unsigned long long n) { *count += n; }

/// Every free slot becomes (a probe row of the slice, a corpus id of the slice, +inf): what a
/// slice too large to be held leaves, for the readers that walk the buffer before they check
/// its count.
__global__ void fill_free_slots_kernel(int64_t const* __restrict__ rows,
                                       int64_t id_base,
                                       int64_t const* __restrict__ id_map,
                                       int32_t* __restrict__ out_rows,
                                       int64_t* __restrict__ out_ids,
                                       float* __restrict__ out_d,
                                       unsigned long long const* count,
                                       unsigned long long capacity)
{
  auto const row    = static_cast<int32_t>(max(rows[0], int64_t{0}));
  auto const id     = id_map != nullptr ? id_map[0] : id_base;
  auto const stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (auto p = *count + static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       p < capacity;
       p += stride) {
    out_rows[p] = row;
    out_ids[p]  = id;
    out_d[p]    = INFINITY;
  }
}

/// The bounded search of one slice, as cuVS's sparse epsilon neighborhood with one radius per
/// probe row: gather the slice's probe rows, let cuVS find the pairs within each row's radius,
/// and append them with their distances. cuVS takes no allocator: its scratch, and the gathered
/// rows, come from the ambient resource. @p res is on @p stream.
template <class T, class N>
void bound_filter_slice(raft::device_resources const& res,
                        T const* x,
                        N const* x_sq,
                        int64_t n,
                        int64_t id_base,
                        int64_t const* id_map,
                        T const* probe,
                        N const* probe_sq,
                        int64_t const* rows,
                        int64_t m,
                        int64_t dim,
                        float const* bound,
                        float16_slack slack,
                        bound_candidates& out,
                        ::cuda::stream_ref stream)
{
  auto q      = raft::make_device_matrix<T, int64_t>(res, m, dim);
  auto radius = raft::make_device_vector<float, int64_t>(res, m);
  gather_probe_kernel<<<filter_grid(m * dim), kFilterThreads, 0, stream.get()>>>(
    probe,
    probe_sq,
    rows,
    m,
    static_cast<int>(dim),
    bound,
    slack,
    q.data_handle(),
    radius.data_handle());
  CUDF_CUDA_TRY(cudaGetLastError());

  // A slice with more pairs than the whole buffer holds overflows it whatever is appended, so cuVS
  // only counts them, and the buffer's free slots are filled with pairs at +inf.
  auto adj           = raft::make_device_coo_matrix<bool, int64_t, int64_t, int64_t>(res, m, n);
  auto const n_pairs = cuvs::neighbors::epsilon_neighborhood::compute(
    res,
    raft::make_const_mdspan(q.view()),
    raft::make_device_matrix_view<const T, int64_t>(x, n, dim),
    adj,
    raft::make_const_mdspan(radius.view()),
    cuvs::distance::DistanceType::L2Expanded,
    out.capacity());
  if (n_pairs == 0) { return; }
  if (n_pairs > out.capacity()) {
    fill_free_slots_kernel<<<filter_grid(out.capacity()), kFilterThreads, 0, stream.get()>>>(
      rows,
      id_base,
      id_map,
      out.rows.data(),
      out.ids.data(),
      out.distances.data(),
      out.count.data(),
      static_cast<unsigned long long>(out.capacity()));
    add_count_kernel<<<1, 1, 0, stream.get()>>>(out.count.data(),
                                                static_cast<unsigned long long>(n_pairs));
    CUDF_CUDA_TRY(cudaGetLastError());
    return;
  }
  auto structure = adj.structure_view();
  append_pairs_kernel<<<filter_grid(n_pairs), kFilterThreads, 0, stream.get()>>>(
    structure.get_rows().data(),
    structure.get_cols().data(),
    n_pairs,
    static_cast<T const*>(q.data_handle()),
    x,
    probe_sq,
    x_sq,
    rows,
    id_base,
    id_map,
    static_cast<int>(dim),
    out.rows.data(),
    out.ids.data(),
    out.distances.data(),
    out.count.data(),
    static_cast<unsigned long long>(out.capacity()));
  add_count_kernel<<<1, 1, 0, stream.get()>>>(out.count.data(),
                                              static_cast<unsigned long long>(n_pairs));
  CUDF_CUDA_TRY(cudaGetLastError());
}

// A row of the pinned column as exact_rows describes it: the blocks of its chunk and the byte
// offset of its first float in them.
struct pinned_row {
  std::byte const* const* blocks;
  int64_t offset;
};

__device__ inline pinned_row locate_pinned_row(exact_rows const& src, int64_t row, int d)
{
  auto const p = src.row_map != nullptr ? src.row_map[row] : row;
  // The last chunk starting at or before p: chunk_rows[lo] <= p < chunk_rows[hi].
  int64_t lo = 0, hi = src.n_chunks;
  while (hi - lo > 1) {
    auto const mid = (lo + hi) / 2;
    if (src.chunk_rows[mid] <= p) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return {
    src.pin_blocks + src.chunk_block[lo],
    src.chunk_offset[lo] + (p - src.chunk_rows[lo]) * d * static_cast<int64_t>(sizeof(float))};
}

__device__ inline float pinned_value(pinned_row const& r, int c, int block_shift)
{
  auto const off  = r.offset + static_cast<int64_t>(c) * static_cast<int64_t>(sizeof(float));
  auto const mask = (int64_t{1} << block_shift) - 1;
  return *reinterpret_cast<float const*>(r.blocks[off >> block_shift] + (off & mask));
}

// One warp per pair: the exact FP32 squared distance between probe row rows[i] (or i / k when
// rows is null) and layout row ids[i], read where src says.
__global__ void exact_distances_kernel(float const* __restrict__ probe,
                                       int32_t const* __restrict__ rows,
                                       int64_t k,
                                       int64_t const* __restrict__ ids,
                                       float* __restrict__ distances,
                                       int64_t n_pairs,
                                       exact_rows const src,
                                       int d,
                                       float const* __restrict__ certain_below,
                                       float certain_value,
                                       int64_t const* __restrict__ order)
{
  int const lane = threadIdx.x % 32;
  for (int64_t j = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; j < n_pairs;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x / 32) {
    auto const i  = order != nullptr ? order[j] : j;
    auto const id = ids[i];
    if (id < 0) { continue; }
    auto const row = rows != nullptr ? static_cast<int64_t>(rows[i]) : i / k;
    if (certain_below != nullptr) {
      // Lane 0 decides for the warp, so no lane can read the value it overwrites.
      int certain = lane == 0 && distances[i] <= certain_below[row];
      certain     = __shfl_sync(0xffffffffu, certain, 0);
      if (certain) {
        if (lane == 0) { distances[i] = certain_value; }
        continue;
      }
    }
    float const* q = probe + row * d;
    float s        = 0.f;
    if (src.copy_blocks != nullptr) {
      float const* x = src.copy_blocks[id / src.rows_per_block] + (id % src.rows_per_block) * d;
      for (int c = lane; c < d; c += 32) {
        float const t = q[c] - x[c];
        s             = fmaf(t, t, s);
      }
    } else {
      // A pinned row need not start on a 128-byte line (a host chunk's floats follow its other
      // columns), and a warp reading 32 floats from an unaligned start makes two read requests
      // where one would do. So the warp reads the aligned lines covering the row and each lane
      // pairs the float it got with the probe's: 10-15 % of the re-score from host memory.
      auto const x     = locate_pinned_row(src, id, d);
      auto const end   = x.offset + static_cast<int64_t>(d) * static_cast<int64_t>(sizeof(float));
      auto const first = x.offset & ~int64_t{127};
      for (auto line = first; line < end; line += 128) {
        auto const at = line + lane * static_cast<int64_t>(sizeof(float));
        auto const c  = (at - x.offset) / static_cast<int64_t>(sizeof(float));
        if (at >= x.offset && c < d) {
          float const t = q[c] - pinned_value(pinned_row{x.blocks, at}, 0, src.block_shift);
          s             = fmaf(t, t, s);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (lane == 0) { distances[i] = s; }
  }
}

// The pin row of pair i's layout row, the key the pairs are walked in; past every row for a miss.
__global__ void pin_row_keys_kernel(int64_t const* __restrict__ ids,
                                    int64_t const* __restrict__ row_map,
                                    int64_t n_pairs,
                                    int64_t n_rows,
                                    int64_t* __restrict__ keys,
                                    int64_t* __restrict__ order)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n_pairs;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const id = ids[i];
    keys[i]       = id < 0 ? n_rows : (row_map != nullptr ? row_map[id] : id);
    order[i]      = i;
  }
}

// One warp per sampled row.
__global__ void gather_exact_rows_kernel(exact_rows const src,
                                         int64_t start,
                                         int64_t stride,
                                         int64_t count,
                                         int d,
                                         float* __restrict__ out)
{
  int const lane = threadIdx.x % 32;
  for (int64_t j = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; j < count;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x / 32) {
    auto const row = start + j * stride;
    auto* o        = out + j * d;
    if (src.copy_blocks != nullptr) {
      float const* x = src.copy_blocks[row / src.rows_per_block] + (row % src.rows_per_block) * d;
      for (int c = lane; c < d; c += 32) {
        o[c] = x[c];
      }
    } else {
      auto const x = locate_pinned_row(src, row, d);
      for (int c = lane; c < d; c += 32) {
        o[c] = pinned_value(x, c, src.block_shift);
      }
    }
  }
}

__global__ void row_max_kernel(float const* acc_d, int64_t n_rows, int64_t k, float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float b = 0.f;
    for (int64_t j = 0; j < k; ++j) {
      b = fmaxf(b, acc_d[r * k + j]);
    }
    bound[r] = b;
  }
}

__global__ void fill_misses_kernel(float* d, int64_t* ids, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i]   = __int_as_float(0x7f800000);
    ids[i] = -1;
  }
}

__global__ void map_ids_kernel(int64_t* ids, int64_t n, int64_t const* __restrict__ id_map)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (ids[i] >= 0) { ids[i] = id_map[ids[i]]; }
  }
}

__global__ void merge_keys_kernel(float const* acc_d,
                                  int64_t acc_n,
                                  int64_t k,
                                  int32_t const* cand_rows,
                                  float const* cand_d,
                                  int64_t n_cand,
                                  uint64_t* keys,
                                  int64_t* order,
                                  int32_t* per_row)
{
  auto const total = acc_n + n_cand;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    uint64_t row;
    float d;
    if (i < acc_n) {
      row = static_cast<uint64_t>(i / k);
      d   = acc_d[i];
    } else {
      row = static_cast<uint64_t>(cand_rows[i - acc_n]);
      d   = cand_d[i - acc_n];
      atomicAdd(per_row + row, 1);
    }
    // Distances are >= 0, so their bit patterns order as unsigned integers (+inf included).
    keys[i]  = (row << 32) | __float_as_uint(fmaxf(d, 0.f));
    order[i] = i;
  }
}

__global__ void merge_take_kernel(int64_t const* sorted_order,
                                  int32_t const* cand_before,
                                  int64_t n_rows,
                                  int64_t k,
                                  float const* old_d,
                                  int64_t const* old_n,
                                  float const* cand_d,
                                  int64_t const* cand_ids,
                                  float* acc_d,
                                  int64_t* acc_n,
                                  float* bound)
{
  auto const total = n_rows * k;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r   = i / k;
    auto const src = sorted_order[i + cand_before[r]];
    float d;
    int64_t id;
    if (src < total) {
      d  = old_d[src];
      id = old_n[src];
    } else {
      d  = cand_d[src - total];
      id = cand_ids[src - total];
    }
    acc_d[i] = d;
    acc_n[i] = id;
    // A row still short of k is not unbounded: the bound it searched under still holds.
    if (i - r * k == k - 1) { bound[r] = fminf(bound[r], d); }
  }
}

__global__ void kth_bound_kernel(float const* acc_d, int64_t n_rows, int64_t k, float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    bound[r] = acc_d[r * k + k - 1];
  }
}

__global__ void sqrt_kernel(float* d, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] = sqrtf(d[i]);
  }
}

__global__ void fill_kernel(float* d, int64_t n, float value)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] = value;
  }
}

struct within_distance {
  float const* distances;
  float max_distance;
  __device__ bool operator()(int64_t i) const { return distances[i] <= max_distance; }
};

__global__ void take_kernel(int64_t const* picked,
                            int64_t n,
                            int32_t const* rows,
                            int64_t const* ids,
                            float const* distances,
                            int64_t const* id_map,
                            bool take_sqrt,
                            int32_t* out_rows,
                            int64_t* out_ids,
                            float* out_d)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const src = picked[i];
    out_rows[i]    = rows[src];
    out_ids[i]     = id_map != nullptr ? id_map[ids[src]] : ids[src];
    out_d[i]       = take_sqrt ? sqrtf(fmaxf(distances[src], 0.f)) : distances[src];
  }
}

int grid_for(int64_t n) { return static_cast<int>(std::clamp<int64_t>((n + 255) / 256, 1, 65535)); }

}  // namespace

bound_candidates::bound_candidates(int64_t capacity,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
  : rows(static_cast<std::size_t>(capacity), stream, mr),
    ids(static_cast<std::size_t>(capacity), stream, mr),
    distances(static_cast<std::size_t>(capacity), stream, mr),
    count(1, stream, mr)
{
  CUDF_CUDA_TRY(cudaMemsetAsync(count.data(), 0, sizeof(unsigned long long), stream.get()));
}

bool bound_filter_int8_supports(int64_t dim)
{
  // Multiples of 16, the widths this search is tested on, and exact int32 distances that also
  // convert to float exactly: 4 * 128^2 * dim < 2^24.
  return dim > 0 && dim % 16 == 0 && dim <= 256;
}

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
                       ::cuda::stream_ref stream)
{
  if (n == 0 || m == 0) { return; }
  CUDF_EXPECTS(bound_filter_int8_supports(dim), "bound_filter_int8: unsupported vector width");
  bound_filter_slice(raft::device_resources{stream},
                     x,
                     x_sq,
                     n,
                     id_base,
                     id_map,
                     probe,
                     probe_sq,
                     rows,
                     m,
                     dim,
                     bound,
                     float16_slack{},
                     out,
                     stream);
}

void bound_filter_group(std::vector<bound_slice> const& slices,
                        bool f16,
                        void const* probe,
                        void const* probe_sq,
                        int64_t dim,
                        float const* bound,
                        bound_candidates& out,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref /*mr*/)
{
  // cuVS searches one rectangle of probe rows by corpus rows per call, so each slice is its own.
  raft::device_resources res{stream};
  for (auto const& sl : slices) {
    if (sl.n == 0 || sl.m == 0) { continue; }
    if (f16) {
      bound_filter_slice(res,
                         static_cast<__half const*>(sl.x),
                         static_cast<float const*>(sl.x_sq),
                         sl.n,
                         sl.id_base,
                         sl.id_map,
                         static_cast<__half const*>(probe),
                         static_cast<float const*>(probe_sq),
                         sl.rows,
                         sl.m,
                         dim,
                         bound,
                         float16_slack{},
                         out,
                         stream);
    } else {
      bound_filter_slice(res,
                         static_cast<int8_t const*>(sl.x),
                         static_cast<int32_t const*>(sl.x_sq),
                         sl.n,
                         sl.id_base,
                         sl.id_map,
                         static_cast<int8_t const*>(probe),
                         static_cast<int32_t const*>(probe_sq),
                         sl.rows,
                         sl.m,
                         dim,
                         bound,
                         float16_slack{},
                         out,
                         stream);
    }
  }
}

bool bound_filter_f16_supports(int64_t dim) { return dim > 0 && dim % 16 == 0; }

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
                      ::cuda::stream_ref stream)
{
  if (n == 0 || m == 0) { return; }
  CUDF_EXPECTS(bound_filter_f16_supports(dim), "bound_filter_f16: unsupported vector width");
  bound_filter_slice(raft::device_resources{stream},
                     reinterpret_cast<__half const*>(x),
                     x_sq,
                     n,
                     id_base,
                     static_cast<int64_t const*>(nullptr),
                     reinterpret_cast<__half const*>(probe),
                     probe_sq,
                     rows,
                     m,
                     dim,
                     bound,
                     slack,
                     out,
                     stream);
}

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
                     float const* certain_below,
                     float certain_value)
{
  if (n_pairs == 0) { return; }
  // From the pin, the pairs are taken in pin-row order. A copy in layout order kept each
  // cluster's rows together, so the pairs, which arrive by cluster, read it a region at a time;
  // their pin rows lie anywhere in the column, and read in arrival order they took twice as long
  // (Deep100M in host memory: 37 ms against the copy's 16; sorted, 19).
  std::optional<rmm::device_uvector<int64_t>> order;
  if (source.pin_blocks != nullptr && n_pairs > 1) {
    rmm::device_uvector<int64_t> keys(n_pairs, stream, mr), keys_sorted(n_pairs, stream, mr);
    rmm::device_uvector<int64_t> unsorted(n_pairs, stream, mr);
    order.emplace(n_pairs, stream, mr);
    pin_row_keys_kernel<<<grid_for(n_pairs), 256, 0, stream.get()>>>(
      ids, source.row_map, n_pairs, source.n_rows, keys.data(), unsorted.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    int bits = 1;
    while ((int64_t{1} << bits) <= source.n_rows) {
      ++bits;
    }
    std::size_t temp_bytes = 0;
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  temp_bytes,
                                                  keys.data(),
                                                  keys_sorted.data(),
                                                  unsorted.data(),
                                                  order->data(),
                                                  n_pairs,
                                                  0,
                                                  bits,
                                                  stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                  temp_bytes,
                                                  keys.data(),
                                                  keys_sorted.data(),
                                                  unsorted.data(),
                                                  order->data(),
                                                  n_pairs,
                                                  0,
                                                  bits,
                                                  stream.get()));
  }
  auto const warps_per_block = 8;
  auto const grid            = static_cast<int>(
    std::clamp<int64_t>((n_pairs + warps_per_block - 1) / warps_per_block, 1, 65535));
  exact_distances_kernel<<<grid, warps_per_block * 32, 0, stream.get()>>>(
    probe,
    rows,
    k,
    ids,
    distances,
    n_pairs,
    source,
    static_cast<int>(dim),
    certain_below,
    certain_value,
    order ? order->data() : nullptr);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void gather_exact_rows(exact_rows const& source,
                       int64_t start,
                       int64_t stride,
                       int64_t count,
                       int64_t dim,
                       float* out,
                       ::cuda::stream_ref stream)
{
  if (count <= 0) { return; }
  auto const warps_per_block = 8;
  auto const grid            = static_cast<int>(
    std::clamp<int64_t>((count + warps_per_block - 1) / warps_per_block, 1, 65535));
  gather_exact_rows_kernel<<<grid, warps_per_block * 32, 0, stream.get()>>>(
    source, start, stride, count, static_cast<int>(dim), out);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void row_max_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  row_max_kernel<<<grid_for(n_rows), 256, 0, stream.get()>>>(acc_distances, n_rows, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void fill_misses(float* distances, int64_t* ids, int64_t n, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  fill_misses_kernel<<<grid_for(n), 256, 0, stream.get()>>>(distances, ids, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void map_ids(int64_t* ids, int64_t n, int64_t const* id_map, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  map_ids_kernel<<<grid_for(n), 256, 0, stream.get()>>>(ids, n, id_map);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void merge_bound_candidates(float* acc_distances,
                            int64_t* acc_neighbors,
                            int64_t n_rows,
                            int64_t k,
                            bound_candidates const& candidates,
                            int64_t n_candidates,
                            float* bound,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  if (n_candidates == 0) { return; }
  auto const acc_n = n_rows * k;
  auto const total = acc_n + n_candidates;
  rmm::device_uvector<uint64_t> keys(total, stream, mr), keys_sorted(total, stream, mr);
  rmm::device_uvector<int64_t> order(total, stream, mr), order_sorted(total, stream, mr);
  rmm::device_uvector<int32_t> per_row(n_rows + 1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(per_row.data(), 0, per_row.size() * sizeof(int32_t), stream.get()));
  merge_keys_kernel<<<grid_for(total), 256, 0, stream.get()>>>(acc_distances,
                                                               acc_n,
                                                               k,
                                                               candidates.rows.data(),
                                                               candidates.distances.data(),
                                                               n_candidates,
                                                               keys.data(),
                                                               order.data(),
                                                               per_row.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // Radix sort is stable and the accumulator entries come first, so they win ties.
  int row_bits = 1;
  while ((int64_t{1} << row_bits) < n_rows) {
    ++row_bits;
  }
  std::size_t sort_bytes = 0, scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                sort_bytes,
                                                keys.data(),
                                                keys_sorted.data(),
                                                order.data(),
                                                order_sorted.data(),
                                                total,
                                                0,
                                                32 + row_bits,
                                                stream.get()));
  rmm::device_uvector<int32_t> cand_before(n_rows + 1, stream, mr);
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, per_row.data(), cand_before.data(), n_rows + 1, stream.get()));
  rmm::device_buffer temp(std::max(sort_bytes, scan_bytes), stream, mr);
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                sort_bytes,
                                                keys.data(),
                                                keys_sorted.data(),
                                                order.data(),
                                                order_sorted.data(),
                                                total,
                                                0,
                                                32 + row_bits,
                                                stream.get()));
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    temp.data(), scan_bytes, per_row.data(), cand_before.data(), n_rows + 1, stream.get()));

  rmm::device_uvector<float> old_d(acc_n, stream, mr);
  rmm::device_uvector<int64_t> old_n(acc_n, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    old_d.data(), acc_distances, acc_n * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    old_n.data(), acc_neighbors, acc_n * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream.get()));
  merge_take_kernel<<<grid_for(acc_n), 256, 0, stream.get()>>>(order_sorted.data(),
                                                               cand_before.data(),
                                                               n_rows,
                                                               k,
                                                               old_d.data(),
                                                               old_n.data(),
                                                               candidates.distances.data(),
                                                               candidates.ids.data(),
                                                               acc_distances,
                                                               acc_neighbors,
                                                               bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void kth_distance_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  kth_bound_kernel<<<grid_for(n_rows), 256, 0, stream.get()>>>(acc_distances, n_rows, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

namespace {

__global__ void scale_kernel(float* d, int64_t n, float factor)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] *= factor;
  }
}

__global__ void normalize_rows_kernel(float const* x, int64_t n, int64_t dim, float* out)
{
  int const lane   = threadIdx.x % 32;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  for (int64_t r = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; r < n;
       r += warps) {
    float s = 0.f;
    for (int64_t c = lane; c < dim; c += 32) {
      float const v = x[r * dim + c];
      s             = fmaf(v, v, s);
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    float const inv = s > 0.f ? rsqrtf(s) : 0.f;
    for (int64_t c = lane; c < dim; c += 32) {
      out[r * dim + c] = x[r * dim + c] * inv;
    }
  }
}

}  // namespace

namespace {

constexpr int kSeedWarps = 8;

// k rounds of a warp argmin over a probe row's sample distances in shared memory; the last one
// taken is the k-th smallest. Consumes @p my.
__device__ float seed_kth(float* my, int cnt, int k, int lane)
{
  float kth = 0.f;
  for (int t = 0; t < k; ++t) {
    float best = __int_as_float(0x7f800000);
    int at     = -1;
    for (int i = lane; i < cnt; i += 32) {
      if (my[i] < best) {
        best = my[i];
        at   = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      float const ob = __shfl_xor_sync(0xffffffffu, best, o);
      int const oa   = __shfl_xor_sync(0xffffffffu, at, o);
      if (ob < best || (ob == best && oa > at)) {
        best = ob;
        at   = oa;
      }
    }
    kth = best;
    if (lane == 0 && at >= 0) { my[at] = __int_as_float(0x7f800000); }
    __syncwarp();
  }
  return kth;
}

// One warp per probe row, its sample's distances to shared memory, then seed_kth. W lanes share a
// sample row, each reading a contiguous span of it, so a warp's loads coalesce whatever the width.
template <int W>
__global__ void __launch_bounds__(kSeedWarps * 32)
  seed_bound_int8_kernel(int8_t const* __restrict__ x,
                         int32_t const* __restrict__ x_sq,
                         int8_t const* __restrict__ probe,
                         int32_t const* __restrict__ probe_sq,
                         int64_t const* __restrict__ first,
                         int32_t const* __restrict__ count,
                         int64_t const* __restrict__ order,
                         int64_t n,
                         int d,
                         int k,
                         float* __restrict__ bound)
{
  __shared__ float s_d[kSeedWarps][kSeedSample];
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const sub = lane / W, sl = lane % W;
  float* my       = s_d[warp];
  int const words = d / 4;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * kSeedWarps + warp; at < n;
       at += static_cast<int64_t>(gridDim.x) * kSeedWarps) {
    auto const r  = order != nullptr ? order[at] : at;
    int const cnt = count[r];
    if (cnt < k) {
      if (lane == 0) { bound[r] = __int_as_float(0x7f800000); }
      continue;
    }
    auto const* q = reinterpret_cast<int const*>(probe + r * d);
    for (int i0 = 0; i0 < cnt; i0 += 32 / W) {
      int const i    = i0 + sub;
      auto const row = first[r] + (i < cnt ? i : 0);
      auto const* xr = reinterpret_cast<int const*>(x + row * d);
      int dot        = 0;
      for (int w = sl; w < words; w += W) {
        dot = __dp4a(xr[w], q[w], dot);
      }
#pragma unroll
      for (int o = W / 2; o > 0; o /= 2) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
      }
      if (sl == 0 && i < cnt) { my[i] = static_cast<float>(probe_sq[r] + x_sq[row] - 2 * dot); }
    }
    __syncwarp();
    float const kth = seed_kth(my, cnt, k, lane);
    if (lane == 0) { bound[r] = kth; }
    __syncwarp();
  }
}

// The same over FLOAT16 rows, the dot accumulated in FP32.
template <int W>
__global__ void __launch_bounds__(kSeedWarps * 32)
  seed_bound_f16_kernel(uint16_t const* __restrict__ x,
                        float const* __restrict__ x_sq,
                        uint16_t const* __restrict__ probe,
                        float const* __restrict__ probe_sq,
                        int64_t const* __restrict__ first,
                        int32_t const* __restrict__ count,
                        int64_t const* __restrict__ order,
                        int64_t n,
                        int d,
                        int k,
                        float* __restrict__ bound)
{
  __shared__ float s_d[kSeedWarps][kSeedSample];
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const sub = lane / W, sl = lane % W;
  float* my       = s_d[warp];
  int const pairs = d / 2;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * kSeedWarps + warp; at < n;
       at += static_cast<int64_t>(gridDim.x) * kSeedWarps) {
    auto const r  = order != nullptr ? order[at] : at;
    int const cnt = count[r];
    if (cnt < k) {
      if (lane == 0) { bound[r] = __int_as_float(0x7f800000); }
      continue;
    }
    auto const* q = reinterpret_cast<__half2 const*>(probe + r * d);
    for (int i0 = 0; i0 < cnt; i0 += 32 / W) {
      int const i    = i0 + sub;
      auto const row = first[r] + (i < cnt ? i : 0);
      auto const* xr = reinterpret_cast<__half2 const*>(x + row * d);
      float dot      = 0.f;
      for (int w = sl; w < pairs; w += W) {
        float2 const a = __half22float2(xr[w]);
        float2 const b = __half22float2(q[w]);
        dot            = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
      }
#pragma unroll
      for (int o = W / 2; o > 0; o /= 2) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
      }
      if (sl == 0 && i < cnt) { my[i] = probe_sq[r] + x_sq[row] - 2.f * dot; }
    }
    __syncwarp();
    float const kth = seed_kth(my, cnt, k, lane);
    if (lane == 0) { bound[r] = kth; }
    __syncwarp();
  }
}

// Lanes per sample row: about eight 4-byte words each, between 4 and 32.
int seed_width(int64_t words)
{
  int w = 4;
  while (w < 32 && words >= 16 * w) {
    w *= 2;
  }
  return w;
}

template <typename Launch>
void launch_seed_width(int width, Launch&& launch)
{
  switch (width) {
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    case 16: launch(std::integral_constant<int, 16>{}); break;
    default: launch(std::integral_constant<int, 32>{}); break;
  }
}

}  // namespace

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
                     ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  auto const grid =
    static_cast<int>(std::clamp<int64_t>((n + kSeedWarps - 1) / kSeedWarps, 1, 65535));
  launch_seed_width(seed_width(dim / 4), [&](auto w) {
    seed_bound_int8_kernel<decltype(w)::value><<<grid, kSeedWarps * 32, 0, stream.get()>>>(
      x, x_sq, probe, probe_sq, first, count, order, n, static_cast<int>(dim), k, bound);
  });
  CUDF_CUDA_TRY(cudaGetLastError());
}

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
                    ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  auto const grid =
    static_cast<int>(std::clamp<int64_t>((n + kSeedWarps - 1) / kSeedWarps, 1, 65535));
  launch_seed_width(seed_width(dim / 2), [&](auto w) {
    seed_bound_f16_kernel<decltype(w)::value><<<grid, kSeedWarps * 32, 0, stream.get()>>>(
      x, x_sq, probe, probe_sq, first, count, order, n, static_cast<int>(dim), k, bound);
  });
  CUDF_CUDA_TRY(cudaGetLastError());
}

void scale_in_place(float* d, int64_t n, float factor, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  scale_kernel<<<grid_for(n), 256, 0, stream.get()>>>(d, n, factor);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void normalize_rows(float const* x, int64_t n, int64_t dim, float* out, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  auto const grid = static_cast<int>(std::clamp<int64_t>((n + 7) / 8, 1, 65535));
  normalize_rows_kernel<<<grid, 256, 0, stream.get()>>>(x, n, dim, out);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void sqrt_in_place(float* d, int64_t n, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  sqrt_kernel<<<grid_for(n), 256, 0, stream.get()>>>(d, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void fill_bound(float* bound, int64_t n, float value, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  fill_kernel<<<grid_for(n), 256, 0, stream.get()>>>(bound, n, value);
  CUDF_CUDA_TRY(cudaGetLastError());
}

radius_pairs take_within(bound_candidates const& candidates,
                         int64_t n_candidates,
                         float max_distance,
                         int64_t const* id_map,
                         bool take_sqrt,
                         ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
{
  radius_pairs out{rmm::device_uvector<int32_t>(0, stream, mr),
                   rmm::device_uvector<int64_t>(0, stream, mr),
                   rmm::device_uvector<float>(0, stream, mr)};
  if (n_candidates == 0) { return out; }
  rmm::device_uvector<int64_t> picked(n_candidates, stream, mr);
  rmm::device_uvector<int64_t> n_picked(1, stream, mr);
  thrust::counting_iterator<int64_t> const all(0);
  within_distance const keep{candidates.distances.data(), max_distance};
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(
    nullptr, temp_bytes, all, picked.data(), n_picked.data(), n_candidates, keep, stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  CUDF_CUDA_TRY(cub::DeviceSelect::If(temp.data(),
                                      temp_bytes,
                                      all,
                                      picked.data(),
                                      n_picked.data(),
                                      n_candidates,
                                      keep,
                                      stream.get()));
  int64_t n = 0;
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&n, n_picked.data(), sizeof(n), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (n == 0) { return out; }
  out.rows.resize(n, stream);
  out.ids.resize(n, stream);
  out.distances.resize(n, stream);
  take_kernel<<<grid_for(n), 256, 0, stream.get()>>>(picked.data(),
                                                     n,
                                                     candidates.rows.data(),
                                                     candidates.ids.data(),
                                                     candidates.distances.data(),
                                                     id_map,
                                                     take_sqrt,
                                                     out.rows.data(),
                                                     out.ids.data(),
                                                     out.distances.data());
  CUDF_CUDA_TRY(cudaGetLastError());
  return out;
}

}  // namespace sirius::vss
