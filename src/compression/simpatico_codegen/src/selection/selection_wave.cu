// SPDX-License-Identifier: Apache-2.0
//
// selection_wave.cu — device helpers for the row-selection wave
// (enable_fused_scan_filter). Four pieces, all mask-shaped (1 bit/row,
// 32 uint32 words per 1024-row chunk, tail bits zero):
//
//   * combine_masks_and : AND k per-column ballot masks into one batch mask.
//   * run_selection_cnt : per-chunk popcount + CUB exclusive scan ->
//                         chunk_offsets (the mask walk's per-chunk output bases) +
//                         survivor_count D2H (the one host sync — it gates
//                         wave-2 allocations).
//   * mask_to_row_indices : mask -> ascending int32 survivor rows (the TierB
//                         cudf::gather map, built once per batch).
//   * count_masked_rows : the rows set in the AND of a few masks, accumulated into
//                         a device counter that run_selection_cnt can read back
//                         with its host sync (the membership measurement).
//   * and_validity_into_mask / count_valid_survivors / compact_validity : a
//                         nullable column's stored bitmask against the mask —
//                         nulls stop a filter source selecting, and a carried
//                         column's validity is compacted to the survivors.
//
// CNT's shape is deliberate and was measured: one block per chunk is the
// obvious form and the slow one; it is word-per-thread grid-stride with a warp
// reduce instead, which works because a warp's 32 lanes cover exactly one
// chunk's 32 mask words.
//
// WHY THESE ARE NOT cudf CALLS. cudf has an apparent equivalent for each
// (bitmask_and, bools_to_mask, segmented_count_set_bits, stream compaction) and
// they were evaluated; none fits, for one structural reason. These four are
// IN-PLACE, CHUNK-SEGMENTED operations over a caller-owned arena, and cudf's
// bitmask API is allocating and whole-column:
//
//   * bitmask_and and bools_to_mask return a fresh device_buffer. Every call
//     here writes into a pre-planned slot — and the combine deliberately
//     aliases its destination onto source 0 — so using them would add a
//     per-batch allocation on the hot path.
//   * they also size by bit count, not by our padded strip, so the tail words
//     a mask must own (and must have zeroed) would be neither allocated nor
//     written. That invariant is load-bearing: the count and the gather map
//     read the full strip.
//   * segmented_count_set_bits returns a HOST vector, i.e. a D2H of every
//     per-chunk count. run_selection_cnt keeps the counts and their scan on
//     device and copies back 4 bytes.
//   * a thrust::copy_if for the row ids would redo the prefix sum that
//     chunk_offsets already holds.
//
// The closest call is combine_masks_and: cudf::detail::inplace_bitmask_and does
// write into a caller-owned destination. It is an internal detail header
// (Sirius depends on cudf/detail in only three files), it takes per-mask bit
// offsets we never use and returns a set-bit count we do not want, and it would
// replace twenty lines of uint4-vectorized code. Judged not worth the coupling
// — but it is the one worth revisiting if cudf promotes it.

#include "codegen/selection/selection.hpp"
#include "codegen/util/cuda_check.hpp"
#include "util/host_observation.hpp"

#include <rmm/device_buffer.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace sirius::codegen {

namespace {

constexpr int kBlock         = 256;  // threads per block, all kernels here
constexpr int kWordsPerChunk = 32;   // 1024 rows / 32 bits
constexpr unsigned kFullWarp = 0xffffffffu;

inline void throw_on_cuda(cudaError_t err, char const* what)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("selection_wave: ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

inline int grid_for(int64_t items, int per_block)
{
  int64_t g = (items + per_block - 1) / per_block;
  if (g < 1) g = 1;
  if (g > 4096) g = 4096;  // grid-stride covers the rest
  return static_cast<int>(g);
}

// Up-to-8 source masks, passed by value as kernel params.
struct mask_src_ptrs {
  uint32_t const* p[8];
};

// dst = AND of n srcs, uint4-vectorized (num_words is a multiple of 4: masks
// are 32 words per chunk). Grid-stride.
//
// dst is NOT __restrict__: combine_masks_and's caller aliases it against
// srcs.p[0] by design (an in-place AND-into-the-first-source), so promising
// no-alias here would be a lie the compiler is free to act on. Each thread
// only ever reads then writes its own quad index, so the aliasing is benign
// in practice, but the qualifier's absence keeps that true by construction
// rather than by accident of today's codegen.
__global__ void mask_and_combine_kernel(uint32_t* dst,
                                        mask_src_ptrs srcs,
                                        int num_srcs,
                                        int64_t num_quads)
{
  auto* d4             = reinterpret_cast<uint4*>(dst);
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; q < num_quads;
       q += stride) {
    uint4 v = reinterpret_cast<uint4 const*>(srcs.p[0])[q];
    for (int s = 1; s < num_srcs; ++s) {
      uint4 const w = reinterpret_cast<uint4 const*>(srcs.p[s])[q];
      v.x &= w.x;
      v.y &= w.y;
      v.z &= w.z;
      v.w &= w.w;
    }
    d4[q] = v;
  }
}

// Per-chunk popcount: word-per-thread, one warp covers one chunk's 32 words,
// warp shfl reduce, lane 0 writes counts[chunk]. Grid-stride over chunks.
__global__ void chunk_popcount_kernel(uint32_t const* __restrict__ words,
                                      int64_t num_chunks,
                                      uint32_t* __restrict__ counts)
{
  int const lane               = threadIdx.x & 31;
  int64_t const warps_per_grid = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  int64_t warp                 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  for (; warp < num_chunks; warp += warps_per_grid) {
    unsigned pc = __popc(words[warp * kWordsPerChunk + lane]);
    for (int o = 16; o; o >>= 1)
      pc += __shfl_down_sync(kFullWarp, pc, o);
    if (lane == 0) counts[warp] = pc;
  }
}

// *count += popcount(AND of the sources) over every word: thread popcount, warp reduce, one atomic
// per warp. Grid-stride.
__global__ void count_and_rows_kernel(mask_src_ptrs srcs,
                                      int num_srcs,
                                      int64_t num_words,
                                      uint32_t* __restrict__ count)
{
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  unsigned pc          = 0;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
       w += stride) {
    uint32_t v = srcs.p[0][w];
    for (int s = 1; s < num_srcs; ++s)
      v &= srcs.p[s][w];
    pc += __popc(v);
  }
  for (int o = 16; o; o >>= 1)
    pc += __shfl_down_sync(kFullWarp, pc, o);
  if ((threadIdx.x & 31) == 0 && pc != 0) atomicAdd(count, pc);
}

// Sentinel: chunk_offsets[nc] = chunk_offsets[nc-1] + counts[nc-1]. One thread;
// avoids a D2H round-trip for the tail (same idiom as bp_offsets_tail_kernel
// in src/bridge/offsets_cumsum.cu).
__global__ void chunk_offsets_tail_kernel(uint32_t const* __restrict__ counts,
                                          int64_t num_chunks,
                                          uint32_t* __restrict__ offsets)
{
  offsets[num_chunks] = offsets[num_chunks - 1] + counts[num_chunks - 1];
}

// mask -> ascending survivor row ids. One warp per chunk: lane l owns word l,
// warp-exclusive shfl_up prefix of popcounts gives each word's output base
// inside the chunk; bits are drained in ascending order so the global output
// is fully ordered (cudf gather map contract).
//
// The chunk's ids are staged in a per-warp shared buffer and written out as one contiguous run:
// draining straight to global makes every store instruction hit 32 different cache lines (each
// lane writes its own slice), while the staged copy is one coalesced 128-byte store per 32 ids.
__global__ void mask_to_indices_kernel(uint32_t const* __restrict__ words,
                                       uint32_t const* __restrict__ chunk_offsets,
                                       int64_t num_chunks,
                                       int32_t* __restrict__ out)
{
  extern __shared__ int32_t staged_all[];
  int const lane               = threadIdx.x & 31;
  int const warp_in_block      = threadIdx.x >> 5;
  int32_t* const staged        = staged_all + warp_in_block * SELECTION_CHUNK_ROWS;
  int64_t const warps_per_grid = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  int64_t warp                 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  for (; warp < num_chunks; warp += warps_per_grid) {
    uint32_t wv  = words[warp * kWordsPerChunk + lane];
    int const pc = __popc(wv);
    int x        = pc;
    for (int o = 1; o < 32; o <<= 1) {
      int const y = __shfl_up_sync(kFullWarp, x, o);
      if (lane >= o) x += y;
    }
    int const total    = __shfl_sync(kFullWarp, x, 31);
    int local          = x - pc;
    int32_t const row0 = static_cast<int32_t>(warp * SELECTION_CHUNK_ROWS) + lane * 32;
    while (wv) {
      int const b = __ffs(wv) - 1;
      wv &= wv - 1u;
      staged[local++] = row0 + b;
    }
    __syncwarp();
    int32_t* const dst = out + chunk_offsets[warp];
    for (int i = lane; i < total; i += 32)
      dst[i] = staged[i];
    __syncwarp();
  }
}

// Bit k of the result is set iff byte k of the 16 flag bytes in `v` is non-zero. Per 32-bit lane,
// bit 7 of each byte is set iff that byte is non-zero (the add cannot carry across bytes because
// the operand is masked to 7 bits), and one multiply gathers the four bit-7s into bits 28..31.
__device__ __forceinline__ uint32_t pack16_nonzero(uint4 v)
{
  auto const nibble = [](uint32_t x) {
    uint32_t const m = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x;
    return ((m & 0x80808080u) * 0x00204081u) >> 28;
  };
  return nibble(v.x) | (nibble(v.y) << 4) | (nibble(v.z) << 8) | (nibble(v.w) << 12);
}

// Bit i of the result is set iff p[i] is non-zero, for i in [0, count).
__device__ __forceinline__ uint32_t pack_bytes_nonzero(uint8_t const* p, int count)
{
  uint32_t bits = 0;
  for (int i = 0; i < count; ++i)
    bits |= (p[i] != 0) ? (1u << i) : 0u;
  return bits;
}

// BOOL8 flags -> packed mask words.
// One thread per word: a full word's 32 flags arrive as two 16-byte loads packed in registers. The
// 16-byte path needs a 16-byte aligned base and a misaligned vector load is a sticky
// cudaErrorMisalignedAddress that kills the context, so the base alignment is tested once and an
// unaligned base takes the byte-wise path instead.
__global__ void mask_from_bool8_kernel(uint8_t const* __restrict__ flags,
                                       int64_t num_rows,
                                       int64_t num_words,
                                       uint32_t* __restrict__ words)
{
  int64_t const stride     = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int64_t const full_words = num_rows >> 5;
  bool const aligned       = (reinterpret_cast<std::uintptr_t>(flags) & 15u) == 0;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
       w += stride) {
    uint32_t bits = 0;
    if (w < full_words) {
      uint8_t const* p = flags + (w << 5);
      if (aligned) {
        auto const* v = reinterpret_cast<uint4 const*>(p);
        bits          = pack16_nonzero(v[0]) | (pack16_nonzero(v[1]) << 16);
      } else {
        bits = pack_bytes_nonzero(p, 32);
      }
    } else {
      int64_t const live = num_rows - (w << 5);
      if (live > 0) bits = pack_bytes_nonzero(flags + (w << 5), static_cast<int>(live));
    }
    words[w] = bits;
  }
}

// A zero mask word leaves the validity word unread: past the batch's rows every mask word is zero.
__global__ void and_validity_kernel(uint32_t* __restrict__ words,
                                    uint32_t const* __restrict__ validity,
                                    int64_t num_words)
{
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
       w += stride) {
    uint32_t const v = words[w];
    if (v != 0) words[w] = v & validity[w];
  }
}

__global__ void count_valid_survivors_kernel(uint32_t const* __restrict__ words,
                                             uint32_t const* __restrict__ validity,
                                             int64_t num_words,
                                             uint32_t* __restrict__ count)
{
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  unsigned pc          = 0;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
       w += stride) {
    uint32_t const v = words[w];
    if (v != 0) pc += __popc(v & validity[w]);
  }
  for (int o = 16; o; o >>= 1)
    pc += __shfl_down_sync(kFullWarp, pc, o);
  if ((threadIdx.x & 31) == 0 && pc != 0) atomicAdd(count, pc);
}

// Validity of the survivors, in survivor order. One warp per chunk, laid out like
// mask_to_indices_kernel: lane l owns mask word l, and its survivors' validity bits are packed
// into a run of popc(word) bits at the word's output position, which straddles at most two
// output words.
__global__ void compact_validity_kernel(uint32_t const* __restrict__ words,
                                        uint32_t const* __restrict__ validity,
                                        uint32_t const* __restrict__ chunk_offsets,
                                        int64_t num_chunks,
                                        uint32_t* __restrict__ out)
{
  int const lane               = threadIdx.x & 31;
  int64_t const warps_per_grid = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  int64_t warp                 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  for (; warp < num_chunks; warp += warps_per_grid) {
    int64_t const w = warp * kWordsPerChunk + lane;
    uint32_t wv     = words[w];
    int const pc    = __popc(wv);
    int x           = pc;
    for (int o = 1; o < 32; o <<= 1) {
      int const y = __shfl_up_sync(kFullWarp, x, o);
      if (lane >= o) x += y;
    }
    if (wv != 0) {
      uint32_t const vv = validity[w];
      uint32_t packed   = 0;
      for (int k = 0; wv != 0; ++k) {
        int const b = __ffs(wv) - 1;
        wv &= wv - 1u;
        packed |= ((vv >> b) & 1u) << k;
      }
      int64_t const pos = static_cast<int64_t>(chunk_offsets[warp]) + (x - pc);
      int const shift   = static_cast<int>(pos & 31);
      if (uint32_t const low = packed << shift; low != 0) atomicOr(out + (pos >> 5), low);
      if (shift != 0) {
        if (uint32_t const high = packed >> (32 - shift); high != 0)
          atomicOr(out + (pos >> 5) + 1, high);
      }
    }
  }
}

// Chunk c is touched iff it holds a survivor, i.e. its offsets differ.
__global__ void count_touched_kernel(uint32_t const* __restrict__ offsets,
                                     int64_t num_chunks,
                                     int32_t* __restrict__ out)
{
  int32_t local     = 0;
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < num_chunks;
       c += stride) {
    if (offsets[c + 1] > offsets[c]) { ++local; }
  }
  if (local != 0) { atomicAdd(out, local); }
}

}  // namespace

void combine_masks_and(uint32_t* dst_words,
                       uint32_t const* const* src_words,
                       int num_srcs,
                       int64_t num_words,
                       ::cuda::stream_ref stream)
{
  if (num_srcs < 1 || num_srcs > 8)
    throw std::runtime_error("selection_wave: combine_masks_and needs 1..8 sources");
  if ((num_words & 3) != 0)
    throw std::runtime_error("selection_wave: num_words must be a multiple of 4");
  if (num_words == 0) return;
  mask_src_ptrs srcs{};
  for (int s = 0; s < num_srcs; ++s)
    srcs.p[s] = src_words[s];
  int64_t const num_quads = num_words / 4;
  mask_and_combine_kernel<<<grid_for(num_quads, kBlock), kBlock, 0, stream.get()>>>(
    dst_words, srcs, num_srcs, num_quads);
  throw_on_cuda(cudaPeekAtLastError(), "mask_and_combine launch");
}

void count_masked_rows(uint32_t const* const* src_words,
                       int num_srcs,
                       int64_t num_words,
                       uint32_t* count,
                       ::cuda::stream_ref stream)
{
  if (num_srcs < 1 || num_srcs > 8)
    throw std::runtime_error("selection_wave: count_masked_rows needs 1..8 sources");
  if (num_words == 0) return;
  mask_src_ptrs srcs{};
  for (int s = 0; s < num_srcs; ++s)
    srcs.p[s] = src_words[s];
  count_and_rows_kernel<<<grid_for(num_words, kBlock), kBlock, 0, stream.get()>>>(
    srcs, num_srcs, num_words, count);
  throw_on_cuda(cudaPeekAtLastError(), "count_and_rows launch");
}

int64_t run_selection_cnt(selection_mask& mask,
                          ::cuda::stream_ref stream,
                          ::cuda::mr::device_resource_ref mr,
                          counter_readback counters)
{
  if (mask.words == nullptr || mask.chunk_offsets == nullptr || mask.num_rows <= 0)
    throw std::runtime_error("selection_wave: run_selection_cnt on an unbound mask");
  int64_t const nc = selection_mask::ChunksFor(mask.num_rows);

  // Per-chunk survivor counts (transient, stream-ordered, freed on return —
  // safe: the final D2H copy below host-syncs the stream).
  rmm::device_buffer counts_buf(static_cast<std::size_t>(nc) * sizeof(uint32_t), stream, mr);
  auto* counts = static_cast<uint32_t*>(counts_buf.data());

  int const warps_per_block = kBlock / 32;
  chunk_popcount_kernel<<<grid_for(nc, warps_per_block), kBlock, 0, stream.get()>>>(
    mask.words, nc, counts);
  throw_on_cuda(cudaPeekAtLastError(), "chunk_popcount launch");

  // CUB two-call exclusive scan counts -> chunk_offsets[0..nc).
  std::size_t tmp_bytes = 0;
  throw_on_cuda(
    cub::DeviceScan::ExclusiveSum(
      nullptr, tmp_bytes, counts, mask.chunk_offsets, static_cast<int>(nc), stream.get()),
    "chunk_offsets scan probe");
  rmm::device_buffer tmp(tmp_bytes, stream, mr);
  throw_on_cuda(
    cub::DeviceScan::ExclusiveSum(
      tmp.data(), tmp_bytes, counts, mask.chunk_offsets, static_cast<int>(nc), stream.get()),
    "chunk_offsets scan");
  chunk_offsets_tail_kernel<<<1, 1, 0, stream.get()>>>(counts, nc, mask.chunk_offsets);
  throw_on_cuda(cudaPeekAtLastError(), "chunk_offsets tail launch");

  // The one host sync of the selection wave: survivor_count gates wave-2 allocations (compacted
  // TierA columns, the TierB gather map). Staged through the thread's pinned slab, see
  // read_device_bytes_completed.
  std::uint32_t total = 0;
  std::array<simpatico::device_read, 2> const reads{
    simpatico::device_read{&total, mask.chunk_offsets + nc, sizeof total},
    simpatico::device_read{counters.host.data(), counters.device, counters.host.size_bytes()}};
  simpatico::read_device_bytes_completed(std::span{reads}.first(counters.host.empty() ? 1 : 2),
                                         stream);

  mask.survivor_count = static_cast<int64_t>(total);
  return mask.survivor_count;
}

void mask_from_bool8(uint8_t const* flags,
                     int64_t num_rows,
                     uint32_t* mask_words,
                     ::cuda::stream_ref stream)
{
  if (flags == nullptr || mask_words == nullptr || num_rows <= 0)
    throw std::runtime_error("selection_wave: mask_from_bool8 on unbound buffers");
  int64_t const num_words = selection_mask::WordsFor(num_rows);
  mask_from_bool8_kernel<<<grid_for(num_words, kBlock), kBlock, 0, stream.get()>>>(
    flags, num_rows, num_words, mask_words);
  throw_on_cuda(cudaPeekAtLastError(), "mask_from_bool8 launch");
}

int64_t count_touched_chunks(uint32_t const* chunk_offsets, int64_t num_chunks)
{
  if (chunk_offsets == nullptr || num_chunks <= 0) { return -1; }
  int32_t* counter = nullptr;
  if (cudaMalloc(&counter, sizeof(int32_t)) != cudaSuccess) { return -1; }
  int64_t touched = -1;
  if (cudaMemset(counter, 0, sizeof(int32_t)) == cudaSuccess) {
    count_touched_kernel<<<grid_for(num_chunks, kBlock), kBlock>>>(
      chunk_offsets, num_chunks, counter);
    int32_t host = 0;
    if (cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(&host, counter, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
      touched = host;
    }
  }
  cudaFree(counter);
  return touched;
}

void mask_to_row_indices(selection_mask const& mask,
                         int32_t* out_indices,
                         ::cuda::stream_ref stream)
{
  if (mask.survivor_count < 0 || mask.chunk_offsets == nullptr)
    throw std::runtime_error("selection_wave: mask_to_row_indices before CNT ran");
  if (mask.survivor_count == 0) return;
  int64_t const nc          = selection_mask::ChunksFor(mask.num_rows);
  int const warps_per_block = kBlock / 32;
  size_t const smem = static_cast<size_t>(warps_per_block) * SELECTION_CHUNK_ROWS * sizeof(int32_t);
  mask_to_indices_kernel<<<grid_for(nc, warps_per_block), kBlock, smem, stream.get()>>>(
    mask.words, mask.chunk_offsets, nc, out_indices);
  throw_on_cuda(cudaPeekAtLastError(), "mask_to_indices launch");
}

void and_validity_into_mask(uint32_t* mask_words,
                            uint32_t const* validity,
                            int64_t num_rows,
                            ::cuda::stream_ref stream)
{
  if (mask_words == nullptr || num_rows <= 0)
    throw std::runtime_error("selection_wave: and_validity_into_mask on an unbound mask");
  int64_t const num_words = selection_mask::WordsFor(num_rows);
  if (validity == nullptr) {
    simpatico::throw_if_cuda_error(
      cudaMemsetAsync(mask_words, 0, num_words * sizeof(uint32_t), stream.get()),
      "all-null validity memset");
    return;
  }
  and_validity_kernel<<<grid_for(num_words, kBlock), kBlock, 0, stream.get()>>>(
    mask_words, validity, num_words);
  simpatico::throw_if_cuda_error(cudaPeekAtLastError(), "and_validity launch");
}

void count_valid_survivors(selection_mask const& mask,
                           uint32_t const* validity,
                           uint32_t* count,
                           ::cuda::stream_ref stream)
{
  if (mask.words == nullptr || count == nullptr)
    throw std::runtime_error("selection_wave: count_valid_survivors on unbound buffers");
  if (validity == nullptr || mask.num_rows <= 0) return;
  int64_t const num_words = selection_mask::WordsFor(mask.num_rows);
  count_valid_survivors_kernel<<<grid_for(num_words, kBlock), kBlock, 0, stream.get()>>>(
    mask.words, validity, num_words, count);
  simpatico::throw_if_cuda_error(cudaPeekAtLastError(), "count_valid_survivors launch");
}

void compact_validity(selection_mask const& mask,
                      uint32_t const* validity,
                      uint32_t* out_bitmask,
                      ::cuda::stream_ref stream)
{
  if (mask.survivor_count < 0 || mask.chunk_offsets == nullptr)
    throw std::runtime_error("selection_wave: compact_validity before CNT ran");
  if (mask.survivor_count == 0 || validity == nullptr) return;
  if (out_bitmask == nullptr)
    throw std::runtime_error("selection_wave: compact_validity without an output bitmask");
  int64_t const nc          = selection_mask::ChunksFor(mask.num_rows);
  int const warps_per_block = kBlock / 32;
  compact_validity_kernel<<<grid_for(nc, warps_per_block), kBlock, 0, stream.get()>>>(
    mask.words, validity, mask.chunk_offsets, nc, out_bitmask);
  simpatico::throw_if_cuda_error(cudaPeekAtLastError(), "compact_validity launch");
}

}  // namespace sirius::codegen
