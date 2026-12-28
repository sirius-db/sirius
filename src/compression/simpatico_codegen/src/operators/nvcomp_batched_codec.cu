// SPDX-License-Identifier: Apache-2.0
// Implementation of the low-level (batched) nvcomp codec driver. See the header
// for the frame format and rationale.

#include "codegen/util/cuda_check.hpp"
#include "decode/decode_session.hpp"
#include "nvcomp_batched_codec.hpp"
#include "util/host_observation.hpp"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace simpatico {
namespace detail {

namespace {

__host__ __device__ inline std::size_t align_up(std::size_t x, std::size_t a)
{
  return (x + a - 1) / a * a;
}

// nvcomp-status check stays local; CUDA-error checks use the shared
// throw_if_cuda_error (cuda_check.hpp).
inline void check(nvcompStatus_t s, char const* what)
{
  if (s != nvcompSuccess) {
    throw std::runtime_error(std::string("nvcomp batched: ") + what + " failed (status " +
                             std::to_string(static_cast<int>(s)) + ")");
  }
}

// One block per chunk; the block's threads cooperatively copy the chunk's
// compressed bytes from the padded scratch layout into the compact frame.
__global__ void scatter_chunks_kernel(std::uint8_t const* __restrict__ src,
                                      std::size_t src_stride,
                                      std::uint8_t* __restrict__ dst,
                                      std::size_t const* __restrict__ dst_offsets,
                                      std::size_t const* __restrict__ sizes,
                                      std::size_t num_chunks)
{
  std::size_t const chunk = blockIdx.x;
  if (chunk >= num_chunks) return;
  std::uint8_t const* s = src + chunk * src_stride;
  std::uint8_t* d       = dst + dst_offsets[chunk];
  std::size_t const n   = sizes[chunk];
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x)
    d[i] = s[i];
}

// One block builds nvcomp's per-chunk tables from the frame's header in place of the host: chunk i
// starts at the aligned header plus the aligned sizes of the chunks before it. A header that does
// not describe `num_chunks` chunks of `chunk` bytes within the frame gets empty chunks, which
// nvcomp decodes to nothing.
constexpr int kTableThreads = 256;

__global__ void build_decode_tables_kernel(std::uint8_t const* __restrict__ frame,
                                           std::size_t frame_size,
                                           std::size_t num_chunks,
                                           std::size_t chunk,
                                           std::size_t out_bytes,
                                           std::uint8_t* dst,
                                           void const** comp_ptrs,
                                           std::size_t* comp_bytes,
                                           std::size_t* uncomp_bytes,
                                           void** uncomp_ptrs)
{
  using scan = cub::BlockScan<std::size_t, kTableThreads>;
  __shared__ typename scan::TempStorage temp;
  __shared__ bool valid;
  auto const* const head   = reinterpret_cast<std::uint64_t const*>(frame);
  std::size_t const header = align_up(16 + num_chunks * sizeof(std::size_t), kFrameAlign);
  if (threadIdx.x == 0) {
    valid = frame_size >= header && head[0] == num_chunks && head[1] == chunk;
  }
  __syncthreads();
  std::size_t base = header;
  for (std::size_t tile = 0; tile < num_chunks; tile += kTableThreads) {
    std::size_t const i    = tile + threadIdx.x;
    std::size_t const size = valid && i < num_chunks ? head[2 + i] : 0;
    std::size_t offset     = 0;
    std::size_t total      = 0;
    scan(temp).ExclusiveSum(align_up(size, kFrameAlign), offset, total);
    if (i < num_chunks) {
      std::size_t const start = base + offset;
      bool const fits         = start <= frame_size && size <= frame_size - start;
      comp_ptrs[i]            = frame + (fits ? start : 0);
      comp_bytes[i]           = fits ? size : 0;
      uncomp_bytes[i]         = min(chunk, out_bytes - i * chunk);
      uncomp_ptrs[i]          = dst + i * chunk;
    }
    base += total;
    __syncthreads();
  }
}

// One block writes the first chunk that did not decode to its size, or `num_chunks`: one with no
// compressed bytes, which a frame whose header does not describe it gets, one nvcomp reports a
// failure for, or one that decoded to other than its size.
__global__ void first_failed_chunk_kernel(std::size_t const* comp_bytes,
                                          std::size_t const* uncomp_bytes,
                                          std::size_t const* actual,
                                          nvcompStatus_t const* statuses,
                                          std::size_t num_chunks,
                                          std::uint64_t* first_failed)
{
  using reduce = cub::BlockReduce<std::uint64_t, kTableThreads>;
  __shared__ typename reduce::TempStorage temp;
  std::uint64_t first = num_chunks;
  for (std::size_t i = threadIdx.x; i < num_chunks && first == num_chunks; i += kTableThreads) {
    if (comp_bytes[i] == 0 || statuses[i] != nvcompSuccess || actual[i] != uncomp_bytes[i]) {
      first = i;
    }
  }
  auto const found = reduce(temp).Reduce(first, cuda::minimum<std::uint64_t>{});
  if (threadIdx.x == 0) { *first_failed = found; }
}

}  // namespace

std::pair<std::unique_ptr<column_data_buffer>, std::size_t> batched_compress_bytes(
  batched_codec_ops const& ops,
  void const* src,
  std::size_t n_bytes,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  cudaStream_t const s = stream.get();
  if (n_bytes == 0) {
    return {std::make_unique<column_data_buffer>(make_column_data_buffer(0, stream, mr)), 0};
  }

  std::size_t const chunk      = ops.chunk_size;
  std::size_t const num_chunks = (n_bytes + chunk - 1) / chunk;

  // Uncompressed chunk pointers/sizes into the source (host-built, uploaded).
  std::vector<void const*> h_uncomp_ptrs(num_chunks);
  std::vector<std::size_t> h_uncomp_bytes(num_chunks);
  auto const* base = static_cast<std::uint8_t const*>(src);
  for (std::size_t i = 0; i < num_chunks; ++i) {
    h_uncomp_ptrs[i]  = base + i * chunk;
    h_uncomp_bytes[i] = std::min(chunk, n_bytes - i * chunk);
  }

  std::size_t max_out = 0;
  check(ops.compress_get_max_output(chunk, &max_out), "compress_get_max_output");
  std::size_t const out_stride = align_up(max_out, kFrameAlign);

  // Per-chunk output slots (worst-case sized, padded for alignment).
  rmm::device_buffer scratch(out_stride * num_chunks, stream, mr);
  std::vector<void*> h_comp_ptrs(num_chunks);
  for (std::size_t i = 0; i < num_chunks; ++i)
    h_comp_ptrs[i] = static_cast<std::uint8_t*>(scratch.data()) + i * out_stride;

  std::size_t temp_bytes = 0;
  check(ops.compress_get_temp_size(num_chunks, chunk, &temp_bytes, n_bytes, s),
        "compress_get_temp_size");
  rmm::device_buffer temp(temp_bytes, stream, mr);

  // Coalesce the per-chunk metadata arrays into ONE device allocation instead of six
  // tiny ones (uncomp ptrs/bytes, comp ptrs/bytes, dst offsets, statuses). nvcomp only
  // needs each array base to be 8-byte aligned, which sub-regions at 8*num_chunks
  // strides satisfy; this cuts the per-op device-allocation count from ~6 to 1.
  std::size_t const sz_ptr           = num_chunks * sizeof(void*);
  std::size_t const sz_size          = num_chunks * sizeof(std::size_t);
  std::size_t const sz_stat          = num_chunks * sizeof(nvcompStatus_t);
  std::size_t const off_uncomp_ptrs  = 0;
  std::size_t const off_uncomp_bytes = off_uncomp_ptrs + sz_ptr;
  std::size_t const off_comp_ptrs    = off_uncomp_bytes + sz_size;
  std::size_t const off_comp_bytes   = off_comp_ptrs + sz_ptr;
  std::size_t const off_dst_off      = off_comp_bytes + sz_size;
  std::size_t const off_statuses     = off_dst_off + sz_size;
  rmm::device_buffer meta(off_statuses + sz_stat, stream, mr);
  auto* const meta_base      = static_cast<std::uint8_t*>(meta.data());
  void* const d_uncomp_ptrs  = meta_base + off_uncomp_ptrs;
  void* const d_uncomp_bytes = meta_base + off_uncomp_bytes;
  void* const d_comp_ptrs    = meta_base + off_comp_ptrs;
  void* const d_comp_bytes   = meta_base + off_comp_bytes;
  void* const d_dst_off      = meta_base + off_dst_off;  // filled after the size readback
  void* const d_statuses     = meta_base + off_statuses;
  throw_if_cuda_error(
    cudaMemcpyAsync(
      d_uncomp_ptrs, h_uncomp_ptrs.data(), num_chunks * sizeof(void*), cudaMemcpyHostToDevice, s),
    "H2D uncomp ptrs");
  throw_if_cuda_error(cudaMemcpyAsync(d_uncomp_bytes,
                                      h_uncomp_bytes.data(),
                                      num_chunks * sizeof(std::size_t),
                                      cudaMemcpyHostToDevice,
                                      s),
                      "H2D uncomp bytes");
  throw_if_cuda_error(
    cudaMemcpyAsync(
      d_comp_ptrs, h_comp_ptrs.data(), num_chunks * sizeof(void*), cudaMemcpyHostToDevice, s),
    "H2D comp ptrs");

  check(ops.compress_async(static_cast<void const* const*>(d_uncomp_ptrs),
                           static_cast<std::size_t const*>(d_uncomp_bytes),
                           chunk,
                           num_chunks,
                           temp.data(),
                           temp_bytes,
                           static_cast<void* const*>(d_comp_ptrs),
                           static_cast<std::size_t*>(d_comp_bytes),
                           static_cast<nvcompStatus_t*>(d_statuses),
                           s),
        "compress_async");

  std::vector<std::size_t> h_comp_bytes(num_chunks);
  throw_if_cuda_error(cudaMemcpyAsync(h_comp_bytes.data(),
                                      d_comp_bytes,
                                      num_chunks * sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost,
                                      s),
                      "D2H comp bytes");
  throw_if_cuda_error(cudaStreamSynchronize(s), "sync after compress");

  // Lay out the compact frame: header + per-chunk sizes, then 256-aligned chunks.
  std::size_t const header = align_up(16 + num_chunks * sizeof(std::size_t), kFrameAlign);
  std::vector<std::size_t> h_dst_off(num_chunks);
  std::size_t cursor = header;
  for (std::size_t i = 0; i < num_chunks; ++i) {
    h_dst_off[i] = cursor;
    cursor       = align_up(cursor + h_comp_bytes[i], kFrameAlign);
  }
  std::size_t const frame_size = h_dst_off[num_chunks - 1] + h_comp_bytes[num_chunks - 1];

  // Whole words of the widest payload element, so a payload too large for a byte column can be
  // held as one (nvcomp_payload_rep::payload_type), with the padding zero.
  std::size_t const padded = align_up(frame_size, sizeof(std::uint64_t));
  auto frame = std::make_unique<column_data_buffer>(make_column_data_buffer(padded, stream, mr));
  if (padded > frame_size) {
    throw_if_cuda_error(
      cudaMemsetAsync(
        static_cast<std::uint8_t*>(frame->data()) + frame_size, 0, padded - frame_size, s),
      "zero frame padding");
  }

  // Header + sizes assembled on host, one H2D.
  std::vector<std::uint8_t> h_hdr(header, 0);
  std::uint64_t const nc = num_chunks;
  std::uint64_t const cs = chunk;
  std::memcpy(h_hdr.data(), &nc, sizeof(nc));
  std::memcpy(h_hdr.data() + 8, &cs, sizeof(cs));
  std::memcpy(h_hdr.data() + 16, h_comp_bytes.data(), num_chunks * sizeof(std::size_t));
  throw_if_cuda_error(
    cudaMemcpyAsync(frame->data(), h_hdr.data(), header, cudaMemcpyHostToDevice, s),
    "H2D frame header");

  throw_if_cuda_error(
    cudaMemcpyAsync(
      d_dst_off, h_dst_off.data(), num_chunks * sizeof(std::size_t), cudaMemcpyHostToDevice, s),
    "H2D dst offsets");

  scatter_chunks_kernel<<<static_cast<unsigned>(num_chunks), 256, 0, s>>>(
    static_cast<std::uint8_t const*>(scratch.data()),
    out_stride,
    reinterpret_cast<std::uint8_t*>(frame->data()),
    static_cast<std::size_t const*>(d_dst_off),
    static_cast<std::size_t const*>(d_comp_bytes),
    num_chunks);
  throw_if_cuda_error(cudaGetLastError(), "scatter kernel launch");

  return {std::move(frame), frame_size};
}

void batched_decompress_bytes(batched_codec_ops const& ops,
                              void const* frame,
                              std::size_t frame_size,
                              void* dst,
                              std::size_t out_bytes,
                              decode_frame& owner)
{
  cudaStream_t const s = owner.stream().get();
  if (out_bytes == 0) return;

  auto const* fbase = static_cast<std::uint8_t const*>(frame);

  // The encoder writes ceil(out_bytes / chunk_size) chunks of its chunk size, so the tables'
  // shapes are known here and a kernel fills them from the frame's header.
  std::size_t const chunk      = ops.chunk_size;
  std::size_t const num_chunks = (out_bytes + chunk - 1) / chunk;
  if (frame_size < 16 + num_chunks * sizeof(std::size_t)) {
    throw std::runtime_error("nvcomp batched: corrupt frame header");
  }

  // One device allocation holds the per-chunk tables (comp ptrs/bytes, uncomp bytes/ptrs), the
  // actual-size and status outputs, and the first chunk that failed. Sub-regions at 8*num_chunks
  // strides are 8-byte aligned, which is all nvcomp needs.
  std::size_t const sz_ptr           = num_chunks * sizeof(void*);
  std::size_t const sz_size          = num_chunks * sizeof(std::size_t);
  std::size_t const sz_stat          = num_chunks * sizeof(nvcompStatus_t);
  std::size_t const off_comp_ptrs    = 0;
  std::size_t const off_comp_bytes   = off_comp_ptrs + sz_ptr;
  std::size_t const off_uncomp_bytes = off_comp_bytes + sz_size;
  std::size_t const off_uncomp_ptrs  = off_uncomp_bytes + sz_size;
  std::size_t const off_actual       = off_uncomp_ptrs + sz_ptr;
  std::size_t const off_statuses     = off_actual + sz_size;
  static_assert(sizeof(void*) == sizeof(std::size_t) && alignof(void*) <= sizeof(std::size_t));

  rmm::device_buffer meta(off_statuses + sz_stat, owner.stream(), owner.mr());
  auto* const meta_base      = static_cast<std::uint8_t*>(meta.data());
  void* const d_comp_ptrs    = meta_base + off_comp_ptrs;
  void* const d_comp_bytes   = meta_base + off_comp_bytes;
  void* const d_uncomp_bytes = meta_base + off_uncomp_bytes;
  void* const d_uncomp_ptrs  = meta_base + off_uncomp_ptrs;
  build_decode_tables_kernel<<<1, kTableThreads, 0, s>>>(fbase,
                                                         frame_size,
                                                         num_chunks,
                                                         chunk,
                                                         out_bytes,
                                                         static_cast<std::uint8_t*>(dst),
                                                         static_cast<void const**>(d_comp_ptrs),
                                                         static_cast<std::size_t*>(d_comp_bytes),
                                                         static_cast<std::size_t*>(d_uncomp_bytes),
                                                         static_cast<void**>(d_uncomp_ptrs));
  throw_if_cuda_error(cudaGetLastError(), "chunk table kernel launch");
  void* const d_actual   = meta_base + off_actual;
  void* const d_statuses = meta_base + off_statuses;

  std::size_t temp_bytes = 0;
  check(ops.decompress_get_temp_size(num_chunks, chunk, &temp_bytes, out_bytes, s),
        "decompress_get_temp_size");
  rmm::device_buffer temp(temp_bytes, owner.stream(), owner.mr());

  check(ops.decompress_async(static_cast<void const* const*>(d_comp_ptrs),
                             static_cast<std::size_t const*>(d_comp_bytes),
                             static_cast<std::size_t const*>(d_uncomp_bytes),
                             static_cast<std::size_t*>(d_actual),
                             num_chunks,
                             temp.data(),
                             temp_bytes,
                             static_cast<void* const*>(d_uncomp_ptrs),
                             static_cast<nvcompStatus_t*>(d_statuses),
                             s),
        "decompress_async");

  // The kernel writes the pinned slot in place; the frame holds it until the stream has drained.
  auto const failed = pinned_completion_slot();
  owner.check_on_completion([failed, num_chunks] {
    if (*failed != num_chunks) {
      throw std::runtime_error("nvcomp batched: chunk " + std::to_string(*failed) + " of " +
                               std::to_string(num_chunks) + " did not decode to its size");
    }
  });
  first_failed_chunk_kernel<<<1, kTableThreads, 0, s>>>(
    static_cast<std::size_t const*>(d_comp_bytes),
    static_cast<std::size_t const*>(d_uncomp_bytes),
    static_cast<std::size_t const*>(d_actual),
    static_cast<nvcompStatus_t const*>(d_statuses),
    num_chunks,
    failed.get());
  throw_if_cuda_error(cudaGetLastError(), "chunk check kernel launch");
}

}  // namespace detail
}  // namespace simpatico
