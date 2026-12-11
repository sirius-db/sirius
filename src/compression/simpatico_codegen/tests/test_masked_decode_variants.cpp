// Row-selecting decode variants (mask_out / mask_consume) —
// correctness roundtrip against plain decode + host-side filtering.
//
// Pipeline under test (production entry points, not test re-implementations):
//   gpu_encode_tree (real encode kernel, OverAllocate)  ->  host compaction to
//   the dense Compact ``packed`` layout the production decode contract expects
//   ->  launch_decode_fused_tree           (plain reference)
//   ->  launch_decode_fused_tree_mask_out  (the range ballot: decode+range-pred -> mask)
//   ->  host CNT-equivalent (per-chunk popcount + exclusive scan)
//   ->  launch_decode_fused_tree_compacted (the mask walk / index walk)
//
// Verified properties:
//   1. plain render is byte-identical with and without the variant argument,
//      and the mask variants get distinct entry symbols + sources (their own
//      JIT-cache entries); non-Bitpack-leaf roots are rejected.
//   2. ballot mask words match a host-computed mask bit-for-bit, INCLUDING the
//      zeroed tail bits/words of a partial last chunk (buffer is pre-filled
//      0xFF to prove the kernel writes the zeros).
//   3. mask-walk compacted output equals plain-decode + host filter, row order
//      preserved, for mid/all/none selectivities; a zero-survivor chunk
//      exercises the in-kernel early return; a constant (bits==0) chunk
//      exercises the chunk_min short-circuit.
//   4. mask_consume without chunk_offsets (CNT not run) fails cleanly.
//   5. the ballot at the predicate boundaries the engine actually emits:
//      one-sided conjuncts arrive as INT64_MIN / INT64_MAX and an empty range
//      as {0, -1}, so the packed-domain bound arithmetic must saturate; checked
//      on every lane width with negative chunk minima, a full-width (32-bit)
//      int32 chunk, a 40-bit int64 chunk (the decoded-domain path), constant
//      chunks among packed ones and a partial tail.
//   6. the index walk across its operating selectivities (0.1% .. 50%) on a
//      chunk count that leaves the last block's warps partially past the batch.
//   7. a compacted decode into a wider element type (out_dtype) writes the
//      sign-extended values, through both the mask walk and the index walk.
//
// GPU required (encode/decode kernels + NVRTC). Same standalone-main harness
// as the other tests in this directory.

#include "api/compressed_table_io.hpp"
#include "api/simpatico_codegen.hpp"
#include "codegen/codegen_bridge.hpp"
#include "codegen/decode/jit/renderer.hpp"
#include "codegen/decode/masked_launch.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/jit/nvrtc_compiler.hpp"
#include "codegen/selection/selection.hpp"
#include "decode_session_test_access.hpp"
#include "gpu_encode.hpp"
#include "operators/onpair_representation.hpp"
#include "test_utils.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace jit = codegen::jit;
namespace cdj = codegen::decode::jit;
using codegen::OpKind;
using codegen_test::device_ptr;
using codegen_test::GpuEncoded;
using sirius::codegen::range_predicate;
using sirius::codegen::selection_mask;

namespace {

constexpr std::int64_t kChunk = codegen::kChunkSize;  // 1024
constexpr int kWordsPerChunk  = static_cast<int>(kChunk / 32);

int g_failures = 0;

// These tests deliberately exercise raw launchers with externally owned buffers. The session owns
// their frame and drains both normal and exceptional paths before any test owner can unwind.
template <auto Launch, typename... Args>
bool completed_decode(::cuda::stream_ref stream, Args&&... args)
{
  std::array const streams{stream};
  simpatico::decode_session session{streams, rmm::mr::get_current_device_resource_ref()};
  auto& frame = simpatico::decode_session_test_access::frame(session);
  // A launcher passed as a non-type template argument decays to a plain function pointer, which
  // drops default arguments, so the compacted launcher's trailing out_dtype must be given here.
  if constexpr (std::is_invocable_v<decltype(Launch), Args&&..., decltype(frame)>) {
    Launch(std::forward<Args>(args)..., frame);
  } else {
    Launch(std::forward<Args>(args)..., frame, nullptr);
  }
  session.finish();
  return true;
}

// As completed_decode for the compacted launcher, storing each value in the wider `out_dtype`.
template <typename... Args>
bool completed_widened_decode(::cuda::stream_ref stream, char const* out_dtype, Args&&... args)
{
  std::array const streams{stream};
  simpatico::decode_session session{streams, rmm::mr::get_current_device_resource_ref()};
  auto& frame = simpatico::decode_session_test_access::frame(session);
  simpatico::launch_decode_fused_tree_compacted(std::forward<Args>(args)..., frame, out_dtype);
  session.finish();
  return true;
}

#define REQUIRE_MSG(cond, ...)                    \
  do {                                            \
    if (!(cond)) {                                \
      std::fprintf(stderr, "FAIL: " __VA_ARGS__); \
      std::fprintf(stderr, "\n");                 \
      ++g_failures;                               \
      return false;                               \
    }                                             \
  } while (0)

std::uint64_t splitmix64(std::uint64_t& s)
{
  s += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = s;
  z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z               = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Chunk-shaped test data: base + [0, range) pseudo-random, with
//   chunk 2 = constant (bits==0 short-circuit),
//   chunk 4 = confined to the top quarter of the domain (zero survivors
//             under the mid-selectivity predicate -> mask-walk early return).
template <typename Element>
std::vector<Element> gen_data(std::int64_t n,
                              std::int64_t base,
                              std::int64_t range,
                              std::int64_t step = 1)
{
  std::vector<Element> v(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t c = i / kChunk;
    std::uint64_t s      = 0xC0FFEEull ^ (0xD1B54A32D192ED03ull * static_cast<std::uint64_t>(i));
    const std::int64_t r =
      static_cast<std::int64_t>(splitmix64(s) % static_cast<std::uint64_t>(range));
    std::int64_t val;
    if (c == 2) {
      val = base + range / 3;  // constant chunk, inside the mid predicate
    } else if (c == 4) {
      val = base + (3 * range) / 4 + r % (range / 4 + 1);  // above the mid predicate
    } else {
      val = base + r;
    }
    v[static_cast<std::size_t>(i)] = static_cast<Element>(base + (val - base) * step);
  }
  return v;
}

// Host reference mask: nc*32 words, bit r%32 of word (r/32) set iff
// data[r] in [lo, hi]; tail bits/words zero.
template <typename Element>
std::vector<std::uint32_t> host_mask(const std::vector<Element>& data,
                                     std::int64_t nc,
                                     range_predicate pred)
{
  std::vector<std::uint32_t> m(static_cast<std::size_t>(nc) * kWordsPerChunk, 0u);
  for (std::size_t r = 0; r < data.size(); ++r) {
    const std::int64_t v = static_cast<std::int64_t>(data[r]);
    if (v >= pred.lo && v <= pred.hi) m[r / 32] |= (1u << (r % 32));
  }
  return m;
}

// Replace the OverAllocate ``packed`` channel of bitpack node ``node_id``
// with the dense Compact layout (chunk c's live words at the exclusive scan
// of ceil(count*bits/32), plus 3 zeroed guard words) so the production
// launchers' synthesized bp_offsets match the buffer. Mirrors
// compact_bitpack_packed's layout on host.
bool compact_packed_on_host(GpuEncoded& enc, std::int64_t nc, std::int32_t node_id = 0)
{
  const auto key_packed = jit::buffer_key(node_id, "packed");
  auto it               = enc.buffers.find(key_packed);
  REQUIRE_MSG(it != enc.buffers.end(), "missing %d.packed", node_id);
  const std::size_t total_words = it->second.length;
  const std::size_t stride      = total_words / static_cast<std::size_t>(nc);

  std::vector<std::uint32_t> over(total_words);
  std::vector<std::uint8_t> bits(static_cast<std::size_t>(nc));
  std::vector<std::int32_t> count(static_cast<std::size_t>(nc));
  if (cudaMemcpy(over.data(), it->second.ptr, total_words * 4, cudaMemcpyDeviceToHost) !=
        cudaSuccess ||
      cudaMemcpy(bits.data(),
                 device_ptr<std::uint8_t>(enc, node_id, "chunk_bits"),
                 bits.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(count.data(),
                 device_ptr<std::int32_t>(enc, node_id, "chunk_count"),
                 count.size() * 4,
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    REQUIRE_MSG(false, "compact_packed_on_host: D2H failed");
  }

  std::vector<std::uint32_t> dense;
  dense.reserve(total_words + 3);
  for (std::int64_t c = 0; c < nc; ++c) {
    const std::size_t live = (static_cast<std::size_t>(count[static_cast<std::size_t>(c)]) *
                                bits[static_cast<std::size_t>(c)] +
                              31) /
                             32;
    const std::uint32_t* src = over.data() + static_cast<std::size_t>(c) * stride;
    dense.insert(dense.end(), src, src + live);
  }
  dense.insert(dense.end(), 3, 0u);  // guard words for the 3-word gather

  CUdeviceptr d = enc.upload_bytes(dense.data(), dense.size() * 4);
  enc.buffers[key_packed] =
    jit::LabeledBuffer{reinterpret_cast<const void*>(d), dense.size(), sizeof(std::uint32_t)};
  return true;
}

// Arbitrary host-side selection mask (the consuming variants accept ANY mask,
// e.g. one ANDed together from other columns' ballot outputs): ~keep_bp/10000
// of the bits set, chunk ``zero_chunk`` fully cleared (early-return path), tail
// bits/words beyond n zero (contract).
std::vector<std::uint32_t> make_host_mask(
  std::int64_t n, std::int64_t nc, unsigned seed, unsigned keep_bp, std::int64_t zero_chunk)
{
  std::vector<std::uint32_t> m(static_cast<std::size_t>(nc) * kWordsPerChunk, 0u);
  for (std::int64_t r = 0; r < n; ++r) {
    if (r / kChunk == zero_chunk) continue;
    std::uint64_t s = seed ^ (0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(r + 1));
    if (splitmix64(s) % 10000ull < keep_bp) m[static_cast<std::size_t>(r) / 32] |= (1u << (r % 32));
  }
  return m;
}

// Survivors of ``mask`` in row order: what every compacting decode must produce.
template <typename Element>
std::vector<Element> host_filter(const std::vector<Element>& data,
                                 const std::vector<std::uint32_t>& mask)
{
  std::vector<Element> out;
  for (std::size_t r = 0; r < data.size(); ++r) {
    if ((mask[r / 32] >> (r % 32)) & 1u) out.push_back(data[r]);
  }
  return out;
}

// The ascending global row-id list the mask->indices wave would build.
std::vector<std::int32_t> host_row_indices(const std::vector<std::uint32_t>& mask, std::int64_t n)
{
  std::vector<std::int32_t> out;
  for (std::int64_t r = 0; r < n; ++r) {
    if ((mask[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u) {
      out.push_back(static_cast<std::int32_t>(r));
    }
  }
  return out;
}

// Exclusive per-chunk survivor prefix (host CNT-equivalent). Returns total.
std::int64_t host_cnt(const std::vector<std::uint32_t>& mask,
                      std::int64_t nc,
                      std::vector<std::uint32_t>& chunk_offsets)
{
  chunk_offsets.assign(static_cast<std::size_t>(nc) + 1, 0u);
  std::uint32_t acc = 0;
  for (std::int64_t c = 0; c < nc; ++c) {
    chunk_offsets[static_cast<std::size_t>(c)] = acc;
    for (int w = 0; w < kWordsPerChunk; ++w)
      acc += static_cast<std::uint32_t>(
        __builtin_popcount(mask[static_cast<std::size_t>(c) * kWordsPerChunk + w]));
  }
  chunk_offsets[static_cast<std::size_t>(nc)] = acc;
  return acc;
}

template <typename Element>
bool run_roundtrip(
  const std::string& dtype, std::int64_t base, std::int64_t range, int arch, std::int64_t step = 1)
{
  const std::int64_t n  = 5 * kChunk + 700;  // partial tail chunk
  const std::int64_t nc = codegen::num_chunks_for(n);
  const ::cuda::stream_ref stream{cudaStream_t{}};

  const std::vector<Element> data = gen_data<Element>(n, base, range, step);

  auto tree         = jit::FusedTree::make(OpKind::Bitpack);
  tree->bitpack_gcd = true;

  GpuEncoded enc = codegen_test::gpu_encode_tree<Element>(*tree, dtype, data.data(), n, arch);
  if (!compact_packed_on_host(enc, nc)) return false;
  if (step > 1) {
    Element chunk0_divisor{};
    cudaMemcpy(&chunk0_divisor,
               device_ptr<Element>(enc, 0, "chunk_divisors"),
               sizeof(Element),
               cudaMemcpyDeviceToHost);
    REQUIRE_MSG(static_cast<std::int64_t>(chunk0_divisor) % step == 0,
                "[%s] bitpack did not fold the common divisor %lld",
                dtype.c_str(),
                static_cast<long long>(step));
  }

  // --- Plain reference through the production launcher. -------------------
  CUdeviceptr d_plain = enc.alloc(static_cast<std::size_t>(n) * sizeof(Element));
  REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree>(
                stream, *tree, enc.buffers, dtype.c_str(), n, reinterpret_cast<void*>(d_plain)),
              "[%s] plain launch_decode_fused_tree failed",
              dtype.c_str());
  std::vector<Element> plain(static_cast<std::size_t>(n));
  cudaMemcpy(plain.data(),
             reinterpret_cast<const void*>(d_plain),
             plain.size() * sizeof(Element),
             cudaMemcpyDeviceToHost);
  REQUIRE_MSG(plain == data, "[%s] plain decode != original input", dtype.c_str());

  // --- Range ballot -> host CNT-equivalent -> mask walk, for three selectivities. ---
  const std::int64_t span       = range * step;
  const range_predicate preds[] = {
    {base + span / 4, base + span / 2},  // mid (chunk 4 has zero survivors)
    {base, base + span},                 // all pass
    {base + 2 * span, base + 3 * span},  // none pass
  };
  const char* pred_names[] = {"mid", "all", "none"};

  const std::size_t nwords = static_cast<std::size_t>(nc) * kWordsPerChunk;
  for (int p = 0; p < 3; ++p) {
    CUdeviceptr d_mask = enc.alloc(nwords * 4);
    cudaMemset(reinterpret_cast<void*>(d_mask), 0xFF, nwords * 4);  // prove tail zeroing

    selection_mask sm;
    sm.words    = reinterpret_cast<std::uint32_t*>(d_mask);
    sm.num_rows = n;

    // mask_consume before CNT ran (no chunk_offsets) must fail cleanly.
    if (p == 0) {
      REQUIRE_MSG(throws<std::invalid_argument>([&] {
                    completed_decode<simpatico::launch_decode_fused_tree_compacted>(
                      stream,
                      *tree,
                      enc.buffers,
                      dtype.c_str(),
                      n,
                      sm,
                      simpatico::row_enumeration{},
                      reinterpret_cast<void*>(d_plain));
                  }),
                  "[%s] mask_consume without chunk_offsets should fail",
                  dtype.c_str());
    }

    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_mask_out>(
                  stream, *tree, enc.buffers, dtype.c_str(), n, preds[p], sm),
                "[%s/%s] launch_decode_fused_tree_mask_out failed",
                dtype.c_str(),
                pred_names[p]);

    std::vector<std::uint32_t> mask_dev(nwords);
    cudaMemcpy(
      mask_dev.data(), reinterpret_cast<const void*>(d_mask), nwords * 4, cudaMemcpyDeviceToHost);
    const std::vector<std::uint32_t> mask_ref = host_mask(data, nc, preds[p]);
    REQUIRE_MSG(mask_dev == mask_ref,
                "[%s/%s] range ballot mask mismatch vs host reference",
                dtype.c_str(),
                pred_names[p]);

    // Host CNT-equivalent: per-chunk popcount + exclusive prefix scan.
    std::vector<std::uint32_t> chunk_offsets(static_cast<std::size_t>(nc) + 1, 0u);
    std::uint32_t acc = 0;
    for (std::int64_t c = 0; c < nc; ++c) {
      chunk_offsets[static_cast<std::size_t>(c)] = acc;
      for (int w = 0; w < kWordsPerChunk; ++w)
        acc += static_cast<std::uint32_t>(
          __builtin_popcount(mask_ref[static_cast<std::size_t>(c) * kWordsPerChunk + w]));
    }
    chunk_offsets[static_cast<std::size_t>(nc)] = acc;
    const std::int64_t survivors                = acc;

    CUdeviceptr d_offs = enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4);
    sm.chunk_offsets   = reinterpret_cast<std::uint32_t*>(d_offs);
    sm.survivor_count  = survivors;

    CUdeviceptr d_out =
      enc.alloc(static_cast<std::size_t>(survivors > 0 ? survivors : 1) * sizeof(Element));
    cudaMemset(reinterpret_cast<void*>(d_out),
               0xAB,
               static_cast<std::size_t>(survivors > 0 ? survivors : 1) * sizeof(Element));

    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_compacted>(
                  stream,
                  *tree,
                  enc.buffers,
                  dtype.c_str(),
                  n,
                  sm,
                  simpatico::row_enumeration{},
                  reinterpret_cast<void*>(d_out)),
                "[%s/%s] compacted (mask walk) launch failed",
                dtype.c_str(),
                pred_names[p]);

    // Reference: plain decode + host filter (row order preserved).
    std::vector<Element> expect;
    expect.reserve(static_cast<std::size_t>(survivors));
    for (std::size_t r = 0; r < data.size(); ++r) {
      const std::int64_t v = static_cast<std::int64_t>(data[r]);
      if (v >= preds[p].lo && v <= preds[p].hi) expect.push_back(data[r]);
    }
    REQUIRE_MSG(static_cast<std::int64_t>(expect.size()) == survivors,
                "[%s/%s] internal: survivor count mismatch",
                dtype.c_str(),
                pred_names[p]);

    std::vector<Element> got(static_cast<std::size_t>(survivors));
    if (survivors > 0) {
      cudaMemcpy(got.data(),
                 reinterpret_cast<const void*>(d_out),
                 got.size() * sizeof(Element),
                 cudaMemcpyDeviceToHost);
    }
    REQUIRE_MSG(got == expect,
                "[%s/%s] mask-walk compacted output != plain decode + host filter (%zu survivors)",
                dtype.c_str(),
                pred_names[p],
                expect.size());

    // The index walk (index_consume) must produce the exact same compacted output from
    // the ascending global row-index list (mask->indices wave equivalent).
    std::vector<std::int32_t> row_indices;
    row_indices.reserve(static_cast<std::size_t>(survivors));
    for (std::int64_t r = 0; r < n; ++r)
      if ((mask_ref[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u)
        row_indices.push_back(static_cast<std::int32_t>(r));
    CUdeviceptr d_idx =
      enc.upload_bytes(row_indices.data(), row_indices.size() * sizeof(std::int32_t));

    CUdeviceptr d_out4 =
      enc.alloc(static_cast<std::size_t>(survivors > 0 ? survivors : 1) * sizeof(Element));
    cudaMemset(reinterpret_cast<void*>(d_out4),
               0xCD,
               static_cast<std::size_t>(survivors > 0 ? survivors : 1) * sizeof(Element));
    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_compacted>(
                  stream,
                  *tree,
                  enc.buffers,
                  dtype.c_str(),
                  n,
                  sm,
                  simpatico::row_enumeration{reinterpret_cast<const std::int32_t*>(d_idx), nullptr},
                  reinterpret_cast<void*>(d_out4)),
                "[%s/%s] compacted (index walk) launch failed",
                dtype.c_str(),
                pred_names[p]);
    std::vector<Element> got4(static_cast<std::size_t>(survivors));
    if (survivors > 0) {
      cudaMemcpy(got4.data(),
                 reinterpret_cast<const void*>(d_out4),
                 got4.size() * sizeof(Element),
                 cudaMemcpyDeviceToHost);
    }
    REQUIRE_MSG(got4 == expect,
                "[%s/%s] index-walk output != the mask-walk/host reference (%zu survivors)",
                dtype.c_str(),
                pred_names[p],
                expect.size());

    // The sparse walk must produce the same compacted output from a chunk-CSR
    // row set — same survivors, expressed as touched chunks + uint16 positions,
    // and launched over only those chunks.
    {
      std::vector<std::uint32_t> csr_chunks, csr_blocks;
      std::vector<std::uint16_t> csr_rows;
      csr_blocks.push_back(0);
      for (std::int64_t c = 0; c < nc; ++c) {
        std::vector<std::uint16_t> in_chunk;
        for (std::int64_t r = c * kChunk; r < std::min<std::int64_t>((c + 1) * kChunk, n); ++r) {
          if ((mask_ref[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u) {
            in_chunk.push_back(static_cast<std::uint16_t>(r - c * kChunk));
          }
        }
        if (in_chunk.empty()) continue;  // untouched chunks are absent, not empty
        csr_chunks.push_back(static_cast<std::uint32_t>(c));
        csr_rows.insert(csr_rows.end(), in_chunk.begin(), in_chunk.end());
        csr_blocks.push_back(static_cast<std::uint32_t>(csr_rows.size()));
      }
      REQUIRE_MSG(static_cast<std::int64_t>(csr_rows.size()) == survivors,
                  "[%s/%s] CSR row count %zu != %lld survivors",
                  dtype.c_str(),
                  pred_names[p],
                  csr_rows.size(),
                  static_cast<long long>(survivors));
      if (survivors > 0) {
        sirius::codegen::chunk_row_set rs;
        rs.chunk_ids = reinterpret_cast<const std::uint32_t*>(
          enc.upload_bytes(csr_chunks.data(), csr_chunks.size() * 4));
        rs.block_offsets = reinterpret_cast<const std::uint32_t*>(
          enc.upload_bytes(csr_blocks.data(), csr_blocks.size() * 4));
        rs.in_chunk_rows = reinterpret_cast<const std::uint16_t*>(
          enc.upload_bytes(csr_rows.data(), csr_rows.size() * 2));
        rs.num_touched   = static_cast<std::int64_t>(csr_chunks.size());
        rs.num_survivors = survivors;
        rs.num_rows      = n;
        REQUIRE_MSG(rs.valid(), "[%s/%s] built an invalid row set", dtype.c_str(), pred_names[p]);

        CUdeviceptr d_sparse = enc.alloc(static_cast<std::size_t>(survivors) * sizeof(Element));
        cudaMemset(reinterpret_cast<void*>(d_sparse),
                   0xEF,
                   static_cast<std::size_t>(survivors) * sizeof(Element));
        REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_compacted>(
                      stream,
                      *tree,
                      enc.buffers,
                      dtype.c_str(),
                      n,
                      sm,
                      simpatico::row_enumeration{nullptr, &rs},
                      reinterpret_cast<void*>(d_sparse)),
                    "[%s/%s] sparse (chunk_csr) launch failed",
                    dtype.c_str(),
                    pred_names[p]);
        std::vector<Element> got_sparse(static_cast<std::size_t>(survivors));
        cudaMemcpy(got_sparse.data(),
                   reinterpret_cast<const void*>(d_sparse),
                   got_sparse.size() * sizeof(Element),
                   cudaMemcpyDeviceToHost);
        REQUIRE_MSG(got_sparse == expect,
                    "[%s/%s] sparse output != the mask-walk/host reference (%zu touched chunks of "
                    "%lld, %lld survivors)",
                    dtype.c_str(),
                    pred_names[p],
                    csr_chunks.size(),
                    static_cast<long long>(nc),
                    static_cast<long long>(survivors));
      }
    }

    std::printf("PASS: %s/%s k3+k4 (survivors=%lld of %lld)\n",
                dtype.c_str(),
                pred_names[p],
                static_cast<long long>(survivors),
                static_cast<long long>(n));
  }

  // Index-walk singleton: exactly one listed row (deep in a late chunk) — exercises
  // the one-survivor block path and all-other-blocks early return.
  {
    const std::int64_t row = 3 * kChunk + 321;
    std::vector<std::uint32_t> chunk_offsets(static_cast<std::size_t>(nc) + 1, 0u);
    for (std::int64_t c = 0; c <= nc; ++c)
      chunk_offsets[static_cast<std::size_t>(c)] = (c > 3) ? 1u : 0u;
    const std::int32_t idx_host = static_cast<std::int32_t>(row);

    selection_mask sm1;
    sm1.words         = reinterpret_cast<std::uint32_t*>(d_plain);  // unused by the index walk
    sm1.num_rows      = n;
    sm1.chunk_offsets = reinterpret_cast<std::uint32_t*>(
      enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
    sm1.survivor_count = 1;

    CUdeviceptr d_idx1 = enc.upload_bytes(&idx_host, sizeof(idx_host));
    CUdeviceptr d_out1 = enc.alloc(sizeof(Element));
    REQUIRE_MSG(
      completed_decode<simpatico::launch_decode_fused_tree_compacted>(
        stream,
        *tree,
        enc.buffers,
        dtype.c_str(),
        n,
        sm1,
        simpatico::row_enumeration{reinterpret_cast<const std::int32_t*>(d_idx1), nullptr},
        reinterpret_cast<void*>(d_out1)),
      "[%s] index-walk singleton launch failed",
      dtype.c_str());
    Element got1{};
    cudaMemcpy(
      &got1, reinterpret_cast<const void*>(d_out1), sizeof(Element), cudaMemcpyDeviceToHost);
    REQUIRE_MSG(got1 == data[static_cast<std::size_t>(row)],
                "[%s] index-walk singleton decoded wrong value",
                dtype.c_str());
    std::printf("PASS: %s k4-singleton (row=%lld)\n", dtype.c_str(), static_cast<long long>(row));
  }
  return true;
}

// Saturating int64 arithmetic for predicate construction: a fixture whose base
// sits near the int64 limits must still be able to state "below the domain".
std::int64_t sat64(__int128 v)
{
  constexpr __int128 lo = std::numeric_limits<std::int64_t>::min();
  constexpr __int128 hi = std::numeric_limits<std::int64_t>::max();
  return static_cast<std::int64_t>(v < lo ? lo : (v > hi ? hi : v));
}

// The range ballot at the boundaries the roundtrip's finite predicates never
// reach. The engine emits INT64_MIN / INT64_MAX for one-sided conjuncts and
// {0, -1} for an empty range, so the ballot's per-chunk bound arithmetic must
// saturate rather than overflow; lane-typed extremes, a predicate that misses
// the domain on either side, one that straddles the chunk minimum and a point
// predicate on the constant (bits==0) chunk's value cover the accept-all /
// reject-all / packed-compare branches. The data keeps gen_data's constant
// chunk and partial tail; the (base, range) pair picks the lane width, the
// sign of the chunk minima and the bit width (32 on int32 = the full lane,
// 40 on int64 = the decoded-domain path). Masks are compared bit-for-bit
// against the host reference from a 0xFF-filled buffer, proving the tail
// words are written zero.
template <typename Element>
bool run_ballot_edges(
  const std::string& dtype, const char* label, std::int64_t base, std::int64_t range, int arch)
{
  const std::int64_t n  = 5 * kChunk + 700;
  const std::int64_t nc = codegen::num_chunks_for(n);
  const ::cuda::stream_ref stream{cudaStream_t{}};

  const std::vector<Element> data = gen_data<Element>(n, base, range);
  auto tree                       = jit::FusedTree::make(OpKind::Bitpack);
  GpuEncoded enc = codegen_test::gpu_encode_tree<Element>(*tree, dtype, data.data(), n, arch);
  if (!compact_packed_on_host(enc, nc)) return false;

  constexpr std::int64_t kMin64 = std::numeric_limits<std::int64_t>::min();
  constexpr std::int64_t kMax64 = std::numeric_limits<std::int64_t>::max();
  const auto t_min              = static_cast<std::int64_t>(std::numeric_limits<Element>::min());
  const auto t_max              = static_cast<std::int64_t>(std::numeric_limits<Element>::max());
  const __int128 b              = base;
  const __int128 r              = range;
  const std::int64_t mid        = sat64(b + r / 2);
  const std::int64_t constant   = base + range / 3;  // gen_data's chunk 2
  // The straddle case brackets chunk 0's ACTUAL minimum: on a 2^32 range `base` itself is almost
  // never drawn, so a straddle around it would have no survivors and pin nothing new.
  const __int128 chunk0_min = *std::min_element(data.begin(), data.begin() + kChunk);
  struct Case {
    const char* name;
    range_predicate pred;
  };
  const Case cases[] = {
    {"two_sided", {sat64(b + r / 4), mid}},
    {"open_low_INT64_MIN", {kMin64, mid}},
    {"open_high_INT64_MAX", {mid, kMax64}},
    {"all_INT64", {kMin64, kMax64}},
    {"disjoint_above", {sat64(b + r + 100), sat64(b + r + 200)}},
    {"disjoint_below", {kMin64, sat64(b - 1)}},
    {"lane_typed_open_low", {t_min, mid}},
    {"lane_typed_open_high", {mid, t_max}},
    {"straddle_minimum", {sat64(chunk0_min - 100), sat64(chunk0_min + 3)}},
    {"point_on_constant_chunk", {constant, constant}},
    {"empty_range", {mid, mid - 1}},
    {"empty_range_canonical", {0, -1}},  // clamp_to_decode_range's empty range
  };

  const std::size_t nwords = static_cast<std::size_t>(nc) * kWordsPerChunk;
  std::string survivors_report;
  for (const Case& c : cases) {
    CUdeviceptr d_mask = enc.alloc(nwords * 4);
    cudaMemset(reinterpret_cast<void*>(d_mask), 0xFF, nwords * 4);
    selection_mask sm;
    sm.words    = reinterpret_cast<std::uint32_t*>(d_mask);
    sm.num_rows = n;
    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_mask_out>(
                  stream, *tree, enc.buffers, dtype.c_str(), n, c.pred, sm),
                "[ballot-edges/%s/%s] mask_out launch failed",
                label,
                c.name);
    std::vector<std::uint32_t> got(nwords);
    cudaMemcpy(
      got.data(), reinterpret_cast<const void*>(d_mask), nwords * 4, cudaMemcpyDeviceToHost);
    const std::vector<std::uint32_t> ref = host_mask(data, nc, c.pred);
    std::size_t survivors                = 0;
    for (const auto w : ref)
      survivors += static_cast<std::size_t>(__builtin_popcount(w));
    REQUIRE_MSG(
      got == ref,
      "[ballot-edges/%s/%s] ballot mask != host reference for [%lld, %lld] (%zu survivors)",
      label,
      c.name,
      static_cast<long long>(c.pred.lo),
      static_cast<long long>(c.pred.hi),
      survivors);
    REQUIRE_MSG(std::string_view{c.name} != "straddle_minimum" || survivors > 0,
                "[ballot-edges/%s] straddle_minimum fixture has no survivors",
                label);
    survivors_report += std::string(" ") + c.name + "=" + std::to_string(survivors);
  }
  std::printf("PASS: ballot-edges/%s (of %lld rows:%s)\n",
              label,
              static_cast<long long>(n),
              survivors_report.c_str());
  return true;
}

// The divisor-aware ballot where the chunk's domain spans almost all of int64. The values
// INT64_MIN + k * 5 * 2^60 fold the divisor 5 * 2^60 into two-bit residuals, so a lower
// bound's distance from the chunk minimum is close to 2^64 and rounding it up to a whole
// number of divisors must not wrap.
bool run_ballot_divisor_edges(int arch)
{
  const std::int64_t n = kChunk;
  const ::cuda::stream_ref stream{cudaStream_t{}};
  constexpr std::int64_t kMin64 = std::numeric_limits<std::int64_t>::min();
  constexpr std::int64_t kMax64 = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kStep  = std::int64_t{5} << 60;
  const auto value              = [&](std::int64_t k) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(kMin64) +
                                     static_cast<std::uint64_t>(k) *
                                       static_cast<std::uint64_t>(kStep));
  };

  std::vector<std::int64_t> data(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    data[static_cast<std::size_t>(i)] = value(i % 4);
  }
  auto tree         = jit::FusedTree::make(OpKind::Bitpack);
  tree->bitpack_gcd = true;
  GpuEncoded enc =
    codegen_test::gpu_encode_tree<std::int64_t>(*tree, "int64_t", data.data(), n, arch);
  if (!compact_packed_on_host(enc, 1)) return false;
  std::int64_t divisor = 0;
  cudaMemcpy(&divisor,
             device_ptr<std::int64_t>(enc, 0, "chunk_divisors"),
             sizeof(divisor),
             cudaMemcpyDeviceToHost);
  REQUIRE_MSG(divisor == kStep, "[ballot-divisor] divisor %lld", static_cast<long long>(divisor));

  struct Case {
    const char* name;
    range_predicate pred;
  };
  const Case cases[] = {
    {"at_top_value", {value(3), kMax64}},
    {"just_above_top", {value(3) + 1, kMax64}},
    {"just_above_second", {value(2) + 1, kMax64}},
    {"just_above_minimum", {kMin64 + 1, kMax64}},
    {"below_top", {kMin64, value(3) - 1}},
    {"all_INT64", {kMin64, kMax64}},
    {"between_values", {value(1) + 1, value(2) - 1}},
  };
  const std::size_t nwords = kWordsPerChunk;
  for (const Case& c : cases) {
    CUdeviceptr d_mask = enc.alloc(nwords * 4);
    cudaMemset(reinterpret_cast<void*>(d_mask), 0xFF, nwords * 4);
    selection_mask sm;
    sm.words    = reinterpret_cast<std::uint32_t*>(d_mask);
    sm.num_rows = n;
    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_mask_out>(
                  stream, *tree, enc.buffers, "int64_t", n, c.pred, sm),
                "[ballot-divisor/%s] mask_out launch failed",
                c.name);
    std::vector<std::uint32_t> got(nwords);
    cudaMemcpy(
      got.data(), reinterpret_cast<const void*>(d_mask), nwords * 4, cudaMemcpyDeviceToHost);
    REQUIRE_MSG(got == host_mask(data, 1, c.pred),
                "[ballot-divisor/%s] ballot mask != host reference for [%lld, %lld]",
                c.name,
                static_cast<long long>(c.pred.lo),
                static_cast<long long>(c.pred.hi));
  }
  std::printf("PASS: ballot-divisor/int64 near-full-range divisor\n");
  return true;
}

// The index walk across its operating range of selectivities. The batch's
// chunk count is deliberately not a multiple of the chunks a block serves, so
// the last block's trailing warps address chunks past the batch and must
// return before touching per-chunk metadata; chunk 5 has no survivors; the tail
// chunk is partial. chunk_offsets and row_indices follow the CNT and
// mask->indices contracts, and the output must equal plain decode + host filter.
// The (base, range) pair picks the packed width, so the 32-bit funnel-shift
// unpack (int32, full lane) and the int64 wide select (bits > 32) get a value
// roundtrip and not only a render-text check.
template <typename Element>
bool run_index_walk_selectivities(const std::string& dtype,
                                  const char* label,
                                  std::int64_t base,
                                  std::int64_t range,
                                  std::initializer_list<unsigned> keep_bps,
                                  int arch)
{
  const std::int64_t n  = 37 * kChunk + 500;
  const std::int64_t nc = codegen::num_chunks_for(n);
  REQUIRE_MSG(nc % cdj::chunks_per_block(cdj::kShapeIndexConsume) != 0,
              "fixture must leave the last block of the index walk partially past the batch");
  const ::cuda::stream_ref stream{cudaStream_t{}};

  const std::vector<Element> data = gen_data<Element>(n, base, range);
  auto tree                       = jit::FusedTree::make(OpKind::Bitpack);
  GpuEncoded enc = codegen_test::gpu_encode_tree<Element>(*tree, dtype, data.data(), n, arch);
  if (!compact_packed_on_host(enc, nc)) return false;

  for (const unsigned keep_bp : keep_bps) {
    const std::vector<std::uint32_t> mask =
      make_host_mask(n, nc, 0x1D8 + keep_bp, keep_bp, /*zero_chunk=*/5);
    std::vector<std::uint32_t> chunk_offsets;
    const std::int64_t survivors = host_cnt(mask, nc, chunk_offsets);
    REQUIRE_MSG(
      chunk_offsets[5] == chunk_offsets[6], "[index/%s] fixture lost its empty chunk", label);
    const std::vector<std::int32_t> row_indices = host_row_indices(mask, n);
    const std::vector<Element> expect           = host_filter(data, mask);
    REQUIRE_MSG(static_cast<std::int64_t>(expect.size()) == survivors && survivors > 0,
                "[index/%s/%u bp] internal: survivor count mismatch",
                label,
                keep_bp);

    selection_mask sm;
    sm.words    = reinterpret_cast<std::uint32_t*>(enc.upload_bytes(mask.data(), mask.size() * 4));
    sm.num_rows = n;
    sm.chunk_offsets = reinterpret_cast<std::uint32_t*>(
      enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
    sm.survivor_count = survivors;
    CUdeviceptr d_idx =
      enc.upload_bytes(row_indices.data(), row_indices.size() * sizeof(std::int32_t));
    CUdeviceptr d_out = enc.alloc(static_cast<std::size_t>(survivors) * sizeof(Element));
    cudaMemset(
      reinterpret_cast<void*>(d_out), 0xCD, static_cast<std::size_t>(survivors) * sizeof(Element));

    REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_compacted>(
                  stream,
                  *tree,
                  enc.buffers,
                  dtype.c_str(),
                  n,
                  sm,
                  simpatico::row_enumeration{reinterpret_cast<const std::int32_t*>(d_idx), nullptr},
                  reinterpret_cast<void*>(d_out)),
                "[index/%s/%u bp] index-walk launch failed",
                label,
                keep_bp);
    std::vector<Element> got(static_cast<std::size_t>(survivors));
    cudaMemcpy(got.data(),
               reinterpret_cast<const void*>(d_out),
               got.size() * sizeof(Element),
               cudaMemcpyDeviceToHost);
    REQUIRE_MSG(got == expect,
                "[index/%s/%u bp] index-walk output != plain decode + host filter (%lld survivors)",
                label,
                keep_bp,
                static_cast<long long>(survivors));
    std::printf("PASS: index-walk/%s at %.2f%% (survivors=%lld of %lld, %lld chunks)\n",
                label,
                keep_bp / 100.0,
                static_cast<long long>(survivors),
                static_cast<long long>(n),
                static_cast<long long>(nc));
  }
  return true;
}

// the delta mask walk: masked compacting decode of a delta->bitpack column.
// The mask is host-generated (arbitrary — in production it comes from other
// columns' ballot wave), CNT-equivalent on host, then mask_consume must equal
// plain decode + host filter.
template <typename Element>
bool run_delta_masked(const std::string& dtype, int arch)
{
  const std::int64_t n  = 5 * kChunk + 700;
  const std::int64_t nc = codegen::num_chunks_for(n);
  const ::cuda::stream_ref stream{cudaStream_t{}};

  // Orderkey-like: monotone with small steps (delta diffs bitpack tightly).
  std::vector<Element> data(static_cast<std::size_t>(n));
  std::int64_t v = 1000;
  for (std::int64_t i = 0; i < n; ++i) {
    std::uint64_t s = 0xBADD1Eull ^ (0xD1B54A32D192ED03ull * static_cast<std::uint64_t>(i + 1));
    v += static_cast<std::int64_t>(splitmix64(s) % 16ull);
    data[static_cast<std::size_t>(i)] = static_cast<Element>(v);
  }

  auto tree =
    jit::FusedTree::make(OpKind::Delta, {{"differences", jit::FusedTree::make(OpKind::Bitpack)}});

  GpuEncoded enc = codegen_test::gpu_encode_tree<Element>(*tree, dtype, data.data(), n, arch);
  // Delta root = node 0, bitpack differences child = node 1.
  if (!compact_packed_on_host(enc, nc, /*node_id=*/1)) return false;

  CUdeviceptr d_plain = enc.alloc(static_cast<std::size_t>(n) * sizeof(Element));
  REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree>(
                stream, *tree, enc.buffers, dtype.c_str(), n, reinterpret_cast<void*>(d_plain)),
              "[delta/%s] plain launch failed",
              dtype.c_str());
  std::vector<Element> plain(static_cast<std::size_t>(n));
  cudaMemcpy(plain.data(),
             reinterpret_cast<const void*>(d_plain),
             plain.size() * sizeof(Element),
             cudaMemcpyDeviceToHost);
  REQUIRE_MSG(plain == data, "[delta/%s] plain decode != original input", dtype.c_str());

  const std::vector<std::uint32_t> mask = make_host_mask(n, nc, 0x5EED, 3700, /*zero_chunk=*/1);
  std::vector<std::uint32_t> chunk_offsets;
  const std::int64_t survivors = host_cnt(mask, nc, chunk_offsets);

  selection_mask sm;
  sm.words    = reinterpret_cast<std::uint32_t*>(enc.upload_bytes(mask.data(), mask.size() * 4));
  sm.num_rows = n;
  sm.chunk_offsets = reinterpret_cast<std::uint32_t*>(
    enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
  sm.survivor_count = survivors;

  CUdeviceptr d_out =
    enc.alloc(static_cast<std::size_t>(survivors > 0 ? survivors : 1) * sizeof(Element));
  REQUIRE_MSG(
    completed_decode<simpatico::launch_decode_fused_tree_compacted>(stream,
                                                                    *tree,
                                                                    enc.buffers,
                                                                    dtype.c_str(),
                                                                    n,
                                                                    sm,
                                                                    simpatico::row_enumeration{},
                                                                    reinterpret_cast<void*>(d_out)),
    "[delta/%s] mask-walk decode launch failed",
    dtype.c_str());

  std::vector<Element> expect;
  expect.reserve(static_cast<std::size_t>(survivors));
  for (std::int64_t r = 0; r < n; ++r)
    if ((mask[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u)
      expect.push_back(data[static_cast<std::size_t>(r)]);

  std::vector<Element> got(static_cast<std::size_t>(survivors));
  if (survivors > 0) {
    cudaMemcpy(got.data(),
               reinterpret_cast<const void*>(d_out),
               got.size() * sizeof(Element),
               cudaMemcpyDeviceToHost);
  }
  REQUIRE_MSG(got == expect,
              "[delta/%s] the delta mask walk compacted output != plain decode + host filter (%lld "
              "survivors)",
              dtype.c_str(),
              static_cast<long long>(survivors));
  std::printf("PASS: delta/%s (survivors=%lld of %lld)\n",
              dtype.c_str(),
              static_cast<long long>(survivors),
              static_cast<long long>(n));

  // Delta ballot (mask_out on the delta root): fused range predicate over the
  // fully reconstructed values -> mask words, no column output.  Data is
  // monotone, so a value band selects a contiguous row band; also all/none.
  {
    const std::int64_t v_lo = static_cast<std::int64_t>(data[static_cast<std::size_t>(n / 4)]);
    const std::int64_t v_hi =
      static_cast<std::int64_t>(data[static_cast<std::size_t>((3 * n) / 4)]);
    const std::int64_t v_max = static_cast<std::int64_t>(data[static_cast<std::size_t>(n - 1)]);
    const range_predicate preds[] = {
      {v_lo, v_hi},              // mid band
      {0, v_max},                // all pass
      {v_max + 1, v_max + 100},  // none pass
    };
    const char* names[]      = {"mid", "all", "none"};
    const std::size_t nwords = static_cast<std::size_t>(nc) * kWordsPerChunk;
    for (int p = 0; p < 3; ++p) {
      CUdeviceptr d_mask1 = enc.alloc(nwords * 4);
      cudaMemset(reinterpret_cast<void*>(d_mask1), 0xFF, nwords * 4);  // prove tail zeroing
      selection_mask sm1;
      sm1.words    = reinterpret_cast<std::uint32_t*>(d_mask1);
      sm1.num_rows = n;
      REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_mask_out>(
                    stream, *tree, enc.buffers, dtype.c_str(), n, preds[p], sm1),
                  "[delta-k1/%s/%s] mask_out launch failed",
                  dtype.c_str(),
                  names[p]);
      std::vector<std::uint32_t> got_mask(nwords);
      cudaMemcpy(got_mask.data(),
                 reinterpret_cast<const void*>(d_mask1),
                 nwords * 4,
                 cudaMemcpyDeviceToHost);
      const std::vector<std::uint32_t> ref_mask = host_mask(data, nc, preds[p]);
      REQUIRE_MSG(got_mask == ref_mask,
                  "[delta-ballot/%s/%s] delta ballot mask != host reference",
                  dtype.c_str(),
                  names[p]);
      std::printf("PASS: delta-k1/%s/%s\n", dtype.c_str(), names[p]);
    }
  }
  return true;
}

// the dictionary gather: masked constant-width dictionary gather.  Codes are
// bitpacked int32 with small constant-width keys; the kernel must copy
// exactly the survivors' key bytes, compacted, in row order.
bool run_dict_gather(std::int32_t key_width, int arch)
{
  const std::int64_t n        = 3 * kChunk + 511;
  const std::int64_t nc       = codegen::num_chunks_for(n);
  const std::int32_t num_keys = 3;
  const ::cuda::stream_ref stream{cudaStream_t{}};

  std::vector<std::int32_t> codes(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    std::uint64_t s = 0xD1C7ull ^ (0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(i + 1));
    // Chunk 1 constant (bits==0 short-circuit on the code leaf).
    codes[static_cast<std::size_t>(i)] =
      (i / kChunk == 1) ? 2 : static_cast<std::int32_t>(splitmix64(s) % num_keys);
  }

  auto tree = jit::FusedTree::make(OpKind::Bitpack);
  GpuEncoded enc =
    codegen_test::gpu_encode_tree<std::int32_t>(*tree, "int32_t", codes.data(), n, arch);
  if (!compact_packed_on_host(enc, nc)) return false;

  // Key pool: key k = key_width copies of ('A' + k), so any wrong
  // code/rank/width shows up as a byte mismatch.
  std::vector<char> keys(static_cast<std::size_t>(num_keys) * key_width);
  for (std::int32_t k = 0; k < num_keys; ++k)
    for (std::int32_t b = 0; b < key_width; ++b)
      keys[static_cast<std::size_t>(k) * key_width + b] = static_cast<char>('A' + k);
  CUdeviceptr d_keys = enc.upload_bytes(keys.data(), keys.size());

  const std::vector<std::uint32_t> mask = make_host_mask(n, nc, 0xD1C7, 4200, /*zero_chunk=*/2);
  std::vector<std::uint32_t> chunk_offsets;
  const std::int64_t survivors = host_cnt(mask, nc, chunk_offsets);

  selection_mask sm;
  sm.words    = reinterpret_cast<std::uint32_t*>(enc.upload_bytes(mask.data(), mask.size() * 4));
  sm.num_rows = n;
  sm.chunk_offsets = reinterpret_cast<std::uint32_t*>(
    enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
  sm.survivor_count = survivors;

  const std::size_t out_bytes = static_cast<std::size_t>(survivors > 0 ? survivors : 1) * key_width;
  CUdeviceptr d_out           = enc.alloc(out_bytes);
  cudaMemset(reinterpret_cast<void*>(d_out), 0xEE, out_bytes);

  REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_dict_gather>(
                stream,
                *tree,
                enc.buffers,
                "int32_t",
                n,
                sm,
                simpatico::row_enumeration{},
                reinterpret_cast<const void*>(d_keys),
                key_width,
                reinterpret_cast<void*>(d_out)),
              "[dict/w%d] dict_gather launch failed",
              key_width);

  std::vector<char> expect;
  expect.reserve(static_cast<std::size_t>(survivors) * key_width);
  for (std::int64_t r = 0; r < n; ++r) {
    if ((mask[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u) {
      const std::int32_t code = codes[static_cast<std::size_t>(r)];
      expect.insert(expect.end(),
                    keys.begin() + static_cast<std::size_t>(code) * key_width,
                    keys.begin() + static_cast<std::size_t>(code + 1) * key_width);
    }
  }

  std::vector<char> got(static_cast<std::size_t>(survivors) * key_width);
  if (!got.empty()) {
    cudaMemcpy(
      got.data(), reinterpret_cast<const void*>(d_out), got.size(), cudaMemcpyDeviceToHost);
  }
  REQUIRE_MSG(got == expect,
              "[dict/w%d] dictionary-gathered chars != host reference (%lld survivors)",
              key_width,
              static_cast<long long>(survivors));
  std::printf("PASS: dict/w%d (survivors=%lld of %lld)\n",
              key_width,
              static_cast<long long>(survivors),
              static_cast<long long>(n));
  return true;
}

// the str_split gather: str_split masked survivor meta + fixed char copy.
// `deep` = offsets->delta->rle->bitpack, constant length; shallow =
// offsets->bitpack, variable lengths.
bool run_str_split_masked(bool deep, int arch)
{
  const std::int64_t n     = 4 * kChunk + 300;            // string rows
  const std::int64_t n_off = n + 1;                       // offsets elements
  const std::int64_t nc    = codegen::num_chunks_for(n);  // row chunks
  const ::cuda::stream_ref stream{cudaStream_t{}};
  const char* tag = deep ? "str-deep" : "str-shallow";

  // Host strings: offsets cumulative; chars pseudo-random bytes.
  std::vector<std::int32_t> offsets(static_cast<std::size_t>(n_off));
  offsets[0] = 0;
  for (std::int64_t r = 0; r < n; ++r) {
    std::uint64_t s        = 0x57Ull ^ (0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(r + 1));
    const std::int32_t len = deep ? 15 : static_cast<std::int32_t>(3 + splitmix64(s) % 10ull);
    offsets[static_cast<std::size_t>(r) + 1] = offsets[static_cast<std::size_t>(r)] + len;
  }
  const std::int64_t chars_bytes = offsets[static_cast<std::size_t>(n)];
  std::vector<char> chars(static_cast<std::size_t>(chars_bytes));
  for (std::int64_t b = 0; b < chars_bytes; ++b) {
    std::uint64_t s = 0xC4A5ull ^ (0xD1B54A32D192ED03ull * static_cast<std::uint64_t>(b + 1));
    chars[static_cast<std::size_t>(b)] = static_cast<char>('a' + splitmix64(s) % 26ull);
  }

  auto tree = deep
                ? jit::FusedTree::make(
                    OpKind::Delta,
                    {{"differences",
                      jit::FusedTree::make(OpKind::Rle,
                                           {{"runs", jit::FusedTree::make(OpKind::Bitpack)},
                                            {"values", jit::FusedTree::make(OpKind::Bitpack)}})}})
                : jit::FusedTree::make(OpKind::Bitpack);

  GpuEncoded enc =
    codegen_test::gpu_encode_tree<std::int32_t>(*tree, "int32_t", offsets.data(), n_off, arch);
  const std::int64_t nc_off = codegen::num_chunks_for(n_off);
  if (deep) {
    // Preorder: delta=0 -> rle=1 -> {runs=2, values=3} (lex order).
    if (!compact_packed_on_host(enc, nc_off, /*node_id=*/2)) return false;
    if (!compact_packed_on_host(enc, nc_off, /*node_id=*/3)) return false;
  } else {
    if (!compact_packed_on_host(enc, nc_off, /*node_id=*/0)) return false;
  }

  // Plain offsets decode through the production launcher = cascade sanity.
  CUdeviceptr d_plain = enc.alloc(static_cast<std::size_t>(n_off) * sizeof(std::int32_t));
  REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree>(
                stream, *tree, enc.buffers, "int32_t", n_off, reinterpret_cast<void*>(d_plain)),
              "[%s] plain offsets decode failed",
              tag);
  std::vector<std::int32_t> plain(static_cast<std::size_t>(n_off));
  cudaMemcpy(plain.data(),
             reinterpret_cast<const void*>(d_plain),
             plain.size() * sizeof(std::int32_t),
             cudaMemcpyDeviceToHost);
  REQUIRE_MSG(plain == offsets, "[%s] plain offsets decode != input", tag);

  // Row-space mask; force the chunk-boundary rows of chunks 0 and 2 on so
  // the next-chunk first-offset peek is exercised (chunk 1 is all-zero).
  std::vector<std::uint32_t> mask = make_host_mask(n, nc, 0x57A7, 4000, /*zero_chunk=*/1);
  mask[(0 * kChunk + 1023) / 32] |= (1u << ((0 * kChunk + 1023) % 32));
  mask[(2 * kChunk + 1023) / 32] |= (1u << ((2 * kChunk + 1023) % 32));
  std::vector<std::uint32_t> chunk_offsets;
  const std::int64_t survivors = host_cnt(mask, nc, chunk_offsets);

  selection_mask sm;
  sm.words    = reinterpret_cast<std::uint32_t*>(enc.upload_bytes(mask.data(), mask.size() * 4));
  sm.num_rows = n;
  sm.chunk_offsets = reinterpret_cast<std::uint32_t*>(
    enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
  sm.survivor_count = survivors;

  CUdeviceptr d_src = enc.alloc(static_cast<std::size_t>(survivors) * sizeof(std::int64_t));
  CUdeviceptr d_len = enc.alloc(static_cast<std::size_t>(survivors) * sizeof(std::int32_t));
  REQUIRE_MSG(completed_decode<simpatico::launch_decode_fused_tree_str_split_meta>(
                stream,
                *tree,
                enc.buffers,
                "int32_t",
                n,
                sm,
                simpatico::row_enumeration{},
                reinterpret_cast<std::int64_t*>(d_src),
                reinterpret_cast<std::int32_t*>(d_len)),
              "[%s] str_split_meta launch failed",
              tag);

  std::vector<std::int64_t> src_got(static_cast<std::size_t>(survivors));
  std::vector<std::int32_t> len_got(static_cast<std::size_t>(survivors));
  cudaMemcpy(src_got.data(),
             reinterpret_cast<const void*>(d_src),
             src_got.size() * 8,
             cudaMemcpyDeviceToHost);
  cudaMemcpy(len_got.data(),
             reinterpret_cast<const void*>(d_len),
             len_got.size() * 4,
             cudaMemcpyDeviceToHost);

  std::vector<std::int64_t> src_ref;
  std::vector<std::int32_t> len_ref;
  std::vector<std::int32_t> out_off(1, 0);
  std::vector<char> chars_ref;
  for (std::int64_t r = 0; r < n; ++r) {
    if ((mask[static_cast<std::size_t>(r) / 32] >> (r % 32)) & 1u) {
      const std::int32_t o0 = offsets[static_cast<std::size_t>(r)];
      const std::int32_t o1 = offsets[static_cast<std::size_t>(r) + 1];
      src_ref.push_back(o0);
      len_ref.push_back(o1 - o0);
      out_off.push_back(out_off.back() + (o1 - o0));
      chars_ref.insert(chars_ref.end(), chars.begin() + o0, chars.begin() + o1);
    }
  }
  REQUIRE_MSG(src_got == src_ref && len_got == len_ref,
              "[%s] str_split meta (src offsets / lengths) != host reference (%lld survivors)",
              tag,
              static_cast<long long>(survivors));

  // Phase 2: fixed char copy against the host gather.
  CUdeviceptr d_chars         = enc.upload_bytes(chars.data(), chars.size());
  CUdeviceptr d_out_off       = enc.upload_bytes(out_off.data(), out_off.size() * 4);
  const std::size_t out_bytes = chars_ref.empty() ? 1 : chars_ref.size();
  CUdeviceptr d_out_chars     = enc.alloc(out_bytes);
  cudaMemset(reinterpret_cast<void*>(d_out_chars), 0xEE, out_bytes);
  REQUIRE_MSG(completed_decode<simpatico::launch_masked_char_copy>(
                stream,
                reinterpret_cast<const void*>(d_chars),
                reinterpret_cast<const std::int64_t*>(d_src),
                reinterpret_cast<const std::int32_t*>(d_out_off),
                survivors,
                reinterpret_cast<void*>(d_out_chars)),
              "[%s] masked_char_copy launch failed",
              tag);
  std::vector<char> chars_got(chars_ref.size());
  if (!chars_got.empty()) {
    cudaMemcpy(chars_got.data(),
               reinterpret_cast<const void*>(d_out_chars),
               chars_got.size(),
               cudaMemcpyDeviceToHost);
  }
  REQUIRE_MSG(chars_got == chars_ref,
              "[%s] str_split gathered chars != host reference (%zu bytes)",
              tag,
              chars_ref.size());
  std::printf("PASS: %s (survivors=%lld of %lld, %zu chars)\n",
              tag,
              static_cast<long long>(survivors),
              static_cast<long long>(n),
              chars_ref.size());
  return true;
}

// Render-level contract checks (no kernel launches).
bool render_checks()
{
  auto bp = jit::FusedTree::make(OpKind::Bitpack);

  // 1. plain is byte-identical with and without the variant argument.
  const cdj::DecodeKernelSpec s3 = cdj::render(*bp, "int64_t", 8);
  const cdj::DecodeKernelSpec s4 = cdj::render(*bp, "int64_t", 8, cdj::kShapePlain);
  REQUIRE_MSG(s3.source == s4.source && s3.entry_symbol == s4.entry_symbol,
              "plain render changed by the variant default argument");

  // 2. mask variants: distinct symbols + sources, same input channels.
  const cdj::DecodeKernelSpec k1 = cdj::render(*bp, "int64_t", 8, cdj::kShapeMaskOut);
  const cdj::DecodeKernelSpec k3 = cdj::render(*bp, "int64_t", 8, cdj::kShapeMaskConsume);
  REQUIRE_MSG(k1.entry_symbol == s3.entry_symbol + "_mask_out",
              "mask_out entry symbol suffix wrong: %s",
              k1.entry_symbol.c_str());
  REQUIRE_MSG(k3.entry_symbol == s3.entry_symbol + "_mask_consume",
              "mask_consume entry symbol suffix wrong: %s",
              k3.entry_symbol.c_str());
  REQUIRE_MSG(k1.source != s3.source && k3.source != s3.source && k1.source != k3.source,
              "variant sources must be distinct (JIT-cache separation)");
  REQUIRE_MSG(k1.buffers.size() == s3.buffers.size() && k3.buffers.size() == s3.buffers.size(),
              "variants must not change the input-channel manifest");
  // Predicate constants must be parameters, not literals baked into source.
  REQUIRE_MSG(k1.source.find("pred_lo") != std::string::npos &&
                k1.source.find("pred_hi") != std::string::npos,
              "mask_out source must take pred_lo/pred_hi kernel params");

  // 3. Delta root: mask_out AND mask_consume both render (the delta ballot via the
  //    generic value_source seam; the delta mask walk tuned), each with its own symbol
  //    + source.
  auto delta =
    jit::FusedTree::make(OpKind::Delta, {{"differences", jit::FusedTree::make(OpKind::Bitpack)}});
  bool rejected                      = false;
  const cdj::DecodeKernelSpec dplain = cdj::render(*delta, "int64_t", 8);
  const cdj::DecodeKernelSpec dk1    = cdj::render(*delta, "int64_t", 8, cdj::kShapeMaskOut);
  REQUIRE_MSG(dk1.entry_symbol == dplain.entry_symbol + "_mask_out",
              "delta-ballot entry symbol suffix wrong: %s",
              dk1.entry_symbol.c_str());
  REQUIRE_MSG(dk1.source.find("selection mask (generic)") != std::string::npos &&
                dk1.source.find("pred_lo") != std::string::npos &&
                dk1.buffers.size() == dplain.buffers.size(),
              "the delta ballot must render via the generic seam with pred params, same manifest");
  const cdj::DecodeKernelSpec dmask = cdj::render(*delta, "int64_t", 8, cdj::kShapeMaskConsume);
  REQUIRE_MSG(dmask.entry_symbol == dplain.entry_symbol + "_mask_consume",
              "the delta mask walk entry symbol suffix wrong: %s",
              dmask.entry_symbol.c_str());
  REQUIRE_MSG(dmask.source != dplain.source && dmask.buffers.size() == dplain.buffers.size(),
              "the delta mask walk must differ in source only, not in the channel manifest");

  // 4. Dictionary gather: bitpack code leaf only; distinct symbol; key pool +
  //    width are kernel params (never literals in the source).
  const cdj::DecodeKernelSpec k5  = cdj::render(*bp, "int32_t", 8, cdj::kShapeDictGather);
  const cdj::DecodeKernelSpec p32 = cdj::render(*bp, "int32_t", 8);
  REQUIRE_MSG(k5.entry_symbol == p32.entry_symbol + "_mask_dict",
              "dictionary-gather entry symbol suffix wrong: %s",
              k5.entry_symbol.c_str());
  REQUIRE_MSG(k5.source.find("keys_chars") != std::string::npos &&
                k5.source.find("key_width") != std::string::npos,
              "dictionary-gather source must take keys_chars/key_width kernel params");
  REQUIRE_MSG(k5.buffers.size() == p32.buffers.size(),
              "dictionary gather must not change the input-channel manifest");
  rejected = false;
  try {
    (void)cdj::render(*delta, "int64_t", 8, cdj::kShapeDictGather);
  } catch (const cdj::RenderError&) {
    rejected = true;
  }
  REQUIRE_MSG(rejected, "dict_gather on a Delta root must throw RenderError");

  // 5. Index walk (index_consume): bitpack leaf only; own symbol; index list + offsets
  //    are kernel params; delta roots rejected (fall back to the delta mask walk).
  const cdj::DecodeKernelSpec k4 = cdj::render(*bp, "int64_t", 8, cdj::kShapeIndexConsume);
  REQUIRE_MSG(k4.entry_symbol == s3.entry_symbol + "_index_consume",
              "index-walk entry symbol suffix wrong: %s",
              k4.entry_symbol.c_str());
  REQUIRE_MSG(k4.source.find("row_indices") != std::string::npos &&
                k4.source.find("chunk_offsets") != std::string::npos,
              "index-walk source must take row_indices/chunk_offsets kernel params");
  REQUIRE_MSG(k4.buffers.size() == s3.buffers.size(),
              "index walk must not change the input-channel manifest");
  REQUIRE_MSG(k4.source != k3.source && k4.source != s3.source,
              "index-walk source must be distinct (JIT-cache separation)");
  rejected = false;
  try {
    (void)cdj::render(*delta, "int64_t", 8, cdj::kShapeIndexConsume);
  } catch (const cdj::RenderError&) {
    rejected = true;
  }
  REQUIRE_MSG(rejected, "index_consume on a Delta root must throw RenderError");

  // 6. str_split_meta: bitpack + delta roots render (with the next-chunk
  //    peek), rle root rejected; params not literals.
  const cdj::DecodeKernelSpec k6 = cdj::render(*bp, "int32_t", 8, cdj::kShapeStrSplitMeta);
  REQUIRE_MSG(k6.entry_symbol == p32.entry_symbol + "_str_meta",
              "str_split_meta entry symbol suffix wrong: %s",
              k6.entry_symbol.c_str());
  REQUIRE_MSG(
    k6.source.find("len_out") != std::string::npos && k6.source.find("next0") != std::string::npos,
    "str_split_meta source must take len_out and emit the next-chunk peek");
  auto deep_offsets = jit::FusedTree::make(
    OpKind::Delta,
    {{"differences",
      jit::FusedTree::make(OpKind::Rle,
                           {{"runs", jit::FusedTree::make(OpKind::Bitpack)},
                            {"values", jit::FusedTree::make(OpKind::Bitpack)}})}});
  const cdj::DecodeKernelSpec k6d =
    cdj::render(*deep_offsets, "int32_t", 8, cdj::kShapeStrSplitMeta);
  REQUIRE_MSG(k6d.source.find("delta_first_0[chunk_id + 1]") != std::string::npos,
              "str_split_meta delta root must peek delta_first[chunk_id+1]");
  rejected = false;
  try {
    auto rle_root = jit::FusedTree::make(OpKind::Rle,
                                         {{"runs", jit::FusedTree::make(OpKind::Bitpack)},
                                          {"values", jit::FusedTree::make(OpKind::Bitpack)}});
    (void)cdj::render(*rle_root, "int32_t", 8, cdj::kShapeStrSplitMeta);
  } catch (const cdj::RenderError&) {
    rejected = true;
  }
  REQUIRE_MSG(rejected, "str_split_meta on an Rle root must throw RenderError");

  // 7. Compositional mask_consume: a FOR-rooted cascade renders through the
  //    generic value_source seam (no hand-written variant needed).
  auto for_tree =
    jit::FusedTree::make(OpKind::For, {{"deltas", jit::FusedTree::make(OpKind::Bitpack)}});
  const cdj::DecodeKernelSpec kfor = cdj::render(*for_tree, "int64_t", 8, cdj::kShapeMaskConsume);
  REQUIRE_MSG(kfor.entry_symbol.find("_mask_consume") != std::string::npos &&
                kfor.source.find("compacted output (generic)") != std::string::npos,
              "FOR-rooted mask_consume must render via the generic seam");

  // 8. Launch geometry the launcher follows: the index walk serves one chunk
  //    per warp, every other shape one chunk per block unless its spec says
  //    otherwise (the plain Bitpack decode); the warp-mapped kernels never
  //    synchronize the block, which their per-warp early returns rely on.
  REQUIRE_MSG(s3.chunks_per_block == codegen::kTBSize / 32 &&
                s3.source.find("__syncthreads") == std::string::npos,
              "the plain bitpack decode must map one chunk per warp without block barriers");
  REQUIRE_MSG(cdj::chunks_per_block(cdj::kShapeIndexConsume) == codegen::kTBSize / 32,
              "index walk must pack one chunk per warp");
  REQUIRE_MSG(cdj::chunks_per_block(cdj::kShapePlain) == 1 &&
                cdj::chunks_per_block(cdj::kShapeMaskOut) == 1 &&
                cdj::chunks_per_block(cdj::kShapeMaskConsume) == 1 &&
                cdj::chunks_per_block(cdj::kShapeDictGather) == 1 &&
                cdj::chunks_per_block(cdj::kShapeStrSplitMeta) == 1 &&
                cdj::chunks_per_block(cdj::kShapeSparseConsume) == 1,
              "only the index walk changes the block-to-chunk mapping");
  REQUIRE_MSG(k4.source.find("slot += 32") != std::string::npos &&
                k4.source.find("simpatico_bp_at32") != std::string::npos &&
                k4.source.find("__syncthreads") == std::string::npos,
              "index walk must be lane-strided over the two-word unpack without block barriers");

  // 9. The Bitpack ballot compares in the packed domain; only the int64 lane
  //    can pack more than 32 bits and so only it carries the decoded-domain
  //    path. The Delta ballot stays on the generic seam, and no other masked
  //    render carries the two-word helpers (their JIT keys must not move).
  const cdj::DecodeKernelSpec k1_32 = cdj::render(*bp, "int32_t", 8, cdj::kShapeMaskOut);
  REQUIRE_MSG(k1.source.find("(packed domain)") != std::string::npos &&
                k1.source.find("simpatico_bp_field32") != std::string::npos &&
                k1_32.source.find("(packed domain)") != std::string::npos &&
                k1_32.source.find("simpatico_bp_field32") != std::string::npos,
              "bitpack ballot must compare in the packed domain");
  REQUIRE_MSG(k1.source.find("bpbits_0 > 32") != std::string::npos &&
                k1_32.source.find("bpbits_0 > 32") == std::string::npos,
              "only the int64 ballot needs a path for widths above 32 bits");
  const auto carries_narrow_prelude = [](const cdj::DecodeKernelSpec& k) {
    return k.source.find("simpatico_bp_field32") != std::string::npos ||
           k.source.find("simpatico_bp_at32") != std::string::npos;
  };
  REQUIRE_MSG(dk1.source.find("selection mask (generic)") != std::string::npos &&
                !carries_narrow_prelude(dk1),
              "the delta ballot must stay on the generic seam without the two-word helpers");
  REQUIRE_MSG(!carries_narrow_prelude(k3) && !carries_narrow_prelude(k5) &&
                !carries_narrow_prelude(k6) && !carries_narrow_prelude(kfor) &&
                !carries_narrow_prelude(cdj::render(*bp, "int64_t", 8, cdj::kShapeSparseConsume)),
              "the two-word prelude must join only the kernels that use it");

  std::printf("PASS: render contract checks\n");
  return true;
}

bool selection_validation_checks()
{
  rmm::cuda_stream owned_stream(rmm::cuda_stream::flags::non_blocking);
  ::cuda::stream_ref const stream = owned_stream;
  auto const mr                   = rmm::mr::get_current_device_resource_ref();
  auto input                      = make_int32_table(1, 35, 91);
  // The fixture's default-stream upload must finish before the nonblocking decode stream reads it.
  ::cuda::stream_ref{cudf::get_default_stream()}.sync();
  auto compressed  = simpatico::compress_with_plan(input->view(), "input -> bitpack\n", stream, mr);
  auto const& tree = *compressed.columns[0].plan_tree;
  std::vector<std::uint32_t> words(kWordsPerChunk, 0);
  words[0] = 5;
  std::array<std::uint32_t, 2> counts{0, 2};
  std::array<std::int32_t, 2> indices{0, 2};
  rmm::device_buffer device_words(words.data(), words.size() * sizeof(words[0]), stream, mr);
  rmm::device_buffer device_counts(counts.data(), sizeof(counts), stream, mr);
  rmm::device_buffer device_indices(indices.data(), sizeof(indices), stream, mr);
  stream.sync();
  selection_mask mask{static_cast<std::uint32_t*>(device_words.data()),
                      input->num_rows(),
                      2,
                      static_cast<std::uint32_t*>(device_counts.data())};
  simpatico::decode_selection selection;
  selection.mask               = &mask;
  selection.survivor_count     = 2;
  selection.route              = sirius::codegen::decode_route::bitpack_mask;
  selection.enumerate_by_index = true;
  selection.survivor_indices =
    cudf::column_view{cudf::data_type{cudf::type_id::INT32}, 2, device_indices.data(), nullptr, 0};
  auto rejects = [&](simpatico::decode_selection const& candidate) {
    return throws<std::invalid_argument>(
      [&] { (void)simpatico::validated_selection(tree, candidate); });
  };
  REQUIRE_MSG(!rejects(selection), "valid compacted INT32 index map rejected");
  auto malformed = selection;
  malformed.survivor_indices =
    cudf::column_view{cudf::data_type{cudf::type_id::INT64}, 2, device_indices.data(), nullptr, 0};
  REQUIRE_MSG(rejects(malformed), "equal-sized compacted INT64 index map accepted");
  malformed.survivor_indices =
    cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                      2,
                      device_indices.data(),
                      static_cast<cudf::bitmask_type const*>(device_words.data()),
                      1};
  REQUIRE_MSG(rejects(malformed), "nullable compacted index map accepted");
  malformed.survivor_indices =
    cudf::column_view{cudf::data_type{cudf::type_id::INT64}, 1, device_indices.data(), nullptr, 0};
  REQUIRE_MSG(!rejects(malformed),
              "size-mismatched optional index map did not retain mask fallback");
  malformed.survivor_indices = {};
  REQUIRE_MSG(!rejects(malformed), "missing optional index map did not retain mask fallback");

  sirius::codegen::chunk_row_set rows;
  rows.chunk_ids           = static_cast<std::uint32_t const*>(device_counts.data());
  rows.block_offsets       = static_cast<std::uint32_t const*>(device_counts.data());
  rows.in_chunk_rows       = static_cast<std::uint16_t const*>(device_indices.data());
  rows.num_touched         = 1;
  rows.num_survivors       = 2;
  rows.num_rows            = std::numeric_limits<std::int64_t>::max();
  malformed                = {};
  malformed.rows           = &rows;
  malformed.route          = sirius::codegen::decode_route::bitpack_mask;
  malformed.survivor_count = rows.num_survivors;
  REQUIRE_MSG(rejects(malformed), "oversized CSR row domain accepted before valid() arithmetic");
  std::string error;
  auto rejected_rows = simpatico::decompress_column_rows(compressed, 0, rows, stream, mr, &error);
  REQUIRE_MSG(!rejected_rows && !error.empty(),
              "public CSR entry accepted an oversized row domain");
  rows.num_rows = -1;
  REQUIRE_MSG(rejects(malformed), "negative CSR row domain accepted");

  auto rejects_decode = [&](simpatico::PlanTree const& plan,
                            simpatico::decode_selection const& candidate) {
    return throws<std::invalid_argument>([&] {
      (void)simpatico::decode_one(
        simpatico::column_decode_request{
          .source = std::cref(plan), .selection = simpatico::validated_selection(plan, candidate)},
        stream,
        mr);
    });
  };
  malformed       = selection;
  malformed.route = sirius::codegen::decode_route::full;
  mask.num_rows   = input->num_rows() + 1;
  REQUIRE_MSG(rejects_decode(tree, malformed), "FULL mask domain mismatch accepted");

  auto strings = make_strings_table({"a", "bb", "ccc", "dddd"}, {}, stream);
  auto split   = simpatico::compress_with_plan(
    strings->view(),
    "input -> str_split -> offsets, chars\nstr_split.offsets -> bitpack\n",
    stream,
    mr);
  mask.num_rows   = strings->num_rows() + 1;
  malformed.route = sirius::codegen::decode_route::str_split;
  REQUIRE_MSG(rejects_decode(*split.columns[0].plan_tree, malformed),
              "str_split mask domain mismatch accepted");

  auto refuses_without_work = [&](auto&& operation) {
    if (cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) != cudaSuccess)
      throw std::runtime_error("preflight capture failed to start");
    cudaGraph_t graph = nullptr;
    bool refused      = false;
    try {
      refused = operation();
    } catch (...) {
      (void)cudaStreamEndCapture(stream.get(), &graph);
      if (graph) (void)cudaGraphDestroy(graph);
      throw;
    }
    if (cudaStreamEndCapture(stream.get(), &graph) != cudaSuccess)
      throw std::runtime_error("preflight submitted non-capturable work");
    std::size_t nodes         = 0;
    auto const node_status    = cudaGraphGetNodes(graph, nullptr, &nodes);
    auto const destroy_status = cudaGraphDestroy(graph);
    return refused && node_status == cudaSuccess && destroy_status == cudaSuccess && nodes == 0;
  };

  mask.num_rows         = strings->num_rows();
  auto expected_strings = make_strings_column({"a", "ccc"}, {}, stream);
  auto selected_strings = simpatico::decompress_column_compacted(split, 0, mask, stream, mr);
  bool const selected_equal =
    selected_strings && strings_equal(selected_strings->view(), expected_strings->view(), stream);
  // Complete test readbacks before an assertion can release nonblocking-stream owners.
  ::cuda::stream_ref{cudaStream_t{}}.sync();
  REQUIRE_MSG(selected_equal, "raw str_split chars lost selected decode support");
  auto& split_plan       = *split.columns[0].plan_tree;
  auto& split_node       = split_plan.nodes[1];
  auto const chars_index = static_cast<std::size_t>(
    std::find(split_node.output_names.begin(), split_node.output_names.end(), "chars") -
    split_node.output_names.begin());
  REQUIRE_MSG(chars_index < split_node.output_paths.size(), "str_split chars fixture missing");
  auto& chars         = split_node.channels.at(split_node.output_paths[chars_index]);
  auto const channels = chars->named_channels(stream, mr);
  REQUIRE_MSG(channels.size() == 1 && channels.front().view.type().id() == cudf::type_id::UINT8,
              "str_split chars fixture is not raw UINT8");
  chars = simpatico::bitcomp_compressor{}.compress(channels.front().view, stream, mr);
  REQUIRE_MSG(
    chars->kind() == simpatico::OpId::Bitcomp && chars->decoded_type().id() == cudf::type_id::UINT8,
    "compressed chars fixture has the wrong representation");
  REQUIRE_MSG(
    simpatico::probe_column(split_plan).compact_route == sirius::codegen::decode_route::full,
    "encoded UINT8 chars were classified as raw chars");
  REQUIRE_MSG(refuses_without_work([&] {
                return !simpatico::decompress_column_compacted(
                         split, 0, mask, stream, mr, &error) &&
                       error == "decompress_column_compacted: this plan has no compacted route";
              }),
              "compressed str_split chars did not refuse before submission");
  auto full_strings = simpatico::decompress_column_full(split, 0, stream, mr);
  bool const full_equal =
    full_strings && strings_equal(full_strings->view(), strings->view().column(0), stream);
  ::cuda::stream_ref{cudaStream_t{}}.sync();
  REQUIRE_MSG(full_equal, "compressed str_split chars full decode mismatch");

  auto missing_root = simpatico::plan_tree_from_dsl("input -> bitpack\n");
  REQUIRE_MSG(missing_root && simpatico::probe_column(*missing_root).can_produce_mask(),
              "missing-representation ballot fixture is not range-capable");
  REQUIRE_MSG(refuses_without_work([&] {
                return !simpatico::decompress_column_selection_mask(
                         *missing_root, {0, 1000}, mask.words, stream, mr, &error) &&
                       error == "decode: range ballot root has no representation";
              }),
              "missing ballot representation escaped the preflight refusal contract");
  REQUIRE_MSG(
    simpatico::decompress_column_selection_mask(tree, {0, 1000}, mask.words, stream, mr, &error) &&
      error.empty(),
    "valid ballot failed after a preflight refusal");
  std::printf("PASS: selected request boundary validation\n");
  return true;
}

// A bitpacked DECIMAL128 column decodes compacted, but the range ballot compares in int64, so the
// column must not offer to produce a mask and a direct ballot request must be refused.
bool decimal128_range_ballot_refused()
{
  rmm::cuda_stream owned_stream(rmm::cuda_stream::flags::non_blocking);
  ::cuda::stream_ref const stream = owned_stream;
  auto const mr                   = rmm::mr::get_current_device_resource_ref();
  auto input                      = make_decimal128_table(1, 3 * kChunk, 7);
  ::cuda::stream_ref{cudf::get_default_stream()}.sync();
  auto compressed  = simpatico::compress_with_plan(input->view(), "input -> bitpack\n", stream, mr);
  auto const& tree = *compressed.columns[0].plan_tree;
  auto const caps  = simpatico::probe_column(tree);
  REQUIRE_MSG(caps.compact_route == sirius::codegen::decode_route::bitpack_mask,
              "bitpacked DECIMAL128 lost its compacted route");
  REQUIRE_MSG(!caps.can_produce_mask(), "bitpacked DECIMAL128 offered an int64 range ballot");
  rmm::device_buffer words(
    static_cast<std::size_t>(selection_mask::AllocWordsFor(input->num_rows())) *
      sizeof(std::uint32_t),
    stream,
    mr);
  std::string error;
  REQUIRE_MSG(!simpatico::decompress_column_selection_mask(
                tree, {0, 50000}, static_cast<std::uint32_t*>(words.data()), stream, mr, &error) &&
                error == "decode: plan or destination cannot serve range ballot",
              "DECIMAL128 range ballot was not refused (error: %s)",
              error.c_str());
  std::printf("PASS: DECIMAL128 range ballot refused\n");
  return true;
}

// The table read back from its serialized form, through the in-memory pin path.
simpatico::compressed_table reload(simpatico::compressed_table const& ct, ::cuda::stream_ref stream)
{
  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  auto const herr =
    simpatico::build_compressed_table_header(ct, header, buffers, payload_bytes, stream);
  if (!herr.empty()) throw std::runtime_error("reload: header error: " + herr);
  std::vector<std::uint8_t> payload(payload_bytes);
  stream.sync();
  for (auto const& b : buffers) {
    if (b.size_bytes == 0 || b.device_ptr == nullptr) continue;
    if (cudaMemcpy(payload.data() + b.offset,
                   b.device_ptr,
                   static_cast<std::size_t>(b.size_bytes),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("reload: payload staging copy failed");
  }
  std::string error;
  auto out = simpatico::read_compressed_table_from_memory(
    header,
    [&payload](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
      if (cudaMemcpyAsync(dst, payload.data() + off, sz, cudaMemcpyHostToDevice, s.get()) !=
          cudaSuccess)
        throw std::runtime_error("reload: fetch copy failed");
    },
    stream,
    rmm::mr::get_current_device_resource_ref(),
    &error);
  if (!error.empty()) throw std::runtime_error("reload: read error: " + error);
  return out;
}

// Selected decode of str_split with OnPair chars: the survivors' byte ranges decode only the
// OnPair batches they reach into. Covers onpair and onpair_strings, in memory and reloaded,
// empty strings, strings longer than a batch, masks from one row to every row, and survivors
// at both ends of the column.
bool run_str_split_onpair_selected()
{
  rmm::cuda_stream owner;
  ::cuda::stream_ref stream{owner.value()};
  auto mr = rmm::mr::get_current_device_resource_ref();

  constexpr std::int64_t kRows = 40000;
  static constexpr std::array<std::string_view, 8> kWords{
    "furiously", "carefully", "regular", "deposits", "pending", "accounts", "ironic", "slyly"};
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  auto next         = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  std::vector<std::string> values(static_cast<std::size_t>(kRows));
  for (auto& value : values) {
    auto const words = next() % 64 == 0 ? 400u : static_cast<unsigned>(next() % 6);
    for (unsigned w = 0; w < words; ++w) {
      if (w) value += ' ';
      value += kWords[next() % kWords.size()];
    }
  }
  auto strings = make_strings_table(values, {}, stream);
  for (std::string const op : {"onpair", "onpair_strings"}) {
    auto in_memory = simpatico::compress_with_plan(strings->view(),
                                                   "input -> str_split -> offsets, chars\n"
                                                   "str_split.offsets -> bitpack\n"
                                                   "str_split.chars -> " +
                                                     op + "\n",
                                                   stream,
                                                   mr);
    auto reloaded  = reload(in_memory, stream);
    for (auto const* split : {&in_memory, &reloaded}) {
      char const* where = split == &in_memory ? "in memory" : "reloaded";
      REQUIRE_MSG(simpatico::probe_column(*split->columns[0].plan_tree).compact_route ==
                    sirius::codegen::decode_route::str_split,
                  "%s chars (%s) did not take the str_split selected route",
                  op.c_str(),
                  where);

      auto const nc = selection_mask::ChunksFor(kRows);
      for (std::uint64_t const one_in :
           std::initializer_list<std::uint64_t>{kRows, 1000, 20, 3, 1}) {
        std::vector<std::uint32_t> words(static_cast<std::size_t>(selection_mask::WordsFor(kRows)),
                                         0u);
        std::vector<std::string> expected;
        for (std::int64_t r = 0; r < kRows; ++r) {
          bool const keep = r == 0 || r == kRows - 1 || next() % one_in == 0;
          if (!keep) continue;
          words[static_cast<std::size_t>(r / 32)] |= 1u << (r % 32);
          expected.push_back(values[static_cast<std::size_t>(r)]);
        }
        std::vector<std::uint32_t> chunk_offsets;
        auto const survivors = host_cnt(words, nc, chunk_offsets);
        rmm::device_buffer device_words(words.data(), words.size() * sizeof(words[0]), stream, mr);
        rmm::device_buffer device_offsets(
          chunk_offsets.data(), chunk_offsets.size() * sizeof(chunk_offsets[0]), stream, mr);
        selection_mask mask{static_cast<std::uint32_t*>(device_words.data()),
                            kRows,
                            survivors,
                            static_cast<std::uint32_t*>(device_offsets.data())};
        std::string error;
        auto selected = simpatico::decompress_column_compacted(*split, 0, mask, stream, mr, &error);
        auto expected_column = make_strings_column(expected, {}, stream);
        bool const equal =
          selected && strings_equal(selected->view(), expected_column->view(), stream);
        stream.sync();
        REQUIRE_MSG(equal,
                    "%s (%s) selected decode mismatch at 1 in %llu (%lld survivors, error: %s)",
                    op.c_str(),
                    where,
                    static_cast<unsigned long long>(one_in),
                    static_cast<long long>(survivors),
                    error.c_str());
      }
    }

    // str_split widens chars past 2 GiB to UINT32 and the selected decode's destination
    // offsets are INT32, so OnPair chars of a widened type must take the full route.
    std::vector<std::uint8_t> chars;
    for (auto const& value : values)
      chars.insert(chars.end(), value.begin(), value.end());
    chars.resize((chars.size() + 3) / 4 * 4, 0);
    rmm::device_buffer device_chars(chars.data(), chars.size(), stream, mr);
    auto widened = simpatico::onpair_compressed_representation::encode(
      static_cast<std::uint8_t const*>(device_chars.data()),
      chars.size(),
      cudf::data_type{cudf::type_id::UINT32},
      static_cast<cudf::size_type>(chars.size() / 4),
      simpatico::onpair_encoder_config{},
      stream,
      mr);
    auto& plan      = *in_memory.columns[0].plan_tree;
    auto const leaf = std::find_if(
      plan.nodes.begin(), plan.nodes.end(), [&](auto const& node) { return node.op == op; });
    REQUIRE_MSG(leaf != plan.nodes.end() && leaf->rep, "%s chars leaf missing", op.c_str());
    leaf->rep = std::move(widened);
    REQUIRE_MSG(simpatico::probe_column(plan).compact_route == sirius::codegen::decode_route::full,
                "widened %s chars took the str_split selected route",
                op.c_str());
  }
  std::printf("PASS: str_split onpair selected decode\n");
  return true;
}

}  // namespace

// Widened output (out_dtype): a compacted decode of a narrow column writes its survivors straight
// in a wider element type, which is how a scan restores a narrow pinned carrier (e.g. DECIMAL32
// stored as int32 restored to DECIMAL64) without a separate cast. Checks the render contract
// (entry symbol, declared `out` type, rejected requests) and that the mask walk and the index walk
// write the same values as decoding at the narrow width and widening on the host.
bool run_widened_output(int arch)
{
  using Narrow = std::int32_t;
  using Wide   = std::int64_t;
  auto bp      = jit::FusedTree::make(OpKind::Bitpack);

  const cdj::DecodeKernelSpec narrow = cdj::render(*bp, "int32_t", 8, cdj::kShapeMaskConsume);
  const cdj::DecodeKernelSpec wide =
    cdj::render(*bp, "int32_t", 8, cdj::kShapeMaskConsume, "int64_t");
  REQUIRE_MSG(wide.entry_symbol == narrow.entry_symbol + "_to_int64_t",
              "widened entry symbol wrong: %s",
              wide.entry_symbol.c_str());
  REQUIRE_MSG(wide.source.find("int64_t* __restrict__ out") != std::string::npos &&
                narrow.source.find("int32_t* __restrict__ out") != std::string::npos,
              "widened render does not declare `out` as int64_t");
  REQUIRE_MSG(wide.buffers.size() == narrow.buffers.size() && wide.trailing == narrow.trailing,
              "widening changed the kernel's input channels or trailing parameters");
  auto rejects = [&](const std::string& element, cdj::DecodeShape shape, const std::string& out) {
    try {
      (void)cdj::render(*bp, element, 8, shape, out);
    } catch (const cdj::RenderError&) {
      return true;
    }
    return false;
  };
  REQUIRE_MSG(rejects("int64_t", cdj::kShapeMaskConsume, "int32_t"),
              "narrowing out_dtype accepted");
  REQUIRE_MSG(rejects("int32_t", cdj::kShapeMaskConsume, "int32_t"),
              "same-width out_dtype accepted");
  REQUIRE_MSG(rejects("int32_t", cdj::kShapeMaskOut, "int64_t"),
              "out_dtype accepted for a consumer that writes no column");

  // GPU roundtrip: negative values prove the store sign-extends.
  const std::int64_t n  = 5 * kChunk + 700;
  const std::int64_t nc = codegen::num_chunks_for(n);
  const ::cuda::stream_ref stream{cudaStream_t{}};
  const std::vector<Narrow> data = gen_data<Narrow>(n, -40'000, 90'000);
  const range_predicate pred{-20'000, 30'000};
  GpuEncoded enc = codegen_test::gpu_encode_tree<Narrow>(*bp, "int32_t", data.data(), n, arch);
  if (!compact_packed_on_host(enc, nc)) return false;

  const std::vector<std::uint32_t> mask_ref = host_mask(data, nc, pred);
  const std::size_t nwords                  = static_cast<std::size_t>(nc) * kWordsPerChunk;
  CUdeviceptr d_mask                        = enc.upload_bytes(mask_ref.data(), nwords * 4);
  std::vector<std::uint32_t> chunk_offsets(static_cast<std::size_t>(nc) + 1, 0u);
  std::uint32_t survivors = 0;
  for (std::int64_t chunk_idx = 0; chunk_idx < nc; ++chunk_idx) {
    chunk_offsets[static_cast<std::size_t>(chunk_idx)] = survivors;
    for (int word_idx = 0; word_idx < kWordsPerChunk; ++word_idx)
      survivors += static_cast<std::uint32_t>(__builtin_popcount(
        mask_ref[static_cast<std::size_t>(chunk_idx) * kWordsPerChunk + word_idx]));
  }
  chunk_offsets[static_cast<std::size_t>(nc)] = survivors;
  REQUIRE_MSG(survivors > 0, "internal: widened test selects nothing");

  selection_mask sm;
  sm.words         = reinterpret_cast<std::uint32_t*>(d_mask);
  sm.num_rows      = n;
  sm.chunk_offsets = reinterpret_cast<std::uint32_t*>(
    enc.upload_bytes(chunk_offsets.data(), chunk_offsets.size() * 4));
  sm.survivor_count = survivors;

  std::vector<Wide> expect;
  std::vector<std::int32_t> row_indices;
  for (std::int64_t row_idx = 0; row_idx < n; ++row_idx) {
    const Narrow value = data[static_cast<std::size_t>(row_idx)];
    if (value >= pred.lo && value <= pred.hi) {
      expect.push_back(static_cast<Wide>(value));
      row_indices.push_back(static_cast<std::int32_t>(row_idx));
    }
  }
  CUdeviceptr d_idx =
    enc.upload_bytes(row_indices.data(), row_indices.size() * sizeof(std::int32_t));

  const simpatico::row_enumeration walks[] = {
    simpatico::row_enumeration{},
    simpatico::row_enumeration{reinterpret_cast<const std::int32_t*>(d_idx), nullptr}};
  const char* walk_names[] = {"mask walk", "index walk"};
  for (int walk_idx = 0; walk_idx < 2; ++walk_idx) {
    CUdeviceptr d_out = enc.alloc(static_cast<std::size_t>(survivors) * sizeof(Wide));
    // 0xAB in every byte: a kernel that wrote only the low 32 bits would leave the high half set.
    cudaMemset(reinterpret_cast<void*>(d_out), 0xAB, survivors * sizeof(Wide));
    REQUIRE_MSG(completed_widened_decode(stream,
                                         "int64_t",
                                         *bp,
                                         enc.buffers,
                                         "int32_t",
                                         n,
                                         sm,
                                         walks[walk_idx],
                                         reinterpret_cast<void*>(d_out)),
                "[widened/%s] compacted launch failed",
                walk_names[walk_idx]);
    std::vector<Wide> got(survivors);
    cudaMemcpy(got.data(),
               reinterpret_cast<const void*>(d_out),
               got.size() * sizeof(Wide),
               cudaMemcpyDeviceToHost);
    REQUIRE_MSG(got == expect,
                "[widened/%s] int64 output != narrow decode widened on the host (%u survivors)",
                walk_names[walk_idx],
                survivors);
  }
  std::printf(
    "PASS: widened int32->int64 (survivors=%u of %lld)\n", survivors, static_cast<long long>(n));
  return true;
}

int main()
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    std::printf("SKIP: no CUDA device\n");
    return 0;
  }
  if (cudaSetDevice(0) != cudaSuccess) {
    std::fprintf(stderr, "FAIL: cudaSetDevice(0) failed\n");
    return 1;
  }
  const int arch = jit::arch_cc_for_current_device();

  try {
    render_checks();
    selection_validation_checks();
    decimal128_range_ballot_refused();
    // int32 date-like domain; int64 with a base above INT32_MAX so the widened
    // int64 compare path is exercised on genuinely 64-bit decoded values.
    run_roundtrip<std::int32_t>("int32_t", 8035, 2526, arch);
    run_roundtrip<std::int64_t>("int64_t", 3'000'000'000LL, 5052, arch);
    // Every value a multiple of `step`, so bitpack folds a per-chunk divisor and each
    // variant must apply it; the mid bounds are not multiples, so rounding is exercised.
    run_roundtrip<std::int32_t>("int32_t", 803'500, 2526, arch, 100);
    run_roundtrip<std::int64_t>("int64_t", -3'000'000'000LL, 5052, arch, 1000);
    run_roundtrip<std::int64_t>("int64_t", -3'000'000'000LL, 5052, arch, 100'000);
    // Offset bases: no value is a multiple of the step, only every difference is.
    run_roundtrip<std::int32_t>("int32_t", 803'507, 2526, arch, 100);
    run_roundtrip<std::int64_t>("int64_t", -3'000'000'007LL, 5052, arch, 1000);
    // The ballot at open-ended / lane-typed bounds: engine lanes (int16 dates,
    // int32 decimals), negative minima, the full 32-bit int32 width, a 40-bit
    // int64 chunk and an int64 minimum next to INT64_MIN.
    run_ballot_edges<std::int8_t>("int8_t", "int8/7b/neg-min", -64, 120, arch);
    run_ballot_edges<std::int16_t>("int16_t", "int16/12b", 8035, 2526, arch);
    run_ballot_edges<std::int16_t>("int16_t", "int16/12b/neg-min", -3000, 4000, arch);
    run_ballot_edges<std::int32_t>("int32_t", "int32/13b", 8035, 4885, arch);
    run_ballot_edges<std::int32_t>(
      "int32_t", "int32/32b", std::numeric_limits<std::int32_t>::min(), (1LL << 32) - 1, arch);
    run_ballot_edges<std::int32_t>("int32_t", "int32/24b/neg-min", -5'000'000, 1LL << 24, arch);
    run_ballot_edges<std::int64_t>("int64_t", "int64/40b", 8035, 1LL << 40, arch);
    run_ballot_edges<std::int64_t>("int64_t",
                                   "int64/13b/INT64_MIN+5",
                                   std::numeric_limits<std::int64_t>::min() + 5,
                                   1LL << 13,
                                   arch);
    run_ballot_divisor_edges(arch);
    // The index walk from 0.1% to 50% selectivity on 38 chunks (not a multiple of the chunks a
    // block serves), then the full-width int32 unpack and the int64 wide select at one selectivity.
    const auto index_walk_selectivities = {10u, 180u, 1400u, 5000u};
    run_index_walk_selectivities<std::int16_t>(
      "int16_t", "int16/12b", 8035, 2526, index_walk_selectivities, arch);
    run_index_walk_selectivities<std::int32_t>(
      "int32_t", "int32/12b", 8035, 2526, index_walk_selectivities, arch);
    run_index_walk_selectivities<std::int64_t>(
      "int64_t", "int64/12b", 8035, 2526, index_walk_selectivities, arch);
    run_index_walk_selectivities<std::int32_t>("int32_t",
                                               "int32/32b",
                                               std::numeric_limits<std::int32_t>::min(),
                                               (1LL << 32) - 1,
                                               {180u},
                                               arch);
    run_index_walk_selectivities<std::int64_t>(
      "int64_t", "int64/40b", 8035, 1LL << 40, {180u}, arch);
    // DECIMAL128 storage: a narrow chunk and one wider than 32 bits, which needs the full-width
    // unpack rather than the 32-bit one.
    run_index_walk_selectivities<__int128>("__int128", "int128/12b", 8035, 2526, {180u}, arch);
    run_index_walk_selectivities<__int128>("__int128", "int128/40b", 8035, 1LL << 40, {180u}, arch);
    // The delta mask walk and the dictionary gather.
    run_delta_masked<std::int64_t>("int64_t", arch);
    run_delta_masked<std::int32_t>("int32_t", arch);
    run_dict_gather(/*key_width=*/1, arch);
    run_dict_gather(/*key_width=*/4, arch);  // constant-width generality
    // The str_split gather (shallow and deep offsets chains).
    run_str_split_masked(/*deep=*/false, arch);
    run_str_split_masked(/*deep=*/true, arch);
    run_str_split_onpair_selected();
    // Compacted decode straight into a wider element type (restoring a narrow carrier).
    run_widened_output(arch);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unhandled exception: %s\n", e.what());
    return 1;
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("ALL PASS\n");
  return 0;
}
