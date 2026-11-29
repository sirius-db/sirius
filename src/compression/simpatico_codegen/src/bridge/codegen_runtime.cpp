// SPDX-License-Identifier: Apache-2.0
//
// JIT backend for the fused codegen compress/decompress path. Decode entry
// points are called from plan/decompress.cpp; the encode entry point
// (encode_fused_subtree) from plan/compress.cpp.
//
// Decode pipeline: decompress.cpp builds the runtime jit::FusedTree and a
// jit::LabeledBuffers of the real device buffers from the stored reps, keyed by
// buffer_key(node_id, field). launch_decode_fused_tree then:
//   1. synthesize_decode_transients adds decode-only buffers the encoder does
//      not store: Bitpack's bp_offsets cumsum (CUB ExclusiveSum + 1-thread tail
//      patch, see offsets_cumsum.cu). RLE scratch bindings are size-only placeholders.
//   2. KernelCache::get_or_compile_plain resolves shape -> CUkernel (keyed
//      on a hash of the rendered CUDA source, so a shape hits the cache
//      across compress and decompress). First touch pays the nvrtc compile;
//      warm hits are cheap. CUfunction is derived per-device at launch time.
//   3. cuLaunchKernel binds the labeled buffers as flat per-field device
//      pointers in the kernel's parameter order, runs over the rendered
//      __global__ kernel. Scratch is released on the decode frame's stream
//      once the launch is queued; the frame keeps loaded kernels until its
//      session proves completion.
//
// Restrictions: int32/int64 dtypes; fused leaf kinds bitpack/delta/rle/for/
// zigzag (+ the synthesized raw passthrough).
// Other kinds fall through (caller routes to the legacy operator path).
// Every stored bitpack rep is dense (compact_bitpack_packed runs before
// publish), so decode always uses the Compact gather over bp_offsets.
// Decode failures propagate to the owning session without changing exception types.

#include "codegen/decode/jit/renderer.hpp"
#include "codegen/decode/masked_launch.hpp"
#include "codegen/encode/jit/renderer.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/jit/kernel_cache.hpp"
#include "codegen/jit/nvrtc_compiler.hpp"
#include "codegen/selection/decompression_pushdown_policy.hpp"
#include "codegen/selection/selection.hpp"
#include "codegen/util/cuda_check.hpp"
#include "decode/decode_session.hpp"
#include "util/host_observation.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Heavyweight C++ types pulled in only by the encode bridge (rep
// construction, plan-DSL walk, rmm device buffers).  Keeping these
// includes here avoids re-parsing them for the decode-only TUs that
// already compile fine without them.
#include "api/compressed_table_io.hpp"
#include "codegen/bridge/fused_tree_build.hpp"
#include "codegen/bridge/meld_backend.hpp"
#include "codegen/codegen_bridge.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/plan_tree.hpp"
#include "codegen/plan/representation.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream>

namespace cc  = codegen;
namespace cje = codegen::encode::jit;
namespace cdj = codegen::decode::jit;
namespace jit = codegen::jit;
namespace enc = codegen::encode;

// Device-side cumsum entry points implemented in ``offsets_cumsum.cu``
// (both the Bitpack handle build and the Rle encode finalise scans). Plain
// C linkage so this TU doesn't need thrust/cub/nvcc — the bridge dispatches.
extern "C" {
int simpatico_compute_bp_offsets_scan(const void* d_chunk_count_v,
                                      const void* d_chunk_bits_v,
                                      std::int32_t num_chunks,
                                      void* d_bp_offsets_v,
                                      void* d_temp_storage,
                                      std::size_t* d_temp_storage_bytes_inout,
                                      void* stream_v);
int simpatico_compute_bp_offsets_tail(const void* d_chunk_count_v,
                                      const void* d_chunk_bits_v,
                                      std::int32_t num_chunks,
                                      void* d_bp_offsets_v,
                                      void* stream_v);
int simpatico_compute_rle_offsets_inclusive_scan(void* d_rle_offsets_v,
                                                 std::int32_t length,
                                                 void* d_temp_storage,
                                                 std::size_t* d_temp_storage_bytes_inout,
                                                 void* stream_v);
int simpatico_compact_raw_values(const void* d_padded_v,
                                 void* d_compact_v,
                                 const void* d_offsets_v,
                                 std::int32_t num_chunks,
                                 std::int32_t chunk_size,
                                 std::int32_t elem_size,
                                 void* stream_v);
int simpatico_first_mismatch(void const* a,
                             void const* b,
                             std::size_t rows,
                             std::size_t row_bytes,
                             void* first,
                             void* stream_v);
}

#define SIMPATICO_CUDA_CHECK(call, ret, ...)                     \
  do {                                                           \
    if (cudaError_t _cerr = (call); _cerr != cudaSuccess) {      \
      std::fprintf(stderr, "simpatico::codegen: " __VA_ARGS__);  \
      std::fprintf(stderr, ": %s\n", cudaGetErrorString(_cerr)); \
      return (ret);                                              \
    }                                                            \
  } while (0)

namespace {

// Raise the kernel's dynamic shared-memory limit when its static plus dynamic use exceeds the
// default 48 KiB.
void raise_shared_memory_limit(CUfunction function, int dynamic_bytes)
{
  int static_bytes = 0;
  simpatico::throw_if_cu_error(
    cuFuncGetAttribute(&static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function),
    "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
  if (static_bytes + dynamic_bytes <= 48 * 1024) return;
  simpatico::throw_if_cu_error(
    cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic_bytes),
    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
}

// Fill ``d_bp_off`` (int32[num_chunks+1]) with the exclusive-prefix scan of the
// per-chunk live-word counts (derived from chunk_bits × chunk_count) plus the
// [num_chunks] total sentinel, so bp_offsets[c+1]-bp_offsets[c] == live_words[c].
// ``alloc_scratch(bytes)`` supplies CUB temp storage that must stay live until
// this returns (the caller owns it). Shared by the encode-side compaction and
// the decode-side transient synthesis. Returns 0 on success, else the failing
// cuda/rc code.
int compute_bp_offsets(const void* cc_p,
                       const void* cb_p,
                       std::int32_t num_chunks,
                       void* d_bp_off,
                       const std::function<void*(std::size_t)>& alloc_scratch,
                       void* stream_v)
{
  std::size_t scratch_bytes = 0;
  if (int rc = simpatico_compute_bp_offsets_scan(
        cc_p, cb_p, num_chunks, d_bp_off, /*d_temp_storage=*/nullptr, &scratch_bytes, stream_v);
      rc != 0) {
    return rc;
  }
  void* d_scratch = scratch_bytes > 0 ? alloc_scratch(scratch_bytes) : nullptr;
  if (int rc = simpatico_compute_bp_offsets_scan(
        cc_p, cb_p, num_chunks, d_bp_off, d_scratch, &scratch_bytes, stream_v);
      rc != 0) {
    return rc;
  }
  return simpatico_compute_bp_offsets_tail(cc_p, cb_p, num_chunks, d_bp_off, stream_v);
}

// Optionally dump the rendered source to the path named by the `dump_env` variable, then compile it
// or take it from the kernel cache. Compilation failures propagate as jit::CompileError.
std::shared_ptr<jit::CompiledKernel const> compile_rendered(const std::string& source,
                                                            const std::string& entry_symbol,
                                                            const char* dump_env)
{
  if (const char* dump = std::getenv(dump_env)) {
    if (FILE* fp = std::fopen(dump, "w")) {
      std::fwrite(source.data(), 1, source.size(), fp);
      std::fclose(fp);
    }
  }
  jit::CompileOptions opts;
  opts.arch_cc = jit::arch_cc_for_current_device();
  auto kernel  = jit::KernelCache::instance().get_or_compile_plain(source, entry_symbol, opts);
  if (!kernel || !kernel->kern)
    throw std::runtime_error("simpatico::codegen: null compiled kernel");
  return kernel;
}

// CUDA consumes the argument values during this call. The frame keeps the loaded module until the
// session completes. The device buffers the arguments point to are either borrowed through session
// completion or released on the frame's stream after this launch is queued.
void launch_decode_kernel(cdj::DecodeKernelSpec const& spec,
                          void** args,
                          unsigned grid,
                          simpatico::decode_frame& frame)
{
  auto kernel = compile_rendered(spec.source, spec.entry_symbol, "CODEGEN_JIT_DUMP_DECODE_SOURCE");
  frame.keep_kernel(kernel);
  auto function = kernel->func_for_current_device();
  raise_shared_memory_limit(function, static_cast<int>(spec.shared_bytes));
  simpatico::throw_if_cu_error(cuLaunchKernel(function,
                                              grid,
                                              1,
                                              1,
                                              static_cast<unsigned>(spec.block_x),
                                              1,
                                              1,
                                              static_cast<unsigned>(spec.shared_bytes),
                                              reinterpret_cast<CUstream>(frame.stream().get()),
                                              args,
                                              nullptr),
                               "simpatico decode: cuLaunchKernel");
}

// Zeroed uint32 words after every dense bitpack `packed` buffer. simpatico_bitunpack_one loads
// three consecutive words (w0/w1/w2) and its 128-bit counterpart five (a 128-bit value at an
// arbitrary bit offset spans ceil((128+31)/32) = 5 words), so five keep the last element's
// gather in-bounds for either. They travel as part of the stored payload, so num_rows already
// accounts for them; sizing them unconditionally costs 20 bytes per bitpack buffer and keeps
// one layout for every width.
constexpr std::size_t kBitpackGuardWords = 5;

}  // namespace

namespace simpatico {
namespace {

// ---------------------------------------------------------------------------
// compact_bitpack_packed — densify a fused-encode ``packed`` OverAllocate
// buffer into a tight Compact UINT32 column.
//
// The fused encode kernel (renderer.cpp::emit_bitpack) emits ``packed`` in
// slot-strided OverAllocate layout: chunk c's live data sits at
// ``packed[c*stride_words .. +live_words[c])`` with the tail zeroed. That is
// correct and fast for the decoder (per-chunk stride reads) but wrong for
// anything that transit-emits dense bytes (file write, tail-codec input). The
// only caller is the bitpack branch of the encode bridge below, right after it
// builds the OverAllocate columns. It reuses the exact machinery
// ``synthesize_decode_transients`` runs for every bitpack column on decode:
//   1. Derive per-chunk offsets from chunk_bits x chunk_count via
//      simpatico_compute_bp_offsets_scan + _tail — an exclusive scan of the
//      live-word counts plus the [num_chunks] sentinel, so
//      bp_offsets[c+1] - bp_offsets[c] == live_words[c].
//   2. Gather the live words into a tight dense buffer with the shared
//      simpatico_compact_raw_values strided gather (elem_size = 4 = uint32
//      words), which reads each chunk's run length from consecutive offsets.
//
// Stream-ordered: the transient bp_offsets + CUB scratch are enqueued on the
// caller's stream and RAII-freed on it; the caller syncs before reading the
// dense bytes from another stream. ``live_packed_bytes`` is the precomputed
// tight byte count (always a multiple of 4). The bp_offsets go to
// ``word_offsets_out`` (left empty when nothing is live) for the rep to keep.
// ---------------------------------------------------------------------------
std::unique_ptr<cudf::column> compact_bitpack_packed(cudf::column const& chunk_count,
                                                     cudf::column const& chunk_bits,
                                                     cudf::column const& packed_overalloc,
                                                     std::int32_t stride_words,
                                                     std::int64_t live_packed_bytes,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr,
                                                     rmm::device_buffer& word_offsets_out)
{
  auto check_rc = [](int rc, const char* what) {
    if (rc != 0)
      throw std::runtime_error(std::string("compact_bitpack_packed: ") + what +
                               " failed (rc=" + std::to_string(rc) + ")");
  };

  const std::size_t live = static_cast<std::size_t>(live_packed_bytes);

  const std::size_t guard_bytes = kBitpackGuardWords * sizeof(std::uint32_t);

  rmm::device_buffer dense(live + guard_bytes, stream, mr);
  if (live > 0) {
    const cudf::size_type num_chunks = chunk_count.size();
    const void* cc_p                 = chunk_count.view().head<void>();
    const void* cb_p                 = chunk_bits.view().head<void>();

    // Per-chunk destination offsets: exclusive scan of the live-word counts
    // derived from chunk_bits x chunk_count, plus the [num_chunks] sentinel —
    // the same derivation synthesize_decode_transients runs on decode, so
    // bp_offsets[c+1] - bp_offsets[c] == live_words[c]. The scan reads its input
    // through a fused transform iterator, so no live_words array is materialised
    // and there is no CUB raw-input over-read to pad against.
    rmm::device_buffer bp_offsets_buf(
      (static_cast<std::size_t>(num_chunks) + 1) * sizeof(std::int32_t), stream, mr);
    void* d_bp_off = bp_offsets_buf.data();

    // CUB scratch is kept alive here (freed async on ``stream`` at scope exit),
    // outliving the scan the shared helper enqueues.
    rmm::device_buffer scratch_buf;
    check_rc(compute_bp_offsets(
               cc_p,
               cb_p,
               static_cast<std::int32_t>(num_chunks),
               d_bp_off,
               [&](std::size_t bytes) {
                 scratch_buf = rmm::device_buffer(bytes, stream, mr);
                 return scratch_buf.data();
               },
               stream.get()),
             "bp_offsets");

    // Strided gather: copy live_words[c] = bp_offsets[c+1] - bp_offsets[c]
    // uint32 words from packed[c*stride_words ..] to dense[bp_offsets[c] ..].
    // The same shared gather the RLE raw-values path uses, with elem_size = 4
    // (uint32 words) and chunk_size = stride_words.
    check_rc(simpatico_compact_raw_values(packed_overalloc.view().head<void>(),
                                          dense.data(),
                                          d_bp_off,
                                          static_cast<std::int32_t>(num_chunks),
                                          stride_words,
                                          static_cast<std::int32_t>(sizeof(std::uint32_t)),
                                          stream.get()),
             "compact gather");
    word_offsets_out = std::move(bp_offsets_buf);
  }

  // Zero the guard words so the decode over-read returns deterministic
  // (masked-out) zeros rather than uninitialised memory.
  cudaMemsetAsync(static_cast<std::uint8_t*>(dense.data()) + live, 0, guard_bytes, stream.get());

  // packed is uint32 words; UINT32 (size = words) keeps a >2GB dense buffer
  // under cudf's 2^31-element cap.  The column size includes the guard words
  // so they travel through serialisation/deserialisation without any special
  // extra allocation at the read site.  `live` is always a multiple of 4.
  return std::make_unique<cudf::column>(
    cudf::data_type(cudf::type_id::UINT32),
    static_cast<cudf::size_type>(live / 4 + kBitpackGuardWords),
    std::move(dense),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
    0);
}

}  // namespace

std::vector<std::size_t> keep_bitpack_word_offsets(compressed_table& table,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  std::vector<std::size_t> kept(table.columns.size(), 0);
  for (std::size_t c = 0; c < table.columns.size(); ++c) {
    auto& column = table.columns[c];
    if (!column.plan_tree) continue;
    for (auto& node : column.plan_tree->nodes) {
      auto* rep = dynamic_cast<codegen_fused_representation*>(node.rep.get());
      if (rep == nullptr || node.op != "bitpack" || rep->word_offsets.size() != 0) continue;
      // A tail-routed chunk_count or chunk_bits exists only while a decode runs, so this node is
      // skipped and each decode of the re-read table scans for its offsets (the encoder's own
      // table keeps them either way).
      bool const routed =
        std::any_of(node.children.begin(), node.children.end(), [](auto const& e) {
          return e.channel == "chunk_count" || e.channel == "chunk_bits";
        });
      if (routed) continue;
      cudf::column_view count, bits;
      for (auto const& channel : rep->named_channels(stream)) {
        if (channel.name == "chunk_count") count = channel.view;
        if (channel.name == "chunk_bits") bits = channel.view;
      }
      if (count.size() == 0 || bits.size() < count.size()) continue;
      rmm::device_buffer offsets(
        (static_cast<std::size_t>(count.size()) + 1) * sizeof(std::int32_t), stream, mr);
      rmm::device_buffer scratch;
      auto const rc = compute_bp_offsets(
        count.head<void>(),
        bits.head<void>(),
        count.size(),
        offsets.data(),
        [&](std::size_t bytes) {
          scratch = rmm::device_buffer(bytes, stream, mr);
          return scratch.data();
        },
        stream.get());
      if (rc != 0) {
        throw std::runtime_error(
          "keep_bitpack_word_offsets: offsets scan failed (rc=" + std::to_string(rc) + ")");
      }
      kept[c] += offsets.size();
      rep->word_offsets = std::move(offsets);
    }
  }
  return kept;
}

}  // namespace simpatico

namespace {

constexpr int kChunkSize = cc::kChunkSize;  // 1024

/// Bitpack's chunk_min dtype: the lane's integer type at @p width bytes, which is
/// also what a float column's chunk_min uses.
cudf::data_type bitpack_chunk_min_type(std::size_t width)
{
  switch (width) {
    case 1: return cudf::data_type(cudf::type_id::UINT8);
    case 2: return cudf::data_type(cudf::type_id::INT16);
    case 4: return cudf::data_type(cudf::type_id::INT32);
    case 8: return cudf::data_type(cudf::type_id::INT64);
    case 16: return cudf::data_type(cudf::type_id::DECIMAL128, 0);
    default: return cudf::data_type(cudf::type_id::INT32);
  }
}

// DFS-preorder traversal with lex-sorted children — matches
// ``jit::assign_ids`` so the node visit order assigns ids in the
// same way ``build_root`` consumes them.
void dfs_nodes(const jit::FusedTree& node, std::vector<const jit::FusedTree*>& out)
{
  out.push_back(&node);
  for (auto const& [_unused, child] : node.children) {
    dfs_nodes(*child, out);
  }
}

// ---------------------------------------------------------------------------
// synthesize_decode_transients: computes the decode-only buffers (which the encoder never stores)
// into `out`, reading the already-bound real buffers from `persisted` (both keyed by DFS-preorder
// node_id). Used by the structural PlanTree decode binder (bind_fused_subtree in
// plan/decompress.cpp):
//   * Bitpack bp_offsets: the rep's encoder-computed copy when the binder supplies it as
//       `kept_bp_offsets`, else the exclusive cumsum of n_words[c] via CUB (device-side
//       scan + 1-thread tail patch), reading chunk_count/chunk_bits.
//   * Rle scatter-scan-gather transients (rle_scratch / rle_run_values):
//       registered as null placeholders (length only) — the rendered RLE decode
//       kernel sizes its grid from them but does not read their contents.
// ---------------------------------------------------------------------------
void synthesize_decode_transients(const jit::FusedTree& tree,
                                  std::size_t element_size,
                                  const std::function<CUdeviceptr(std::size_t)>& alloc,
                                  void* stream_v,
                                  jit::LabeledBuffers const& persisted,
                                  jit::LabeledBuffers& out)
{
  std::vector<const jit::FusedTree*> nodes;
  dfs_nodes(tree, nodes);

  for (std::int32_t node_id = 0; node_id < static_cast<std::int32_t>(nodes.size()); ++node_id) {
    const auto& node = *nodes[node_id];
    if (node.op == cc::OpKind::Bitpack) {
      if (auto kept = persisted.find(jit::buffer_key(node_id, "kept_bp_offsets"));
          kept != persisted.end()) {
        out[jit::buffer_key(node_id, "bp_offsets")] = kept->second;
        continue;
      }
      auto cc_it = persisted.find(jit::buffer_key(node_id, "chunk_count"));
      auto cb_it = persisted.find(jit::buffer_key(node_id, "chunk_bits"));
      if (cc_it == persisted.end() || cb_it == persisted.end()) {
        throw std::invalid_argument("simpatico decode: Bitpack node " + std::to_string(node_id) +
                                    " missing chunk_count/chunk_bits");
      }
      if (cc_it->second.length >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
          cb_it->second.length < cc_it->second.length) {
        throw std::invalid_argument("simpatico decode: inconsistent Bitpack metadata lengths");
      }
      const std::int64_t num_chunks = static_cast<std::int64_t>(cc_it->second.length);
      // Every bitpack rep is dense, so decode uses the Compact gather:
      // synthesize the per-chunk ``bp_offsets`` on-device via a CUB scan of
      // chunk_bits × chunk_count.
      {
        const void* cc_p = cc_it->second.ptr;
        const void* cb_p = cb_it->second.ptr;
        const std::size_t bp_off_bytes =
          (static_cast<std::size_t>(num_chunks) + 1) * sizeof(std::int32_t);
        CUdeviceptr d_bp_off = alloc(bp_off_bytes);

        // Transients (bp_offsets + CUB scratch) both come from the caller's
        // ``alloc`` pool, so the shared helper's scratch outlives the scan.
        if (int rc = compute_bp_offsets(
              cc_p,
              cb_p,
              static_cast<std::int32_t>(num_chunks),
              reinterpret_cast<void*>(d_bp_off),
              [&](std::size_t bytes) { return reinterpret_cast<void*>(alloc(bytes)); },
              stream_v);
            rc != 0) {
          throw std::runtime_error(
            "simpatico decode: compute_bp_offsets failed (cudaError=" + std::to_string(rc) + ")");
        }
        out[jit::buffer_key(node_id, "bp_offsets")] = {reinterpret_cast<const void*>(d_bp_off),
                                                       static_cast<std::size_t>(num_chunks) + 1,
                                                       sizeof(std::int32_t)};
      }
    } else if (node.op == cc::OpKind::Rle) {
      auto ro_it = persisted.find(jit::buffer_key(node_id, "rle_runs_offsets"));
      if (ro_it == persisted.end()) {
        throw std::invalid_argument("simpatico decode: Rle node " + std::to_string(node_id) +
                                    " missing rle_runs_offsets");
      }
      const std::int64_t ro_l           = static_cast<std::int64_t>(ro_it->second.length);
      const std::int64_t rle_num_chunks = ro_l > 0 ? ro_l - 1 : 0;
      const std::size_t scratch_len     = static_cast<std::size_t>(rle_num_chunks) * kChunkSize;
      out[jit::buffer_key(node_id, "rle_scratch")] = {
        /*ptr=*/nullptr, scratch_len, sizeof(std::int32_t)};
      out[jit::buffer_key(node_id, "rle_run_values")] = {
        /*ptr=*/nullptr, scratch_len, element_size};
    }
  }
}

const char* dtype_to_cxx(const char* dtype)
{
  if (!dtype) return nullptr;
  std::string s(dtype);
  if (s == "int32" || s == "int32_t") return "int32_t";
  if (s == "int64" || s == "int64_t") return "int64_t";
  // Float types are processed as same-width integers; the output column retains
  // the original float type_id so cudf reinterprets the bits correctly.
  if (s == "float32") return "int32_t";
  if (s == "float64") return "int64_t";
  // Byte types (string sub-channels: chars, keys_chars) map to the
  // SIGNED int8_t: zigzag's shift = elem_size*8-1 relies on sign-extension.
  // The output column retains the original UINT8 type_id.
  if (s == "uint8" || s == "uint8_t" || s == "int8" || s == "int8_t") return "int8_t";
  // 16-bit signed/unsigned both process as int16_t; zigzag's shift = 15 relies
  // on sign-extension, and the output column keeps the original UINT16 type_id.
  if (s == "int16" || s == "int16_t" || s == "uint16" || s == "uint16_t") return "int16_t";
  // Unsigned 32/64-bit process as their same-width signed integer (bit-level
  // codecs roundtrip either way); the output column keeps the original UINT type.
  if (s == "uint32" || s == "uint32_t") return "int32_t";
  if (s == "uint64" || s == "uint64_t") return "int64_t";
  // DECIMAL128 storage. NVRTC needs --device-int128 (see nvrtc_compiler.cpp);
  // the ops are emulated, so this is for reach, not speed.
  if (s == "int128" || s == "__int128") return "__int128";
  return nullptr;
}

// Trailing kernel arguments for the row-selecting decode variants
// (mask_out / mask_consume).  Defaults = plain decode, no extras.
// Predicate constants / mask pointers are kernel PARAMETERS so one NVRTC
// compile per (shape, dtype, variant) covers every literal.
struct VariantLaunchArgs {
  cdj::DecodeShape shape    = cdj::kShapePlain;
  std::int64_t pred_lo      = 0;  // mask_out: inclusive range, decoded int domain
  std::int64_t pred_hi      = 0;
  CUdeviceptr sel_mask      = 0;  // mask_consume/mask_dict_gather: selection-mask words (input)
  CUdeviceptr chunk_offsets = 0;  // mask_consume/mask_dict_gather: per-chunk survivor bases
  CUdeviceptr keys_chars    = 0;  // mask_dict_gather: constant-width key pool chars
  std::int32_t key_width    = 0;  // mask_dict_gather: bytes per key
  CUdeviceptr row_indices   = 0;  // index_consume: ascending global int32 row ids
  CUdeviceptr chunk_ids     = 0;  // chunk_csr: the chunk each block serves
  CUdeviceptr block_offsets = 0;  // chunk_csr: per-block output bases
  CUdeviceptr in_chunk_rows = 0;  // chunk_csr: uint16 positions within the chunk
  // Blocks to launch. 0 = the renderer's dense grid (see cdj::chunks_per_block); chunk_csr sets it
  // to the TOUCHED chunk count, which is the whole point of that enumerator. The per-chunk metadata
  // bounds check still uses the batch's full chunk count, since a listed chunk may be any of them.
  std::int32_t grid_blocks = 0;
  CUdeviceptr len_out      = 0;        // str_split_meta: per-survivor byte lengths (output)
  const char* out_dtype    = nullptr;  // write_column: wider output element type (see render)
};

// Per-variant launch preconditions, checked in ONE place with ONE diagnostic.
//
// Each entry says which VariantLaunchArgs slots must be populated and whether
// the variant's compare is integer-domain only.  Previously every public
// launcher hand-wrote its own null checks and its own fprintf listing its own
// fields; the differences between them were exactly this table.
struct VariantContract {
  bool sel_mask      = false;
  bool chunk_offsets = false;
  bool row_indices   = false;
  bool row_set       = false;  // chunk_ids + block_offsets + in_chunk_rows
  bool keys_chars    = false;  // implies key_width >= 1
  bool len_out       = false;
  bool out           = false;  // the (out, n) slot must be non-null
  // Floats decode as bit-reinterpreted same-width ints, so an integer-domain
  // range compare on them is meaningless — refuse rather than corrupt.
  bool rejects_float = false;
};

VariantContract variant_contract(cdj::DecodeShape shape)
{
  VariantContract c;
  // Enumerator: what it needs to walk the chunk's rows.
  switch (shape.enumerator) {
    case cdj::Enumerator::all_rows: break;
    case cdj::Enumerator::mask_bits: c.sel_mask = c.chunk_offsets = true; break;
    case cdj::Enumerator::index_list: c.row_indices = c.chunk_offsets = true; break;
    // A row set carries its own geometry: no mask words, no chunk_offsets.
    case cdj::Enumerator::chunk_csr: c.row_set = true; break;
  }
  // Consumer: what it needs to act on a row, and whether `out` is a column.
  switch (shape.consumer) {
    case cdj::Consumer::write_column: c.out = true; break;
    case cdj::Consumer::ballot_range:
      // The `out` slot carries the mask words, so it is checked as sel_mask.
      // Integer-domain compare only: floats decode bit-reinterpreted.
      c.sel_mask      = true;
      c.rejects_float = true;
      break;
    case cdj::Consumer::dict_gather: c.keys_chars = c.out = true; break;
    case cdj::Consumer::offsets_meta: c.len_out = c.out = true; break;
  }
  return c;
}

// Check `va` (plus the mask geometry and dtype) against the variant's contract.
// `rows` is the ROW-space count the mask describes — for str_split_meta that is
// the string row count, while the kernel's `n` is the offsets count.
void check_variant_contract(const VariantLaunchArgs& va,
                            const ::sirius::codegen::selection_mask* mask,
                            std::int64_t rows,
                            const void* out,
                            const char* dtype,
                            const char* ctx)
{
  const VariantContract c = variant_contract(va.shape);
  const char* missing     = nullptr;
  if (c.sel_mask && va.sel_mask == 0)
    missing = "selection mask words";
  else if (c.chunk_offsets && va.chunk_offsets == 0)
    missing = "chunk_offsets (did the CNT wave run?)";
  else if (c.row_indices && va.row_indices == 0)
    missing = "row_indices (did the mask->indices wave run?)";
  else if (c.row_set && (va.chunk_ids == 0 || va.block_offsets == 0 || va.in_chunk_rows == 0))
    missing = "chunk row set (chunk_ids / block_offsets / in_chunk_rows)";
  else if (c.keys_chars && (va.keys_chars == 0 || va.key_width < 1))
    missing = "dictionary keys_chars/key_width";
  else if (c.len_out && va.len_out == 0)
    missing = "len_out";
  else if (c.out && out == nullptr)
    missing = "output buffer";
  else if (mask != nullptr && mask->num_rows != rows)
    missing = "mask.num_rows != row count";

  if (missing != nullptr) {
    throw std::invalid_argument(std::string{"simpatico decode: "} + ctx +
                                ": incomplete inputs: " + missing);
  }
  if (c.rejects_float && dtype != nullptr &&
      (std::strcmp(dtype, "float32") == 0 || std::strcmp(dtype, "float64") == 0)) {
    throw std::invalid_argument(std::string{"simpatico decode: "} + ctx + ": float dtype '" +
                                dtype + "' not supported for integer-domain range predicates");
  }
}

// Storage for the trailing kernel arguments, bound by TAG rather than by
// variant.  The ORDER comes from the renderer (DecodeKernelSpec::trailing),
// which emitted the matching declarations from the same table — so this side
// only has to say where each tag's value lives, and the two lists cannot
// disagree.  Must outlive the cuLaunchKernel call (args holds pointers into it).
struct TrailingArgStorage {
  std::int64_t pred_lo, pred_hi;
  CUdeviceptr sel_mask, chunk_offsets, keys_chars, row_indices, len_out, chunk_ids, block_offsets,
    in_chunk_rows;
  std::int32_t key_width;

  explicit TrailingArgStorage(const VariantLaunchArgs& va)
    : pred_lo(va.pred_lo),
      pred_hi(va.pred_hi),
      sel_mask(va.sel_mask),
      chunk_offsets(va.chunk_offsets),
      keys_chars(va.keys_chars),
      row_indices(va.row_indices),
      len_out(va.len_out),
      chunk_ids(va.chunk_ids),
      block_offsets(va.block_offsets),
      in_chunk_rows(va.in_chunk_rows),
      key_width(va.key_width)
  {
  }

  // Append `trailing`'s arguments, in the renderer's order, to `args`.
  // A tag without storage means TrailingParam gained a member without a slot here.
  void append(const std::vector<cdj::TrailingParam>& trailing,
              std::vector<void*>& args,
              const char* ctx)
  {
    void* slot[static_cast<std::size_t>(cdj::TrailingParam::kCount)] = {};
    using TP                                                         = cdj::TrailingParam;
    slot[static_cast<std::size_t>(TP::pred_lo)]                      = &pred_lo;
    slot[static_cast<std::size_t>(TP::pred_hi)]                      = &pred_hi;
    slot[static_cast<std::size_t>(TP::sel_mask)]                     = &sel_mask;
    slot[static_cast<std::size_t>(TP::chunk_offsets)]                = &chunk_offsets;
    slot[static_cast<std::size_t>(TP::keys_chars)]                   = &keys_chars;
    slot[static_cast<std::size_t>(TP::key_width)]                    = &key_width;
    slot[static_cast<std::size_t>(TP::row_indices)]                  = &row_indices;
    slot[static_cast<std::size_t>(TP::len_out)]                      = &len_out;
    slot[static_cast<std::size_t>(TP::chunk_ids)]                    = &chunk_ids;
    slot[static_cast<std::size_t>(TP::block_offsets)]                = &block_offsets;
    slot[static_cast<std::size_t>(TP::in_chunk_rows)]                = &in_chunk_rows;

    for (const auto tag : trailing) {
      const auto idx = static_cast<std::size_t>(tag);
      if (idx >= static_cast<std::size_t>(TP::kCount) || slot[idx] == nullptr) {
        throw std::logic_error(std::string{"simpatico decode: "} + ctx +
                               ": trailing parameter has no argument slot: " + std::to_string(idx));
      }
      args.push_back(slot[idx]);
    }
  }
};

// The tree's shape: op kinds and child port names, which (with the dtypes and decode shape) are
// everything the decode renderer reads.
// The rendered decode kernel for a tree shape, rendered once per process. The source is invariant
// in the row count (chunk_id comes from blockIdx.x), so it is rendered for one chunk.
std::shared_ptr<cdj::DecodeKernelSpec const> rendered_decode_spec(
  jit::FusedTree const& tree,
  char const* cxx_dtype,
  cdj::DecodeShape shape,
  char const* out_dtype,
  std::vector<std::int32_t> const& undivided)
{
  std::string key;
  jit::append_tree_shape(key, tree);
  key += '|';
  key += cxx_dtype;
  key += '|';
  key += std::to_string(static_cast<int>(shape.enumerator));
  key += '|';
  key += std::to_string(static_cast<int>(shape.consumer));
  key += '|';
  if (out_dtype != nullptr) key += out_dtype;
  key += '|';
  for (auto id : undivided) {
    key += std::to_string(id);
    key += ',';
  }

  static std::mutex mu;
  static std::unordered_map<std::string, std::shared_ptr<cdj::DecodeKernelSpec const>> specs;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = specs.find(key); it != specs.end()) return it->second;
  }
  auto spec = std::make_shared<cdj::DecodeKernelSpec const>(
    cdj::render(tree, cxx_dtype, 1, shape, out_dtype != nullptr ? out_dtype : "", undivided));
  std::lock_guard<std::mutex> lock(mu);
  return specs.emplace(std::move(key), std::move(spec)).first->second;
}

// `transients` before `persisted`; per-chunk metadata must cover the grid.
jit::LabeledBuffer const& bound_buffer(std::int32_t node_id,
                                       std::string const& field,
                                       jit::LabeledBuffers const& persisted,
                                       jit::LabeledBuffers const& transients,
                                       std::int32_t num_chunks)
{
  auto const key = jit::buffer_key(node_id, field);
  auto found     = transients.find(key);
  if (found == transients.end()) {
    found = persisted.find(key);
    if (found == persisted.end()) {
      throw std::invalid_argument("simpatico decode: missing labeled buffer '" + key + "'");
    }
  }
  bool const is_offset    = field == "rle_runs_offsets" || field == "bp_offsets";
  bool const is_per_chunk = field == "chunk_min" || field == "chunk_divisors" ||
                            field == "chunk_bits" || field == "chunk_count" ||
                            field == "references" || field == "offsets" || is_offset;
  auto const required = static_cast<std::size_t>(num_chunks) + (is_offset ? 1u : 0u);
  if (is_per_chunk && found->second.length < required) {
    throw std::invalid_argument("simpatico decode: metadata buffer '" + key + "' has " +
                                std::to_string(found->second.length) + " entries; grid requires " +
                                std::to_string(required));
  }
  return found->second;
}

void launch_meld_decode(simpatico::meld::DecodeKernel const& decoder,
                        jit::LabeledBuffers const& persisted,
                        jit::LabeledBuffers const& transients,
                        std::int32_t num_chunks,
                        std::int64_t num_rows,
                        void* out,
                        simpatico::decode_frame& frame)
{
  using Kind  = simpatico::meld::Parameter::Kind;
  auto output = reinterpret_cast<CUdeviceptr>(out);
  std::vector<CUdeviceptr> pointers;
  pointers.reserve(decoder.parameters.size());
  std::vector<void*> args;
  args.reserve(decoder.parameters.size());
  for (auto const& parameter : decoder.parameters) {
    switch (parameter.kind) {
      case Kind::channel:
        pointers.push_back(reinterpret_cast<CUdeviceptr>(
          bound_buffer(parameter.node, parameter.field, persisted, transients, num_chunks).ptr));
        args.push_back(&pointers.back());
        break;
      case Kind::output: args.push_back(&output); break;
      case Kind::row_count: args.push_back(&num_rows); break;
    }
  }

  frame.keep_kernel(decoder.kernel);
  auto function = decoder.kernel->func_for_current_device();
  raise_shared_memory_limit(function, decoder.shared_bytes);
  auto const grid = cuda::ceil_div(num_chunks, decoder.chunks_per_block);
  simpatico::throw_if_cu_error(cuLaunchKernel(function,
                                              static_cast<unsigned>(grid),
                                              1,
                                              1,
                                              static_cast<unsigned>(decoder.block_threads),
                                              1,
                                              1,
                                              static_cast<unsigned>(decoder.shared_bytes),
                                              reinterpret_cast<CUstream>(frame.stream().get()),
                                              args.data(),
                                              nullptr),
                               "simpatico decode: cuLaunchKernel (meld)");
}

// The record simpatico_first_mismatch writes.
struct mismatch_record {
  std::uint64_t first;
  std::array<std::uint64_t, 2> nvrtc;
  std::array<std::uint64_t, 2> meld;
};
static_assert(sizeof(mismatch_record) == 5 * sizeof(std::uint64_t));

// Pinned, so the copy into a record stays asynchronous. Never released, since releasing pinned
// memory waits for the device; a record returns to the pool once its frame no longer holds it.
std::shared_ptr<mismatch_record> pinned_mismatch_record()
{
  struct pool {
    std::mutex mu;
    std::vector<mismatch_record*> free;
  };
  static auto* const records = new pool;
  std::lock_guard lock(records->mu);
  if (records->free.empty()) {
    constexpr std::size_t kSlabRecords = 256;
    void* slab                         = nullptr;
    simpatico::throw_if_cuda_error(
      cudaHostAlloc(&slab, kSlabRecords * sizeof(mismatch_record), cudaHostAllocPortable),
      "simpatico decode: shadow record allocation");
    for (std::size_t i = 0; i < kSlabRecords; ++i)
      records->free.push_back(static_cast<mismatch_record*>(slab) + i);
  }
  auto* const record = records->free.back();
  records->free.pop_back();
  return {record, [](mismatch_record* released) {
            std::lock_guard lock(records->mu);
            records->free.push_back(released);
          }};
}

// Queues Meld's decode beside `out` and their comparison without waiting; the session's finish()
// throws at the first row that differs.
void shadow_meld_decode(simpatico::meld::DecodeKernel const& decoder,
                        std::size_t element_size,
                        jit::LabeledBuffers const& persisted,
                        jit::LabeledBuffers const& transients,
                        std::int32_t num_chunks,
                        std::int64_t num_rows,
                        void const* out,
                        simpatico::decode_frame& frame)
{
  if (num_rows == 0) return;
  auto const bytes = static_cast<std::size_t>(num_rows) * element_size;
  rmm::device_buffer shadow(bytes, frame.stream(), frame.mr());
  launch_meld_decode(decoder, persisted, transients, num_chunks, num_rows, shadow.data(), frame);

  auto const stream = frame.stream().get();
  rmm::device_buffer device_record(sizeof(mismatch_record), frame.stream(), frame.mr());
  simpatico::throw_if_cuda_error(
    static_cast<cudaError_t>(simpatico_first_mismatch(out,
                                                      shadow.data(),
                                                      static_cast<std::size_t>(num_rows),
                                                      element_size,
                                                      device_record.data(),
                                                      stream)),
    "simpatico decode: shadow compare");
  // The frame holds the record before the copy into it is queued, until the stream has drained.
  auto record = pinned_mismatch_record();
  frame.check_on_completion([record, element_size, num_rows, kernel = decoder.kernel] {
    if (record->first == static_cast<std::uint64_t>(num_rows)) return;
    auto const hex = [&](std::array<std::uint64_t, 2> const& words) {
      return element_size == 16 ? std::format("{:#018x}{:016x}", words[1], words[0])
                                : std::format("{:#0{}x}", words[0], 2 + 2 * element_size);
    };
    throw std::runtime_error("simpatico decode: shadow mismatch at row " +
                             std::to_string(record->first) + " of " + std::to_string(num_rows) +
                             ": nvrtc " + hex(record->nvrtc) + ", meld " + hex(record->meld) +
                             "; scheme:\n" + kernel->rendered_source);
  });
  simpatico::throw_if_cuda_error(
    cudaMemcpyAsync(
      record.get(), device_record.data(), sizeof(mismatch_record), cudaMemcpyDeviceToHost, stream),
    "simpatico decode: shadow compare copy");
}

// Bind the renderer's ordered buffers and trailing arguments, looking up decode-only `transients`
// before the persisted buffers. The caller owns every synthesized buffer until this launch has been
// queued.
void launch_rendered_decode(jit::FusedTree const& tree,
                            char const* cxx_dtype,
                            std::size_t element_size,
                            jit::LabeledBuffers const& persisted,
                            jit::LabeledBuffers const& transients,
                            std::int64_t num_rows,
                            void* out,
                            VariantLaunchArgs const& va,
                            simpatico::decode_frame& frame)
{
  auto const num_chunks =
    static_cast<std::int32_t>(std::max<std::int64_t>(1, (num_rows + kChunkSize - 1) / kChunkSize));
  // Bitpack nodes whose chunk_divisors channel is empty render the plain affine reader.
  std::vector<std::int32_t> undivided;
  bool divided = false;
  for (auto const& [key, buffer] : persisted) {
    constexpr std::string_view kDivisors = ".chunk_divisors";
    if (key.size() > kDivisors.size() && key.ends_with(kDivisors)) {
      if (buffer.length == 0) {
        undivided.push_back(std::stoi(key.substr(0, key.size() - kDivisors.size())));
      } else {
        divided = true;
      }
    }
  }
  std::sort(undivided.begin(), undivided.end());

  std::optional<simpatico::meld::DecodeKernel> meld_decoder;
  auto const backend = simpatico::meld::decode_backend();
  // Meld's decoder writes the column's own type, never a wider one, and does not divide.
  if (backend != simpatico::meld::Backend::nvrtc && !divided && va.shape == cdj::kShapePlain &&
      va.grid_blocks == 0 && va.out_dtype == nullptr) {
    meld_decoder = simpatico::meld::plain_decode_kernel(tree, cxx_dtype);
  }
  if (meld_decoder && backend == simpatico::meld::Backend::meld) {
    launch_meld_decode(*meld_decoder, persisted, transients, num_chunks, num_rows, out, frame);
    return;
  }

  auto const spec_ptr = rendered_decode_spec(tree, cxx_dtype, va.shape, va.out_dtype, undivided);
  auto const& spec    = *spec_ptr;
  std::vector<CUdeviceptr> pointers;
  pointers.reserve(spec.buffers.size());
  for (auto const& buffer : spec.buffers) {
    pointers.push_back(reinterpret_cast<CUdeviceptr>(
      bound_buffer(buffer.node_id, buffer.field, persisted, transients, num_chunks).ptr));
  }

  auto output = reinterpret_cast<CUdeviceptr>(out);
  std::vector<void*> args;
  args.reserve(pointers.size() + 2 + spec.trailing.size());
  for (auto& pointer : pointers)
    args.push_back(&pointer);
  args.push_back(&output);
  args.push_back(&num_rows);
  TrailingArgStorage trailing{va};
  trailing.append(spec.trailing, args, "fused kernel");

  // A dense grid follows the renderer's block-to-chunk mapping; a row set brings its own.
  auto const dense_grid = cuda::ceil_div(num_chunks, spec.chunks_per_block);
  launch_decode_kernel(spec,
                       args.data(),
                       static_cast<unsigned>(va.grid_blocks > 0 ? va.grid_blocks : dense_grid),
                       frame);
  if (meld_decoder) {
    shadow_meld_decode(
      *meld_decoder, element_size, persisted, transients, num_chunks, num_rows, out, frame);
  }
}
}  // namespace

namespace simpatico {

namespace {

// All fused decode variants share validation, decode-only scratch, rendering and throwing launch
// behavior. The offsets consumer alone uses a kernel domain one row larger than its selection
// domain.
void launch_decode_fused_tree_impl(codegen::jit::FusedTree const& tree,
                                   codegen::jit::LabeledBuffers const& persisted,
                                   char const* dtype,
                                   std::int64_t num_rows,
                                   void* out,
                                   VariantLaunchArgs const& variant,
                                   ::sirius::codegen::selection_mask const* mask,
                                   decode_frame& frame)
{
  auto const* cxx_dtype = dtype_to_cxx(dtype);
  if (!cxx_dtype) {
    throw std::invalid_argument(std::string{"simpatico decode: unsupported dtype '"} +
                                (dtype ? dtype : "(null)") + "'");
  }
  if (num_rows < 0 || num_rows > std::numeric_limits<cudf::size_type>::max()) {
    throw std::invalid_argument("simpatico decode: row count is outside the column domain");
  }
  check_variant_contract(variant, mask, num_rows, out, dtype, "fused kernel");
  auto const kernel_rows =
    num_rows + (variant.shape.consumer == cdj::Consumer::offsets_meta ? 1 : 0);
  std::size_t const element_size = std::strcmp(cxx_dtype, "__int128") == 0  ? 16u
                                   : std::strcmp(cxx_dtype, "int64_t") == 0 ? 8u
                                   : std::strcmp(cxx_dtype, "int16_t") == 0 ? 2u
                                   : std::strcmp(cxx_dtype, "int8_t") == 0  ? 1u
                                                                            : 4u;
  // Scratch is bound in a local overlay, so the caller's map never points at it. It is released on
  // the frame's stream after the launch has been queued.
  std::vector<rmm::device_buffer> scratch;
  auto allocate = [&](std::size_t bytes) {
    return reinterpret_cast<CUdeviceptr>(
      scratch.emplace_back(bytes, frame.stream(), frame.mr()).data());
  };
  codegen::jit::LabeledBuffers transients;
  synthesize_decode_transients(
    tree, element_size, allocate, frame.stream().get(), persisted, transients);
  launch_rendered_decode(
    tree, cxx_dtype, element_size, persisted, transients, kernel_rows, out, variant, frame);
}

}  // namespace

void launch_decode_fused_tree(codegen::jit::FusedTree const& tree,
                              codegen::jit::LabeledBuffers const& labeled,
                              char const* dtype,
                              std::int64_t num_rows,
                              void* out,
                              decode_frame& frame)
{
  launch_decode_fused_tree_impl(
    tree, labeled, dtype, num_rows, out, VariantLaunchArgs{}, nullptr, frame);
}

namespace {

CUdeviceptr dev(void const* p) { return reinterpret_cast<CUdeviceptr>(const_cast<void*>(p)); }

// Bind the caller's enumeration onto `va`, and report which one ran. The shape
// follows from the enumeration, so a consumer never chooses it.
void bind_enumeration(VariantLaunchArgs& va,
                      cdj::DecodeShape mask_shape,
                      cdj::DecodeShape index_shape,
                      cdj::DecodeShape row_set_shape,
                      ::sirius::codegen::selection_mask const& mask,
                      row_enumeration rows)
{
  if (rows.by_row_set() && rows.by_index()) {
    throw std::invalid_argument("simpatico decode: conflicting row enumerations");
  }
  if (rows.by_row_set()) {
    auto const& rs   = *rows.rows;
    va.shape         = row_set_shape;
    va.chunk_ids     = dev(rs.chunk_ids);
    va.block_offsets = dev(rs.block_offsets);
    va.in_chunk_rows = dev(rs.in_chunk_rows);
    va.grid_blocks   = static_cast<std::int32_t>(rs.num_touched);
  } else if (rows.by_index()) {
    va.shape         = index_shape;
    va.chunk_offsets = dev(mask.chunk_offsets);
    va.row_indices   = dev(rows.row_indices);
  } else {
    va.shape         = mask_shape;
    va.chunk_offsets = dev(mask.chunk_offsets);
    va.sel_mask      = dev(mask.words);
  }
}

// One line per launch, so a run can be attributed: which enumeration served a
// column, and the geometry that decides whether it was the right one — blocks
// launched against chunks in the batch, and survivors against blocks.
void report_enumeration(char const* what,
                        VariantLaunchArgs const& va,
                        std::int64_t num_rows,
                        std::int64_t survivors,
                        bool diagnostics)
{
  if (!diagnostics) { return; }
  auto const chunks = (num_rows + ::codegen::kChunkSize - 1) / ::codegen::kChunkSize;
  char const* how   = va.grid_blocks > 0 ? "row_set" : (va.row_indices != 0 ? "index" : "mask");
  auto const cpb    = cdj::chunks_per_block(va.shape);
  auto const blocks =
    static_cast<long long>(va.grid_blocks > 0 ? va.grid_blocks : cuda::ceil_div(chunks, cpb));
  if (survivors < 0) {
    // Before the CNT wave the count is not known yet; printing the -1 sentinel
    // as a survivor count (and dividing by it) is how a trace misleads.
    std::fprintf(stderr,
                 "simpatico: %s enumerated by %s: blocks=%lld/%lld chunks, survivors not yet "
                 "counted\n",
                 what,
                 how,
                 blocks,
                 static_cast<long long>(chunks));
    return;
  }
  // On the mask and index walks every chunk gets a block (or a warp), so `blocks` says
  // nothing about how many did work — the touched count is what would have
  // been launched instead, and the difference is the empty-block tax.
  auto const touched = va.grid_blocks > 0
                         ? static_cast<std::int64_t>(va.grid_blocks)
                         : ::sirius::codegen::count_touched_chunks(
                             reinterpret_cast<std::uint32_t const*>(va.chunk_offsets), chunks);
  if (touched >= 0 && va.grid_blocks == 0) {
    std::fprintf(
      stderr,
      "simpatico: %s enumerated by %s: blocks=%lld/%lld chunks touched=%lld "
      "(%.3f of chunks) survivors=%lld (%.4f of rows, %.1f per block)\n",
      what,
      how,
      blocks,
      static_cast<long long>(chunks),
      static_cast<long long>(touched),
      chunks > 0 ? static_cast<double>(touched) / static_cast<double>(chunks) : 0.0,
      static_cast<long long>(survivors),
      num_rows > 0 ? static_cast<double>(survivors) / static_cast<double>(num_rows) : 0.0,
      touched > 0 ? static_cast<double>(survivors) / static_cast<double>(touched) : 0.0);
    return;
  }
  std::fprintf(stderr,
               "simpatico: %s enumerated by %s: blocks=%lld/%lld chunks survivors=%lld "
               "(%.4f of rows, %.1f per block)\n",
               what,
               how,
               blocks,
               static_cast<long long>(chunks),
               static_cast<long long>(survivors),
               num_rows > 0 ? static_cast<double>(survivors) / static_cast<double>(num_rows) : 0.0,
               blocks > 0 ? static_cast<double>(survivors) / static_cast<double>(blocks) : 0.0);
}

}  // namespace

// Range ballot: fused decode + range predicate -> selection-mask words (masked_launch.hpp).
void launch_decode_fused_tree_mask_out(codegen::jit::FusedTree const& tree,
                                       codegen::jit::LabeledBuffers const& labeled,
                                       char const* dtype,
                                       std::int64_t num_rows,
                                       ::sirius::codegen::range_predicate pred,
                                       ::sirius::codegen::selection_mask& mask,
                                       decode_frame& frame)
{
  VariantLaunchArgs va;
  va.shape    = cdj::kShapeMaskOut;
  va.pred_lo  = pred.lo;
  va.pred_hi  = pred.hi;
  va.sel_mask = dev(mask.words);
  // The `out` slot carries the mask words: a ballot writes no column.
  launch_decode_fused_tree_impl(tree, labeled, dtype, num_rows, mask.words, va, &mask, frame);
}

// Compacting value decode, either enumeration (masked_launch.hpp). The
// enumerator is chosen by the caller's `row_indices`: the shape, the contract
// and the trailing args all follow from it, so the two walks cannot drift.
void launch_decode_fused_tree_compacted(codegen::jit::FusedTree const& tree,
                                        codegen::jit::LabeledBuffers const& labeled,
                                        char const* dtype,
                                        std::int64_t num_rows,
                                        ::sirius::codegen::selection_mask const& mask,
                                        row_enumeration rows,
                                        void* out,
                                        decode_frame& frame,
                                        char const* out_dtype)
{
  VariantLaunchArgs va;
  bind_enumeration(
    va, cdj::kShapeMaskConsume, cdj::kShapeIndexConsume, cdj::kShapeSparseConsume, mask, rows);
  va.out_dtype         = out_dtype;
  auto const survivors = rows.by_row_set() ? rows.rows->num_survivors : mask.survivor_count;
  report_enumeration("value decode", va, num_rows, survivors, rows.diagnostics);
  // A row set carries its own geometry, so there is no mask to check it against
  // — the same exemption the str_split metadata launch already makes.
  launch_decode_fused_tree_impl(
    tree, labeled, dtype, num_rows, out, va, rows.by_row_set() ? nullptr : &mask, frame);
}

// str_split phase 1: survivor metadata (masked_launch.hpp). The kernel runs over
// the OFFSETS domain (rows + 1) while the mask stays row-space.
void launch_decode_fused_tree_str_split_meta(codegen::jit::FusedTree const& tree,
                                             codegen::jit::LabeledBuffers const& labeled,
                                             char const* dtype,
                                             std::int64_t num_string_rows,
                                             ::sirius::codegen::selection_mask const& mask,
                                             row_enumeration rows,
                                             std::int64_t* src_offsets_out,
                                             std::int32_t* lengths_out,
                                             decode_frame& frame)
{
  VariantLaunchArgs va;
  bind_enumeration(va,
                   cdj::kShapeStrSplitMeta,
                   cdj::kShapeStrSplitMeta,  // no index-list form: keep the mask walk
                   cdj::kShapeSparseStrSplitMeta,
                   mask,
                   rows.by_index() ? row_enumeration{} : rows);
  va.len_out           = dev(lengths_out);
  auto const survivors = rows.by_row_set() ? rows.rows->num_survivors : mask.survivor_count;
  report_enumeration("str_split metadata", va, num_string_rows, survivors, rows.diagnostics);
  launch_decode_fused_tree_impl(tree,
                                labeled,
                                dtype,
                                num_string_rows,
                                src_offsets_out,
                                va,
                                rows.by_row_set() ? nullptr : &mask,
                                frame);
}

// Dictionary gather: constant-width key gather (masked_launch.hpp).
void launch_decode_fused_tree_dict_gather(codegen::jit::FusedTree const& tree,
                                          codegen::jit::LabeledBuffers const& labeled,
                                          char const* dtype,
                                          std::int64_t num_rows,
                                          ::sirius::codegen::selection_mask const& mask,
                                          row_enumeration rows,
                                          void const* keys_chars,
                                          std::int32_t key_width,
                                          void* out_chars,
                                          decode_frame& frame)
{
  VariantLaunchArgs va;
  bind_enumeration(va,
                   cdj::kShapeDictGather,
                   cdj::kShapeDictGather,  // no index-list form: keep the mask walk
                   cdj::kShapeSparseDictGather,
                   mask,
                   rows.by_index() ? row_enumeration{} : rows);
  va.keys_chars        = dev(keys_chars);
  va.key_width         = key_width;
  auto const survivors = rows.by_row_set() ? rows.rows->num_survivors : mask.survivor_count;
  report_enumeration("dictionary gather", va, num_rows, survivors, rows.diagnostics);
  launch_decode_fused_tree_impl(
    tree, labeled, dtype, num_rows, out_chars, va, rows.by_row_set() ? nullptr : &mask, frame);
}

// Dictionary gather over every row: constant-width keys of the decoded codes (masked_launch.hpp).
void launch_decode_fused_tree_dict_gather_all(codegen::jit::FusedTree const& tree,
                                              codegen::jit::LabeledBuffers const& labeled,
                                              char const* dtype,
                                              std::int64_t num_rows,
                                              void const* keys_chars,
                                              std::int32_t key_width,
                                              void* out_chars,
                                              decode_frame& frame)
{
  VariantLaunchArgs va;
  va.shape      = cdj::kShapePlainDictGather;
  va.keys_chars = dev(keys_chars);
  va.key_width  = key_width;
  launch_decode_fused_tree_impl(tree, labeled, dtype, num_rows, out_chars, va, nullptr, frame);
}

// str_split phase 2: fixed masked char-range copy (masked_launch.hpp).  The
// source comes from the renderer like every other kernel's — no tree behind it,
// so it takes no arguments — and compiles through the same JIT cache.
void launch_masked_char_copy(void const* chars,
                             std::int64_t const* src_offsets,
                             std::int32_t const* out_offsets,
                             std::int64_t n_survivors,
                             void* out_chars,
                             decode_frame& frame)
{
  if (n_survivors <= 0) return;  // empty selection: nothing to copy
  if (chars == nullptr || src_offsets == nullptr || out_offsets == nullptr ||
      out_chars == nullptr) {
    throw std::invalid_argument("simpatico decode: masked char copy: null input");
  }
  static const cdj::DecodeKernelSpec spec = cdj::render_masked_char_copy();

  CUdeviceptr d_chars  = reinterpret_cast<CUdeviceptr>(chars);
  CUdeviceptr d_src    = reinterpret_cast<CUdeviceptr>(src_offsets);
  CUdeviceptr d_offs   = reinterpret_cast<CUdeviceptr>(out_offsets);
  CUdeviceptr d_out    = reinterpret_cast<CUdeviceptr>(out_chars);
  long long n          = static_cast<long long>(n_survivors);
  void* args[]         = {&d_chars, &d_src, &d_offs, &n, &d_out};
  const unsigned block = static_cast<unsigned>(spec.block_x);
  const unsigned grid =
    static_cast<unsigned>(std::min<std::int64_t>(8192, (n_survivors + block - 1) / block));
  launch_decode_kernel(spec, args, grid, frame);
}

}  // namespace simpatico

// =====================================================================
//                            ENCODE BRIDGE
// =====================================================================
//
// Counterpart to the make/launch/release decompress trio above. The compress
// driver (plan/compress.cpp) calls ``encode_fused_subtree`` (defined at the
// bottom of this section) for each plan node that roots a fusable region.
//
// Pipeline (per region)
// ---------------------
//   1. ``extract_fusable_subtree`` builds the fusable FusedTree out of
//      {Bitpack, Delta, Rle} PlanTree nodes rooted at ``start_node`` (via the
//      shared build_fused_tree). Bitpack is always a leaf; Delta/Rle must have
//      all required child ports followed by fusable nodes. Returns nullopt for
//      non-fusable nodes, in which case the compress walk handles the node with
//      the generic (non-fused) path.
//   2. ``cje::render`` walks the tree and emits the kernel +
//      ``EncodeBufferSpec`` list in DFS-preorder node_id order.
//   3. ``cje::compile_plain_kernel`` via the kernel cache.
//   4. ``rmm::device_buffer`` per EncodeBufferSpec; pointers passed to
//      ``cuLaunchKernel`` in walker-mandated order.
//   5. Per-node post-processing:
//        * Rle  : device-side inclusive scan of rle_runs_offsets
//                 (kernel writes raw nruns at idx+1 and 0 at idx 0).
//        * Bp   : DtoH live_words[N] sum on host → live_packed_bytes
//                 for the sparse rep ctor.
//   6. Construct the appropriate rep per node at its DSL path, move
//      ownership of the rmm::device_buffers into the cudf::columns.
//      Bitpack reps are born sparse (OverAllocate) then eagerly
//      compacted in place, so the writer / tail codecs see dense bytes.
//      A measurable() region is instead rendered in measure and pack modes
//      and launched twice (pending_fused_encode), so its Bitpack
//      outputs are dense from the start and nothing is compacted.
//   7. Reps land in ``builder.leaves`` (path-keyed). Entropy tails / chained
//      steps on the region's boundary outputs are scheduled by the recursive
//      compress walk (plan/compress.cpp), not here.

// Extract the maximal fusable region rooted at ``start_node`` into a
// CodegenHead. Encode-internal helper (mirrors the decode binder's use of the
// shared build_fused_tree in plan/decompress.cpp); folded into the file so the
// encode/decode bridge exposes the high-level subtree operations and separate
// low-level launch operations
// pair. Not part of the public header.
static std::optional<simpatico::CodegenHead> extract_fusable_subtree(
  simpatico::PlanTree const& tree, simpatico::NodeId start_node, std::string* err)
{
  using simpatico::build_fused_tree;
  using simpatico::CodegenHead;

  auto fail = [&](const std::string& reason) -> std::optional<CodegenHead> {
    if (err) *err = reason;
    return std::nullopt;
  };

  if (start_node >= tree.nodes.size()) {
    return fail("extract_fusable_subtree: start_node out of range");
  }

  // Build the fused-region FusedTree with the SAME builder the decode binder
  // uses (bridge/fused_tree_build) — the two sides can never drift on structure
  // or node-id order.
  auto built = build_fused_tree(tree, start_node);
  if (!built) { return fail("no fusable subtree rooted at node " + std::to_string(start_node)); }

  CodegenHead head;
  head.tree = built->tree;

  // Covered PlanTree nodes (DFS-preorder == jit node_id): the compress walk
  // marks these done and recurses into the boundary outputs (child edges that
  // leave the covered set). Synthesized Raw passthrough leaves have no PlanTree
  // op node of their own — their bytes belong to the parent rle's dropped
  // values channel — so they are skipped here.
  head.covered_nodes.reserve(built->preorder.size());
  for (auto const& origin : built->preorder) {
    if (!origin.is_raw_passthrough) head.covered_nodes.push_back(origin.plan_node);
  }
  // Full preorder origins (including raw passthroughs) for the encode launcher
  // to map jit node_id → PlanTree NodeId when keying reps.
  head.preorder = built->preorder;
  return head;
}

namespace {

// Look up a (node_id, field) in spec.buffers.  Linear scan — buffers
// list is tiny (≤5 per node, ≤dozens per tree).  Aborts (debug only)
// if the field is missing: it's a render/codegen contract violation
// that should never happen at runtime.
std::size_t find_buffer_idx(const std::vector<cje::EncodeBufferSpec>& bufs,
                            std::int32_t node_id,
                            std::string_view field)
{
  for (std::size_t i = 0; i < bufs.size(); ++i) {
    if (bufs[i].node_id == node_id && bufs[i].field == field) return i;
  }
  std::fprintf(stderr,
               "simpatico::codegen: encode bridge: BUG - missing buffer (nid=%d field=%.*s); "
               "EncodeBufferSpec list out of sync with walker emit_X — likely a recent walker "
               "change that didn't update the bridge's per-op buffer fan-out\n",
               node_id,
               static_cast<int>(field.size()),
               field.data());
  std::abort();
}

// A fused region worth encoding in measure and pack modes: one whose full-mode encode
// compacts afterwards, i.e. that has a Bitpack or an Rle. Every output besides the
// variable-length `packed`, `lw_shards` and Raw `data` is one element per chunk, or one
// more for the per-chunk offsets of an Rle or a Raw leaf.
bool measurable(const simpatico::CodegenHead& head,
                const cje::EncodeKernelSpec& spec,
                std::int32_t num_chunks)
{
  bool compacts = false;
  for (auto const& origin : head.preorder) {
    switch (origin.node->op) {
      case cc::OpKind::Bitpack:
      case cc::OpKind::Rle: compacts = true; break;
      case cc::OpKind::Delta:
      case cc::OpKind::For:
      case cc::OpKind::Zigzag:
      case cc::OpKind::Raw: break;
      default: return false;
    }
  }
  if (!compacts) return false;
  auto const nc = static_cast<std::size_t>(num_chunks);
  for (auto const& buffer : spec.buffers) {
    if (buffer.field == "packed" || buffer.field == "lw_shards" || buffer.field == "data") continue;
    if (buffer.field == "chunk_divisors" && buffer.length == 0) continue;  // plain bitpack
    bool const offsets = buffer.field == "rle_runs_offsets" || buffer.field == "offsets";
    if (buffer.length != (offsets ? nc + 1 : nc)) return false;
  }
  return true;
}

}  // namespace

namespace simpatico {

// A measurable region, encoded in two launches and no scratch. begin() queues the measure
// launch, which writes every per-chunk output and, for each Bitpack, its chunks' ranges and
// live-word count; for each Raw leaf, its chunks' lengths. It then scans Rle's run counts and
// each Raw leaf's lengths into offsets in place. finish() reads the live-word counts and the
// Raw totals back with one wait for the stream, allocates each Bitpack's output at its exact
// size and scans its chunk offsets, allocates each Raw leaf's `data` at its scanned total, and
// queues the pack launch, which reads the ranges back and writes each chunk in place. Both
// specs come from the same tree; the pack spec reads the measure spec's buffers under the
// same (node, field).
//
// Nothing between the two halves depends on the host, so a caller with several regions to
// encode queues all their measure launches before it waits for the first one.
struct pending_fused_encode {
  CodegenHead head;
  cje::EncodeKernelSpec measure;
  cje::EncodeKernelSpec pack;
  // Held until both launches are queued.
  std::shared_ptr<jit::CompiledKernel const> measure_kernel;
  std::shared_ptr<jit::CompiledKernel const> pack_kernel;
  cudf::data_type original_type;
  std::int64_t num_rows;
  std::int32_t num_chunks;
  std::uintptr_t data_ptr;
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref mr;
  // One per measure buffer; `packed` and `data` stay empty.
  std::vector<rmm::device_buffer> bufs{};

  void launch(const cje::EncodeKernelSpec& spec,
              CUfunction fn,
              std::vector<CUdeviceptr>& ptrs,
              char const* what)
  {
    raise_shared_memory_limit(fn, static_cast<int>(spec.shared_bytes));
    CUdeviceptr d_flat = static_cast<CUdeviceptr>(data_ptr);
    std::int64_t n     = num_rows;
    std::vector<void*> args;
    args.reserve(2 + ptrs.size());
    args.push_back(&d_flat);
    args.push_back(&n);
    for (auto& p : ptrs)
      args.push_back(&p);
    throw_if_cu_error(cuLaunchKernel(fn,
                                     static_cast<unsigned>(num_chunks),
                                     1,
                                     1,
                                     static_cast<unsigned>(spec.block_x),
                                     1,
                                     1,
                                     static_cast<unsigned>(spec.shared_bytes),
                                     stream.get(),
                                     args.data(),
                                     nullptr),
                      what);
  }

  // Returns 1 with the measure launch and the offset scans queued, -1 on failure.
  int begin()
  {
    const auto nc = static_cast<std::size_t>(num_chunks);
    bufs.reserve(measure.buffers.size());
    for (auto const& buffer : measure.buffers) {
      if (buffer.field == "packed" || buffer.field == "data") {
        bufs.emplace_back();
        continue;
      }
      bufs.emplace_back(buffer.length * buffer.elem_size, stream, mr);
      if (buffer.field == "lw_shards") {
        cudaMemsetAsync(bufs.back().data(), 0, bufs.back().size(), stream.get());
      }
    }

    // Measure: per-chunk outputs and each Bitpack's live-word count; nothing is packed.
    std::vector<CUdeviceptr> measure_ptrs(measure.buffers.size(), 0);
    for (std::size_t i = 0; i < measure.buffers.size(); ++i)
      measure_ptrs[i] = reinterpret_cast<CUdeviceptr>(bufs[i].data());
    launch(measure,
           measure_kernel->func_for_current_device(),
           measure_ptrs,
           "cpp encode: measure cuLaunchKernel");

    // Rle's run counts and each Raw leaf's chunk lengths become the exclusive-prefix offsets
    // the decoder reads, in place; the pack launch leaves them alone.
    for (std::size_t i = 0; i < measure.buffers.size(); ++i) {
      if (measure.buffers[i].field != "rle_runs_offsets" && measure.buffers[i].field != "offsets")
        continue;
      std::size_t tmp_bytes = 0;
      simpatico_compute_rle_offsets_inclusive_scan(
        bufs[i].data(), static_cast<std::int32_t>(nc + 1), nullptr, &tmp_bytes, stream.get());
      rmm::device_buffer scratch(tmp_bytes, stream, mr);
      if (int rc =
            simpatico_compute_rle_offsets_inclusive_scan(bufs[i].data(),
                                                         static_cast<std::int32_t>(nc + 1),
                                                         tmp_bytes > 0 ? scratch.data() : nullptr,
                                                         &tmp_bytes,
                                                         stream.get());
          rc != 0) {
        std::fprintf(stderr,
                     "simpatico::codegen: cpp encode: %s scan failed (%d)\n",
                     measure.buffers[i].field.c_str(),
                     rc);
        return -1;
      }
    }
    return 1;
  }

  // Returns 1 with the region's reps in `builder`, -1 on failure. With `defer_completion` the
  // pack launch is still queued at return.
  int finish(fused_leaf_builder* builder, bool defer_completion)
  {
    const auto nc = static_cast<std::size_t>(num_chunks);

    // Every Bitpack's live-word shards and every Raw leaf's scanned total, read back together.
    std::vector<std::vector<std::uint32_t>> shards(measure.buffers.size());
    std::vector<std::int32_t> totals(measure.buffers.size(), 0);
    std::vector<device_read> reads;
    for (std::size_t i = 0; i < measure.buffers.size(); ++i) {
      if (measure.buffers[i].field == "lw_shards") {
        shards[i].assign(measure.buffers[i].length, 0);
        reads.push_back(
          {shards[i].data(), bufs[i].data(), shards[i].size() * sizeof(std::uint32_t)});
      } else if (measure.buffers[i].field == "offsets") {
        reads.push_back({&totals[i],
                         static_cast<std::int32_t const*>(bufs[i].data()) + nc,
                         sizeof(std::int32_t)});
      }
    }
    read_device_bytes_completed(reads, stream);

    // Per Bitpack node: its exact output, sized from its live-word count.
    struct packed_output {
      std::size_t live_bytes{0};
      bool has_divisors{false};
      rmm::device_buffer offsets;
      rmm::device_buffer dense;
    };
    std::map<std::int32_t, packed_output> outputs;
    for (std::size_t i = 0; i < measure.buffers.size(); ++i) {
      if (measure.buffers[i].field != "lw_shards") continue;
      auto& out        = outputs[measure.buffers[i].node_id];
      out.has_divisors = shards[i][cc::kBitpackDivisorFlagWord] != 0;
      for (std::size_t sh = 0; sh < cc::kBitpackLiveWordShards; ++sh)
        out.live_bytes +=
          static_cast<std::size_t>(shards[i][sh * cc::kBitpackLiveWordShardStride]) *
          sizeof(std::uint32_t);
      // packed is addressed in uint32 words through int32 offsets.
      if (out.live_bytes / sizeof(std::uint32_t) > static_cast<std::size_t>(INT32_MAX)) {
        std::fprintf(stderr,
                     "simpatico::codegen: cpp encode: bitpack packed too large (%zu bytes)\n",
                     out.live_bytes);
        return -1;
      }
    }
    for (auto& [node_id, out] : outputs) {
      // Each chunk's word offset: the scan the compaction and the decode use.
      out.offsets = rmm::device_buffer((nc + 1) * sizeof(std::int32_t), stream, mr);
      rmm::device_buffer scan_scratch;
      if (int rc = compute_bp_offsets(
            bufs[find_buffer_idx(measure.buffers, node_id, "chunk_count")].data(),
            bufs[find_buffer_idx(measure.buffers, node_id, "chunk_bits")].data(),
            num_chunks,
            out.offsets.data(),
            [&](std::size_t bytes) {
              scan_scratch = rmm::device_buffer(bytes, stream, mr);
              return scan_scratch.data();
            },
            stream.get());
          rc != 0) {
        std::fprintf(
          stderr, "simpatico::codegen: cpp encode: measure offsets scan failed (%d)\n", rc);
        return -1;
      }
      // Its words are OR-ed in, so the output starts zeroed (guard words included).
      out.dense =
        rmm::device_buffer(out.live_bytes + kBitpackGuardWords * sizeof(std::uint32_t), stream, mr);
      cudaMemsetAsync(out.dense.data(), 0, out.dense.size(), stream.get());
    }
    // Per Raw leaf: its dense output, sized from the total its scanned offsets end in.
    struct raw_output {
      std::size_t rows{0};
      rmm::device_buffer data;
    };
    std::map<std::int32_t, raw_output> raw_outputs;
    for (std::size_t i = 0; i < measure.buffers.size(); ++i) {
      if (measure.buffers[i].field != "offsets") continue;
      auto const node_id = measure.buffers[i].node_id;
      auto& out          = raw_outputs[node_id];
      out.rows           = static_cast<std::size_t>(totals[i]);
      out.data           = rmm::device_buffer(
        out.rows * measure.buffers[find_buffer_idx(measure.buffers, node_id, "data")].elem_size,
        stream,
        mr);
    }

    // Pack: every chunk straight into its Bitpack's and Raw leaf's output.
    std::vector<CUdeviceptr> pack_ptrs(pack.buffers.size(), 0);
    for (std::size_t i = 0; i < pack.buffers.size(); ++i) {
      auto const& buffer = pack.buffers[i];
      if (buffer.field == "packed") {
        pack_ptrs[i] = reinterpret_cast<CUdeviceptr>(outputs.at(buffer.node_id).dense.data());
      } else if (buffer.field == "bp_offsets") {
        pack_ptrs[i] = reinterpret_cast<CUdeviceptr>(outputs.at(buffer.node_id).offsets.data());
      } else if (buffer.field == "data") {
        pack_ptrs[i] = reinterpret_cast<CUdeviceptr>(raw_outputs.at(buffer.node_id).data.data());
      } else {
        auto const j = find_buffer_idx(measure.buffers, buffer.node_id, buffer.field);
        if (buffer.field == "lw_shards") {
          cudaMemsetAsync(bufs[j].data(), 0, bufs[j].size(), stream.get());
        }
        pack_ptrs[i] = reinterpret_cast<CUdeviceptr>(bufs[j].data());
      }
    }
    launch(
      pack, pack_kernel->func_for_current_device(), pack_ptrs, "cpp encode: pack cuLaunchKernel");
    if (!defer_completion) {
      SIMPATICO_CUDA_CHECK(
        cudaStreamSynchronize(stream.get()), -1, "cpp encode: measure/pack encode sync failed");
    }

    // Publish one rep per op that owns buffers, typed as the full path types them.
    auto const meta = [&](std::size_t i, cudf::data_type type, std::size_t rows) {
      return std::make_unique<cudf::column>(
        type,
        static_cast<cudf::size_type>(rows),
        std::move(bufs[i]),
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
        0);
    };
    // delta_first and references: the column's type at its width, else by width.
    auto const column_width_type = [&](std::size_t width) {
      return width == static_cast<std::size_t>(cudf::size_of(original_type)) ? original_type
             : width == 8 ? cudf::data_type(cudf::type_id::INT64)
             : width == 1 ? cudf::data_type(cudf::type_id::UINT8)
                          : cudf::data_type(cudf::type_id::INT32);
    };
    for (std::int32_t node_id = 0; node_id < static_cast<std::int32_t>(head.preorder.size());
         ++node_id) {
      const simpatico::FusedNodeOrigin& origin = head.preorder[node_id];
      auto const rep_of                        = [&](simpatico::OpId op) {
        return std::make_unique<simpatico::codegen_fused_representation>(
          op, original_type, static_cast<cudf::size_type>(num_rows));
      };
      switch (origin.node->op) {
        case cc::OpKind::Bitpack: {
          auto const i_min    = find_buffer_idx(measure.buffers, node_id, "chunk_min");
          auto const min_type = bitpack_chunk_min_type(measure.buffers[i_min].elem_size);
          auto& out           = outputs.at(node_id);
          auto rep            = rep_of(simpatico::OpId::Bitpack);
          rep->buffers.emplace_back("chunk_min", meta(i_min, min_type, nc));
          rep->buffers.emplace_back("chunk_count",
                                    meta(find_buffer_idx(measure.buffers, node_id, "chunk_count"),
                                         cudf::data_type(cudf::type_id::INT32),
                                         nc));
          rep->buffers.emplace_back("chunk_bits",
                                    meta(find_buffer_idx(measure.buffers, node_id, "chunk_bits"),
                                         cudf::data_type(cudf::type_id::UINT8),
                                         nc));
          rep->buffers.emplace_back(
            "packed",
            std::make_unique<cudf::column>(
              cudf::data_type(cudf::type_id::UINT32),
              static_cast<cudf::size_type>(out.live_bytes / sizeof(std::uint32_t) +
                                           kBitpackGuardWords),
              std::move(out.dense),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0));
          // A plain bitpack publishes no divisors. Its measured buffer stays in `bufs`, which
          // the pack launch, possibly still queued, was handed.
          rep->buffers.emplace_back(
            "chunk_divisors",
            out.has_divisors
              ? meta(find_buffer_idx(measure.buffers, node_id, "chunk_divisors"), min_type, nc)
              : std::make_unique<cudf::column>(
                  min_type,
                  0,
                  rmm::device_buffer(0, stream, mr),
                  cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
                  0));
          rep->word_offsets = std::move(out.offsets);
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }
        case cc::OpKind::Delta: {
          auto const i = find_buffer_idx(measure.buffers, node_id, "delta_first");
          auto rep     = rep_of(simpatico::OpId::Delta);
          rep->buffers.emplace_back("delta_first",
                                    meta(i, column_width_type(measure.buffers[i].elem_size), nc));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }
        case cc::OpKind::For: {
          auto const i = find_buffer_idx(measure.buffers, node_id, "references");
          auto rep     = rep_of(simpatico::OpId::For);
          rep->buffers.emplace_back("references",
                                    meta(i, column_width_type(measure.buffers[i].elem_size), nc));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }
        case cc::OpKind::Rle: {
          auto const i = find_buffer_idx(measure.buffers, node_id, "rle_runs_offsets");
          auto rep     = rep_of(simpatico::OpId::Rle);
          rep->buffers.emplace_back("rle_runs_offsets",
                                    meta(i, cudf::data_type(cudf::type_id::INT32), nc + 1));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }
        case cc::OpKind::Raw: {
          auto const i_data = find_buffer_idx(measure.buffers, node_id, "data");
          auto& out         = raw_outputs.at(node_id);
          auto rep          = rep_of(simpatico::OpId::Identity);
          rep->buffers.emplace_back(
            "data",
            std::make_unique<cudf::column>(
              column_width_type(measure.buffers[i_data].elem_size),
              static_cast<cudf::size_type>(out.rows),
              std::move(out.data),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0));
          rep->buffers.emplace_back("offsets",
                                    meta(find_buffer_idx(measure.buffers, node_id, "offsets"),
                                         cudf::data_type(cudf::type_id::INT32),
                                         nc + 1));
          builder->raw_passthrough_leaves.push_back(
            {origin.parent_node, origin.parent_channel, std::move(rep)});
          break;
        }
        default: break;  // Zigzag: rewrites lanes inline, owns no buffers
      }
    }
    return 1;
  }
};

void pending_fused_encode_deleter::operator()(pending_fused_encode* pending) const noexcept
{
  delete pending;
}

}  // namespace simpatico

namespace {

// The region of `head` rendered in measure and pack modes, with both kernels compiled or taken
// from the kernel cache and nothing queued yet.
simpatico::pending_fused_encode_ptr make_pending_fused_encode(const simpatico::CodegenHead& head,
                                                              cudf::data_type original_type,
                                                              const char* cxx_dtype,
                                                              std::int64_t num_rows,
                                                              std::int32_t num_chunks,
                                                              std::uintptr_t data_ptr,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr)
{
  auto measure = cje::render(*head.tree, cxx_dtype, num_chunks, cje::EncodeRenderMode::measure);
  auto pack    = cje::render(*head.tree, cxx_dtype, num_chunks, cje::EncodeRenderMode::pack);
  auto measure_kernel =
    compile_rendered(measure.source, measure.entry_symbol, "CODEGEN_JIT_DUMP_ENCODE_SOURCE");
  auto pack_kernel =
    compile_rendered(pack.source, pack.entry_symbol, "CODEGEN_JIT_DUMP_ENCODE_SOURCE");
  return simpatico::pending_fused_encode_ptr{
    new simpatico::pending_fused_encode{head,
                                        std::move(measure),
                                        std::move(pack),
                                        std::move(measure_kernel),
                                        std::move(pack_kernel),
                                        original_type,
                                        num_rows,
                                        num_chunks,
                                        data_ptr,
                                        stream,
                                        mr}};
}

std::int32_t fused_chunk_count(std::int64_t num_rows)
{
  return static_cast<std::int32_t>(
    std::max<std::int64_t>(1, (num_rows + kChunkSize - 1) / kChunkSize));
}

}  // namespace

// Shared encode implementation. ``head`` is the already-extracted fusable
// region; ``head.preorder`` carries the per-node PlanTree NodeId mapping so
// reps can be keyed by NodeId rather than DSL path.
// ``stream``/``mr`` may be null/default — callers pass explicit values for
// multi-stream column workers.
static int launch_encode_fused_tree_impl(const simpatico::CodegenHead& head,
                                         cudf::data_type original_type,
                                         const char* cxx_dtype,
                                         std::int64_t num_rows,
                                         std::uintptr_t data_ptr,
                                         simpatico::fused_leaf_builder* builder,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         bool defer_completion)
{
  if (builder == nullptr || cxx_dtype == nullptr) { return -1; }

  try {
    const std::int32_t num_chunks = fused_chunk_count(num_rows);

    // Render the kernel + buffer manifest.
    cje::EncodeKernelSpec spec;
    try {
      spec = cje::render(*head.tree, cxx_dtype, num_chunks);
    } catch (const cje::RenderError& e) {
      std::fprintf(stderr, "simpatico::codegen: cpp encode: render rejected shape: %s\n", e.what());
      return 0;  // walker can't emit this shape — try legacy
    }
    // A tree with a Bitpack or an Rle (see measurable()) is measured first and then packed
    // straight into outputs of their exact size, instead of into full-width slots compacted
    // afterwards.
    if (measurable(head, spec, num_chunks)) {
      auto pending = make_pending_fused_encode(
        head, original_type, cxx_dtype, num_rows, num_chunks, data_ptr, stream, mr);
      if (int rc = pending->begin(); rc != 1) return rc;
      return pending->finish(builder, defer_completion);
    }

    // Compile via the shared in-process cache.  Cold path runs nvrtc
    // (~300 ms); warm path is a hash lookup over (source, entry_symbol,
    // arch_cc).  Since spec.source is invariant in num_chunks (the
    // kernel reads chunk_id from blockIdx.x), every column with the
    // same fused-tree shape and dtype hits the cached compile —
    // including different files / different num_rows.  Cache owns the
    // CompiledKernel; this handle retains it through this bridge call.
    auto kernel =
      compile_rendered(spec.source, spec.entry_symbol, "CODEGEN_JIT_DUMP_ENCODE_SOURCE");

    // Allocate one rmm::device_buffer per EncodeBufferSpec.  Buffers are moved
    // into cudf::columns during rep construction below — the vector
    // serves as the kernel-arg backing storage in the meantime.
    // ``stream`` is always supplied by the caller (encode_fused_subtree →
    // CompressWalk stream); no default-stream fallback.

    std::vector<rmm::device_buffer> bufs;
    bufs.reserve(spec.buffers.size());
    std::vector<CUdeviceptr> dev_ptrs(spec.buffers.size(), 0);
    for (std::size_t i = 0; i < spec.buffers.size(); ++i) {
      const std::size_t bytes = spec.buffers[i].length * spec.buffers[i].elem_size;
      bufs.emplace_back(bytes, stream, mr);
      dev_ptrs[i] = reinterpret_cast<CUdeviceptr>(bufs.back().data());
    }

    // Pre-zero buffers that need a clean slate before the kernel.
    // "packed": atomicOr requires a zeroed slate; skip if marked no_pre_zero
    //   (smem-accumulation path zeroes only the words it uses inline).
    // "lw_shards": always zero (accumulates live-word counts via atomicAdd).
    for (std::size_t i = 0; i < spec.buffers.size(); ++i) {
      const auto& f = spec.buffers[i].field;
      if (f == "lw_shards" || (f == "packed" && !spec.buffers[i].no_pre_zero)) {
        const std::size_t bytes = spec.buffers[i].length * spec.buffers[i].elem_size;
        if (bytes > 0)
          cudaMemsetAsync(reinterpret_cast<void*>(dev_ptrs[i]), 0, bytes, stream.get());
      }
    }

    // Build the kernel arg vector.  Order: (flat, n, then EncodeBufferSpecs
    // in walker-emit order — matches add_param order inside the
    // emit_X functions).
    CUdeviceptr d_flat   = static_cast<CUdeviceptr>(data_ptr);
    std::int64_t total_n = num_rows;
    std::vector<void*> args;
    args.reserve(2 + dev_ptrs.size());
    args.push_back(&d_flat);
    args.push_back(&total_n);
    for (auto& p : dev_ptrs)
      args.push_back(&p);

    auto function = kernel->func_for_current_device();
    raise_shared_memory_limit(function, static_cast<int>(spec.shared_bytes));
    simpatico::throw_if_cu_error(cuLaunchKernel(function,
                                                static_cast<unsigned>(num_chunks),
                                                1,
                                                1,
                                                static_cast<unsigned>(spec.block_x),
                                                1,
                                                1,
                                                static_cast<unsigned>(spec.shared_bytes),
                                                stream.get(),
                                                args.data(),
                                                nullptr),
                                 "cpp encode: cuLaunchKernel");

    // Per-node post-processing + rep construction.
    //
    // No explicit sync here.  All post-encode GPU work (rle_runs_offsets
    // CUB scan, fill_stride_offsets, DtoH lw_shards) runs on the same
    // legacy default stream as the encode kernel, so stream ordering
    // guarantees correct sequencing without a redundant barrier.
    // Synchronisation happens exactly where it must:
    //   - Bitpack case: explicit cudaStreamSynchronize after DtoH lw_shards.
    //   - Raw case: blocking cudaMemcpy for total_runs (acts as final sync).

    // Walk nodes in preorder (index == jit node_id).  For each real op,
    // builder->leaves is keyed by the PlanTree NodeId; for Raw passthrough
    // nodes the rep lands in builder->raw_passthrough_leaves (parent_node key).
    for (std::int32_t node_id = 0; node_id < static_cast<std::int32_t>(head.preorder.size());
         ++node_id) {
      const simpatico::FusedNodeOrigin& origin = head.preorder[node_id];
      const jit::FusedTree& node               = *origin.node;

      switch (node.op) {
        case cc::OpKind::Bitpack: {
          const auto i_min  = find_buffer_idx(spec.buffers, node_id, "chunk_min");
          const auto i_divs = find_buffer_idx(spec.buffers, node_id, "chunk_divisors");
          const auto i_cnt  = find_buffer_idx(spec.buffers, node_id, "chunk_count");
          const auto i_bits = find_buffer_idx(spec.buffers, node_id, "chunk_bits");
          const auto i_pkd  = find_buffer_idx(spec.buffers, node_id, "packed");
          const auto i_lws  = find_buffer_idx(spec.buffers, node_id, "lw_shards");

          // Sharded live-word sum (layout: cc::kBitpackLiveWordShards). The DtoH
          // is the 2 KB slab rather than num_chunks × 4 bytes.
          // The device buffer is NOT needed after this — live_packed_bytes is
          // all the caller requires; the compact_bitpack_packed pipeline reconstructs
          // per-chunk offsets from chunk_bits/chunk_count on demand.
          constexpr std::size_t kSlabWords =
            cc::kBitpackLiveWordShards * cc::kBitpackLiveWordShardStride;
          std::vector<std::uint32_t> lw_shards(kSlabWords, 0);
          SIMPATICO_CUDA_CHECK(cudaMemcpyAsync(lw_shards.data(),
                                               reinterpret_cast<const void*>(dev_ptrs[i_lws]),
                                               kSlabWords * sizeof(std::uint32_t),
                                               cudaMemcpyDeviceToHost,
                                               stream.get()),
                               -1,
                               "cpp encode: lw_shards DtoH failed (nid=%d)",
                               node_id);
          cudaStreamSynchronize(stream.get());
          bool const has_divisors        = lw_shards[cc::kBitpackDivisorFlagWord] != 0;
          std::int64_t live_packed_bytes = 0;
          for (std::size_t s = 0; s < cc::kBitpackLiveWordShards; ++s)
            live_packed_bytes +=
              static_cast<std::int64_t>(lw_shards[s * cc::kBitpackLiveWordShardStride]);
          live_packed_bytes *= 4;  // uint32 words → bytes

          // ``stride_words`` from the renderer — the encode-side OverAllocate
          // slot stride. Passed to compact_bitpack_packed to gather the padded
          // ``packed`` scratch tight before the rep is published.
          const std::int32_t stride_words = static_cast<std::int32_t>(
            spec.buffers[i_pkd].length / static_cast<std::size_t>(num_chunks));
          // packed is uint32 words; a UINT32 column (size = word count) keeps a
          // >2GB packed buffer under cudf's 2^31-element cap. Guard the >8GB edge.
          if (spec.buffers[i_pkd].length > static_cast<std::size_t>(INT32_MAX)) {
            std::fprintf(stderr,
                         "simpatico::codegen: cpp encode: bitpack packed too large (%zu words)\n",
                         spec.buffers[i_pkd].length);
            return -1;
          }

          // Construct the rep.  chunk_min's dtype follows the bitpack
          // channel's element size (from the renderer's emit_bitpack), not
          // the column's original_type.  For the values channel this matches
          // original_type, but for the runs channel (int32 counts) it must
          // be INT32 regardless of the column dtype.
          //
          // The dtype is not cosmetic: describe() derives a channel's serialized
          // length from it as size() * size_of(type), so a dtype narrower than the
          // buffer's real elements truncates the payload. A 16-byte channel with no
          // arm here fell through to INT32 and shipped a quarter of chunk_min and
          // chunk_divisors; decode then read them back as __int128 on a 16-byte
          // stride and reconstructed chunk_min + divisor * residual from garbage.
          // That is invisible to an in-memory roundtrip, which binds these columns
          // by pointer and never consults the dtype -- only a serialized roundtrip
          // (i.e. a spill) sees it.
          const cudf::data_type bp_elem_type =
            bitpack_chunk_min_type(spec.buffers[i_min].elem_size);
          auto mins_col = std::make_unique<cudf::column>(
            bp_elem_type,
            static_cast<cudf::size_type>(num_chunks),
            std::move(bufs[i_min]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          if (!has_divisors) { bufs[i_divs] = rmm::device_buffer(0, stream, mr); }
          auto divs_col = std::make_unique<cudf::column>(
            bp_elem_type,
            static_cast<cudf::size_type>(has_divisors ? num_chunks : 0),
            std::move(bufs[i_divs]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto cnt_col = std::make_unique<cudf::column>(
            cudf::data_type(cudf::type_id::INT32),
            static_cast<cudf::size_type>(num_chunks),
            std::move(bufs[i_cnt]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto bits_col = std::make_unique<cudf::column>(
            cudf::data_type(cudf::type_id::UINT8),
            static_cast<cudf::size_type>(num_chunks),
            std::move(bufs[i_bits]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto pkd_overalloc = std::make_unique<cudf::column>(
            cudf::data_type(cudf::type_id::UINT32),
            static_cast<cudf::size_type>(spec.buffers[i_pkd].length),
            std::move(bufs[i_pkd]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);

          // EAGERLY compact the OverAllocate ``packed`` so every fused subtree's
          // bitpack output is born Compact (dense). The meta columns
          // (chunk_min/count/bits) are stored as-is.
          //
          // FUTURE (plan: drop-overalloc — "sync+scan-halfway"): evaluate
          // doing a sync+scan partway through the encode to obtain the
          // per-chunk offsets + the exact output size, then packing tight
          // directly in the encode kernel, and measure whether that beats
          // this post-encode scan+gather.
          rmm::device_buffer word_offsets;
          auto pkd_col = simpatico::compact_bitpack_packed(*cnt_col,
                                                           *bits_col,
                                                           *pkd_overalloc,
                                                           stride_words,
                                                           live_packed_bytes,
                                                           stream,
                                                           mr,
                                                           word_offsets);
          // compact_bitpack_packed gathers on ``stream``; sync so the dense
          // bytes are safe to read from any stream before the pointer is exposed.
          SIMPATICO_CUDA_CHECK(cudaStreamSynchronize(stream.get()),
                               -1,
                               "cpp encode: bitpack eager-compact sync failed (nid=%d)",
                               node_id);
          auto rep = std::make_unique<simpatico::codegen_fused_representation>(
            simpatico::OpId::Bitpack, original_type, static_cast<cudf::size_type>(num_rows));
          rep->buffers.emplace_back("chunk_min", std::move(mins_col));
          rep->buffers.emplace_back("chunk_count", std::move(cnt_col));
          rep->buffers.emplace_back("chunk_bits", std::move(bits_col));
          rep->buffers.emplace_back("packed", std::move(pkd_col));
          rep->word_offsets = std::move(word_offsets);
          // Trailing, so a reader that knows only the first four still binds them.
          rep->buffers.emplace_back("chunk_divisors", std::move(divs_col));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }

        case cc::OpKind::Delta: {
          const auto i_first = find_buffer_idx(spec.buffers, node_id, "delta_first");
          // delta_first's width follows the rendered buffer, not a blanket
          // original_type — Delta may be nested under a channel with a
          // different width than the column (e.g. rle's always-int32
          // "runs"), same reasoning as the Raw-passthrough fix above.
          const std::int32_t first_elem_size =
            static_cast<std::int32_t>(spec.buffers[i_first].elem_size);
          const cudf::data_type first_elem_type =
            (first_elem_size == static_cast<std::int32_t>(cudf::size_of(original_type)))
              ? original_type
            : (first_elem_size == 8) ? cudf::data_type(cudf::type_id::INT64)
            : (first_elem_size == 1) ? cudf::data_type(cudf::type_id::UINT8)
                                     : cudf::data_type(cudf::type_id::INT32);
          auto first_col = std::make_unique<cudf::column>(
            first_elem_type,
            static_cast<cudf::size_type>(num_chunks),
            std::move(bufs[i_first]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto rep = std::make_unique<simpatico::codegen_fused_representation>(
            simpatico::OpId::Delta, original_type, static_cast<cudf::size_type>(num_rows));
          rep->buffers.emplace_back("delta_first", std::move(first_col));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }

        case cc::OpKind::Rle: {
          const auto i_off = find_buffer_idx(spec.buffers, node_id, "rle_runs_offsets");

          // Kernel pre-staged the buffer as [0, nruns0, nruns1, ...,
          // nruns_{N-1}] of length N+1.  Convert to the decoder's
          // exclusive-prefix layout [0, nruns0, nruns0+nruns1, ...,
          // sum(nruns)] via a single in-place CUB InclusiveSum on the
          // same stream as the encode kernel — no host roundtrip.
          // Decoder contract: the exclusive-prefix runs_offsets layout the
          // decode binder reads as the Rle ``rle_runs_offsets`` slot.
          const std::size_t off_count = static_cast<std::size_t>(num_chunks) + 1;

          std::size_t tmp_bytes = 0;
          if (int rc = simpatico_compute_rle_offsets_inclusive_scan(
                reinterpret_cast<void*>(dev_ptrs[i_off]),
                static_cast<std::int32_t>(off_count),
                /*d_temp_storage=*/nullptr,
                &tmp_bytes,
                /*stream=*/stream.get());
              rc != 0) {
            std::fprintf(stderr,
                         "simpatico::codegen: cpp encode: rle_runs_offsets scan probe "
                         "failed (nid=%d, cudaError=%d)\n",
                         node_id,
                         rc);
            return -1;
          }
          rmm::device_buffer scratch(tmp_bytes, stream, mr);
          if (int rc = simpatico_compute_rle_offsets_inclusive_scan(
                reinterpret_cast<void*>(dev_ptrs[i_off]),
                static_cast<std::int32_t>(off_count),
                tmp_bytes > 0 ? scratch.data() : nullptr,
                &tmp_bytes,
                /*stream=*/stream.get());
              rc != 0) {
            std::fprintf(stderr,
                         "simpatico::codegen: cpp encode: rle_runs_offsets scan run "
                         "failed (nid=%d, cudaError=%d)\n",
                         node_id,
                         rc);
            return -1;
          }

          auto off_col = std::make_unique<cudf::column>(
            cudf::data_type(cudf::type_id::INT32),
            static_cast<cudf::size_type>(off_count),
            std::move(bufs[i_off]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto rep = std::make_unique<simpatico::codegen_fused_representation>(
            simpatico::OpId::Rle, original_type, static_cast<cudf::size_type>(num_rows));
          rep->buffers.emplace_back("rle_runs_offsets", std::move(off_col));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }

        case cc::OpKind::For: {
          // `references` holds num_chunks per-chunk minimums, normally the
          // same dtype as the column — but its width follows the rendered
          // buffer, not a blanket original_type, since For may be nested
          // under a channel with a different width than the column (e.g.
          // rle's always-int32 "runs"), same reasoning as the
          // Raw-passthrough fix above. Buffer layout is flat:
          // references[chunk_id].
          const auto i_refs = find_buffer_idx(spec.buffers, node_id, "references");
          const std::int32_t refs_elem_size =
            static_cast<std::int32_t>(spec.buffers[i_refs].elem_size);
          const cudf::data_type refs_elem_type =
            (refs_elem_size == static_cast<std::int32_t>(cudf::size_of(original_type)))
              ? original_type
            : (refs_elem_size == 8) ? cudf::data_type(cudf::type_id::INT64)
            : (refs_elem_size == 1) ? cudf::data_type(cudf::type_id::UINT8)
                                    : cudf::data_type(cudf::type_id::INT32);
          auto refs_col = std::make_unique<cudf::column>(
            refs_elem_type,
            static_cast<cudf::size_type>(num_chunks),
            std::move(bufs[i_refs]),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
            0);
          auto rep = std::make_unique<simpatico::codegen_fused_representation>(
            simpatico::OpId::For, original_type, static_cast<cudf::size_type>(num_rows));
          rep->buffers.emplace_back("references", std::move(refs_col));
          builder->leaves.emplace(origin.plan_node, std::move(rep));
          break;
        }

        case cc::OpKind::Zigzag:
          // ZigZag rewrote the lane value inline and stored nothing; its child
          // (a fused op or a Raw passthrough) owns the buffers.
          break;

        case cc::OpKind::Raw: {
          // Synthesized Raw passthrough leaf (is_raw_passthrough == true).
          // No PlanTree op node of its own.  The rep is keyed by
          // origin.parent_node in builder->raw_passthrough_leaves; the compress
          // driver parks it in tree.nodes[parent_node].channels under the
          // output path for origin.parent_channel.
          //
          // Two layout families, selected by parent_op:
          //
          //   Fixed-stride ("for", "delta" and "zigzag"): the kernel wrote
          //     data[c*CHUNK + t] for each element t of chunk c.
          //     The offsets buffer holds c*CHUNK for chunk c — a simple stride.
          //     No compaction needed; data and offsets are copied as-is.
          //
          //   Compact ("rle", for both "values" and "runs"): the kernel wrote
          //     data in padded OverAllocate layout; rle_runs_offsets gives the
          //     per-chunk start + total element count, so we scatter → compact
          //     via simpatico_compact_raw_values.
          //
          // Element width/type follow the actual rendered buffer, not a
          // blanket original_type derived from the outer column alone: this
          // node's input may be a channel with a different width than the
          // column (e.g. delta/for nested under rle's always-int32 "runs"
          // channel renders 4-byte elements even when the column is i64/f64).
          // The renderer already resolves each node's own dtype correctly —
          // this mirrors the fix already applied to bitpack's chunk_min
          // above (spec.buffers[i_min].elem_size) instead of re-deriving
          // width from a "is this channel literally named 'runs'" special
          // case plus original_type.

          const bool is_fixed_stride = origin.parent_op != "rle";

          const auto i_data            = find_buffer_idx(spec.buffers, node_id, "data");
          const std::int32_t elem_size = static_cast<std::int32_t>(spec.buffers[i_data].elem_size);
          const cudf::data_type data_elem_type =
            (elem_size == static_cast<std::int32_t>(cudf::size_of(original_type))) ? original_type
            : (elem_size == 8) ? cudf::data_type(cudf::type_id::INT64)
            : (elem_size == 1) ? cudf::data_type(cudf::type_id::UINT8)
                               : cudf::data_type(cudf::type_id::INT32);

          if (is_fixed_stride) {
            // ─── Fixed-stride Raw (FOR deltas / Delta differences / ZigZag codes) ───
            // The kernel wrote data[c*CHUNK + t] and offsets[c] = c*CHUNK.
            const auto i_offs = find_buffer_idx(spec.buffers, node_id, "offsets");

            auto data_col = std::make_unique<cudf::column>(
              data_elem_type,
              static_cast<cudf::size_type>(num_chunks * kChunkSize),
              std::move(bufs[i_data]),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0);
            auto offs_col = std::make_unique<cudf::column>(
              cudf::data_type(cudf::type_id::INT32),
              static_cast<cudf::size_type>(num_chunks + 1),
              std::move(bufs[i_offs]),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0);

            auto rep = std::make_unique<simpatico::codegen_fused_representation>(
              simpatico::OpId::Identity, original_type, static_cast<cudf::size_type>(num_rows));
            rep->buffers.emplace_back("data", std::move(data_col));
            rep->buffers.emplace_back("offsets", std::move(offs_col));
            builder->raw_passthrough_leaves.push_back(
              {origin.parent_node, origin.parent_channel, std::move(rep)});
            break;
          }

          {
            // ─── Compact Raw (RLE values / RLE runs) ──────────
            // Scatter padded OverAllocate → compact using rle_runs_offsets.
            //
            // Locate the parent RLE's node_id by scanning backward: the RLE
            // node could be at index >0 when there is a transformer (e.g.
            // Delta) in front of it in the same fused region.
            std::int32_t rle_node_id = -1;
            for (std::int32_t j = node_id - 1; j >= 0; --j) {
              const simpatico::FusedNodeOrigin& o = head.preorder[j];
              if (!o.is_raw_passthrough && o.node->op == cc::OpKind::Rle &&
                  o.plan_node == origin.parent_node) {
                rle_node_id = j;
                break;
              }
            }
            if (rle_node_id < 0) {
              std::fprintf(stderr,
                           "simpatico::codegen: encode bridge: BUG - cannot find parent RLE "
                           "node in preorder (nid=%d parent_node=%u); preorder may be malformed\n",
                           node_id,
                           static_cast<unsigned>(origin.parent_node));
              return -1;
            }
            const auto i_rle_off = find_buffer_idx(spec.buffers, rle_node_id, "rle_runs_offsets");
            std::int32_t total_runs = 0;
            {
              const CUdeviceptr d_tail =
                dev_ptrs[i_rle_off] + static_cast<CUdeviceptr>(num_chunks) * sizeof(std::int32_t);
              SIMPATICO_CUDA_CHECK(cudaMemcpyAsync(&total_runs,
                                                   reinterpret_cast<const void*>(d_tail),
                                                   sizeof(std::int32_t),
                                                   cudaMemcpyDeviceToHost,
                                                   stream.get()),
                                   -1,
                                   "RLE Raw compact (%s): total_runs DtoH failed",
                                   origin.parent_channel.c_str());
              cudaStreamSynchronize(stream.get());
            }

            rmm::device_buffer compact_buf(
              static_cast<std::size_t>(total_runs) * static_cast<std::size_t>(elem_size),
              stream,
              mr);
            if (total_runs > 0) {
              if (int rc =
                    simpatico_compact_raw_values(reinterpret_cast<const void*>(dev_ptrs[i_data]),
                                                 compact_buf.data(),
                                                 reinterpret_cast<const void*>(dev_ptrs[i_rle_off]),
                                                 num_chunks,
                                                 kChunkSize,
                                                 elem_size,
                                                 stream.get());
                  rc != 0) {
                std::fprintf(
                  stderr,
                  "simpatico::codegen: RLE Raw compact (%s): compact_raw_values failed (%d)\n",
                  origin.parent_channel.c_str(),
                  rc);
                return -1;
              }
              cudaStreamSynchronize(stream.get());
            }

            auto data_col = std::make_unique<cudf::column>(
              data_elem_type,
              static_cast<cudf::size_type>(total_runs),
              std::move(compact_buf),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0);

            const std::size_t offs_bytes =
              static_cast<std::size_t>(num_chunks + 1) * sizeof(std::int32_t);
            rmm::device_buffer offs_buf(offs_bytes, stream, mr);
            SIMPATICO_CUDA_CHECK(cudaMemcpyAsync(offs_buf.data(),
                                                 reinterpret_cast<const void*>(dev_ptrs[i_rle_off]),
                                                 offs_bytes,
                                                 cudaMemcpyDeviceToDevice,
                                                 stream.get()),
                                 -1,
                                 "RLE Raw compact (%s): offsets DtoD failed",
                                 origin.parent_channel.c_str());
            cudaStreamSynchronize(stream.get());
            auto offs_col = std::make_unique<cudf::column>(
              cudf::data_type(cudf::type_id::INT32),
              static_cast<cudf::size_type>(num_chunks + 1),
              std::move(offs_buf),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
              0);

            auto rep = std::make_unique<simpatico::codegen_fused_representation>(
              simpatico::OpId::Identity, original_type, static_cast<cudf::size_type>(num_rows));
            rep->buffers.emplace_back("data", std::move(data_col));
            rep->buffers.emplace_back("offsets", std::move(offs_col));
            builder->raw_passthrough_leaves.push_back(
              {origin.parent_node, origin.parent_channel, std::move(rep)});
          }
          break;
        }

        case cc::OpKind::None:
        default:
          std::fprintf(stderr,
                       "simpatico::codegen: cpp encode: BUG - unexpected op '%s' at node %d "
                       "(extract_fusable_subtree should have filtered)\n",
                       jit::op_kind_name(node.op).c_str(),
                       node_id);
          return -1;
      }
    }

    // The fused region's reps are now in builder.leaves (NodeId-keyed) and
    // builder.raw_passthrough_leaves. Entropy tails / chained steps on this
    // region's boundary outputs are scheduled by the recursive compress walk
    // (CompressWalk::emit_fused_step), not here.
    return 1;
  } catch (const jit::CompileError& e) {
    std::fprintf(stderr,
                 "simpatico::codegen: cpp encode: nvrtc rejected source: %s\n--- log ---\n%s\n",
                 e.what(),
                 e.log.c_str());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "simpatico::codegen: cpp encode: exception: %s\n", e.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr, "simpatico::codegen: cpp encode: unknown exception\n");
    return -1;
  }
}

namespace simpatico {

namespace {

// What the encode kernels read of a column: its storage type, that type's C++ spelling and the
// address of its first value.
struct fused_input {
  cudf::data_type original_type{cudf::type_id::EMPTY};
  const char* cxx_dtype{nullptr};
  std::uintptr_t data_ptr{0};
};

// False, with the reason in `error_out`, for a column type the fused encode does not take.
bool resolve_fused_input(cudf::column_view const& input_col,
                         fused_input& out,
                         std::string* error_out)
{
  // Fixed-point columns are physically their storage integer (DECIMAL32 -> INT32,
  // DECIMAL64 -> INT64); the codecs run losslessly on those bits. We encode/decode
  // as the storage integer and restore the DECIMAL type (and scale) from the stored
  // column dtype at the end of decompress (see apply_stored_dtype).
  const char* dtype             = nullptr;
  cudf::type_id storage_type_id = input_col.type().id();
  switch (input_col.type().id()) {
    case cudf::type_id::INT8: dtype = "int8"; break;
    case cudf::type_id::UINT8: dtype = "uint8"; break;
    case cudf::type_id::INT16: dtype = "int16"; break;
    case cudf::type_id::UINT16: dtype = "uint16"; break;
    case cudf::type_id::INT32: dtype = "int32"; break;
    case cudf::type_id::INT64: dtype = "int64"; break;
    case cudf::type_id::UINT32: dtype = "uint32"; break;
    case cudf::type_id::UINT64: dtype = "uint64"; break;
    case cudf::type_id::FLOAT32: dtype = "float32"; break;
    case cudf::type_id::FLOAT64: dtype = "float64"; break;
    case cudf::type_id::DECIMAL32:
      dtype           = "int32";
      storage_type_id = cudf::type_id::INT32;
      break;
    case cudf::type_id::DECIMAL64:
      dtype           = "int64";
      storage_type_id = cudf::type_id::INT64;
      break;
    // DECIMAL128's storage is __int128, for which cudf has no integer type_id.
    // The storage column therefore stays DECIMAL128 (scale 0 -- the scale is
    // restored from the stored column dtype by apply_stored_dtype, as for the
    // narrower decimals); it is just a 16-byte fixed-width column here.
    case cudf::type_id::DECIMAL128:
      dtype           = "int128";
      storage_type_id = cudf::type_id::DECIMAL128;
      break;
    // Chrono columns are physically their integer storage (DATE32 = days as
    // int32, timestamps/durations as int64); like DECIMAL, encode/decode run
    // on the storage integer and the logical type is restored from the stored
    // column dtype at the end of decompress (apply_stored_dtype).
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::DURATION_DAYS:
      dtype           = "int32";
      storage_type_id = cudf::type_id::INT32;
      break;
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
      dtype           = "int64";
      storage_type_id = cudf::type_id::INT64;
      break;
    default:
      if (error_out)
        *error_out = "non-fusable input dtype (cudf type_id=" +
                     std::to_string(static_cast<int>(input_col.type().id())) + ")";
      return false;
  }
  out.cxx_dtype = dtype_to_cxx(dtype);
  if (out.cxx_dtype == nullptr) return false;  // shouldn't happen, but guard
  out.original_type = cudf::data_type{storage_type_id};
  out.data_ptr      = reinterpret_cast<std::uintptr_t>(
    input_col.head<uint8_t>() + static_cast<std::size_t>(input_col.offset()) *
                                  static_cast<std::size_t>(cudf::size_of(input_col.type())));
  return true;
}

}  // namespace

bool launch_encode_fused_tree(CodegenHead const& head,
                              cudf::column_view const& input_col,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref const& mr,
                              fused_leaf_builder& builder,
                              std::string* error_out,
                              bool defer_completion)
{
  fused_input input;
  if (!resolve_fused_input(input_col, input, error_out)) return false;

  int rc = launch_encode_fused_tree_impl(head,
                                         input.original_type,
                                         input.cxx_dtype,
                                         input_col.size(),
                                         input.data_ptr,
                                         &builder,
                                         stream,
                                         mr,
                                         defer_completion);
  if (rc == 1) return true;
  if (rc == 0) {
    if (error_out) *error_out = "encode declined (non-fusable subtree shape)";
    return false;
  }
  if (error_out) *error_out = "launch_encode_fused_tree failed";
  return false;
}

pending_fused_encode_ptr begin_fused_encode(PlanTree const& tree,
                                            NodeId start_node,
                                            cudf::column_view input_col,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  // Every failure here is left to encode_fused_subtree(), which reports it: what this queued
  // is released in stream order and reads only the caller's column.
  try {
    if (start_node >= tree.nodes.size()) return nullptr;
    auto head = extract_fusable_subtree(tree, start_node, nullptr);
    if (!head.has_value()) return nullptr;
    fused_input input;
    if (!resolve_fused_input(input_col, input, nullptr)) return nullptr;
    auto const num_chunks = fused_chunk_count(input_col.size());
    auto const spec       = cje::render(*head->tree, input.cxx_dtype, num_chunks);
    if (!measurable(*head, spec, num_chunks)) return nullptr;
    auto pending = make_pending_fused_encode(*head,
                                             input.original_type,
                                             input.cxx_dtype,
                                             input_col.size(),
                                             num_chunks,
                                             input.data_ptr,
                                             stream,
                                             mr);
    if (pending->begin() != 1) return nullptr;
    return pending;
  } catch (...) {
    return nullptr;
  }
}

bool encode_fused_subtree(PlanTree const& tree,
                          NodeId start_node,
                          cudf::column_view input_col,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr,
                          fused_leaf_builder& builder,
                          std::string* error_out,
                          CodegenHead* head_out,
                          fused_encode_options options)
{
  if (start_node >= tree.nodes.size()) return false;

  if (options.pending != nullptr) {
    auto& pending = *options.pending;
    fused_input input;
    if (!resolve_fused_input(input_col, input, error_out)) return false;
    if (pending.data_ptr != input.data_ptr || pending.num_rows != input_col.size() ||
        pending.stream.get() != stream.get()) {
      if (error_out) *error_out = "encode_fused_subtree: the pending region is of another column";
      return false;
    }
    if (head_out) *head_out = pending.head;
    int rc = -1;
    try {
      rc = pending.finish(&builder, options.defer_completion);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "simpatico::codegen: cpp encode: exception: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "simpatico::codegen: cpp encode: unknown exception\n");
    }
    if (rc == 1) return true;
    if (error_out) *error_out = "launch_encode_fused_tree failed";
    return false;
  }

  std::string err;
  auto head = extract_fusable_subtree(tree, start_node, &err);
  if (!head.has_value()) {
    if (error_out) *error_out = err;
    return false;  // non-fusable node: caller runs the generic path
  }
  if (head_out) *head_out = *head;

  if (launch_encode_fused_tree(
        *head, input_col, stream, mr, builder, error_out, options.defer_completion)) {
    return true;
  }
  if (error_out && error_out->empty()) *error_out = "encode_fused_subtree failed";
  return false;
}

}  // namespace simpatico
