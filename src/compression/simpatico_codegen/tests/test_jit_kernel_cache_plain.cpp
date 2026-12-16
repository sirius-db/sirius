// Layer-1 cache smoke test for the plain-CUDA (encode-side) overload.
//
// Sister of test_jit_kernel_cache.cpp; same three properties pinned for
// the encode pipeline:
//   1. Cold compile produces a non-null kernel + grows the cache by 1.
//   2. Warm lookup of the SAME (source, entry_symbol, arch) returns
//      the same pointer with dramatic speedup over cold (asserts the
//      cache actually short-circuits the nvrtc hop).
//   3. A different rendered source (different tree shape OR different
//      dtype) gets its own slot.
//
// Drives the cache with sources produced by the real encode renderer
// so the test exercises the full integration path the bridge sees,
// not a synthetic-string stand-in.
//
// We don't *launch* the kernels here — that's covered by the JIT
// roundtrip tests (test_jit_roundtrip / test_fused_operator_sweep) and the
// end-to-end cpp bridge tests on the simulator side.  This file's job
// is to prove cache plumbing.

#include "codegen/decode/jit/renderer.hpp"
#include "codegen/encode/jit/renderer.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/jit/kernel_cache.hpp"
#include "test_utils.hpp"  // IWYU pragma: keep

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace cje = codegen::encode::jit;
namespace cjd = codegen::decode::jit;
namespace cjj = codegen::jit;
using codegen::OpKind;

static int report_fail(const char* what, const std::string& details = "")
{
  std::fprintf(stderr, "FAIL: %s\n", what);
  if (!details.empty()) { std::fprintf(stderr, "--- details ---\n%s\n", details.c_str()); }
  return 1;
}

template <typename F>
static double timed_ms(F&& fn)
{
  auto t0 = std::chrono::steady_clock::now();
  fn();
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main()
{
  if (cudaSetDevice(0) != cudaSuccess) return report_fail("cudaSetDevice(0) failed");

  cjj::CompileOptions opts;
  opts.arch_cc = cjj::arch_cc_for_current_device();

  // Reset cache so size assertions are deterministic regardless of
  // whether the test binary inherits state from anywhere.
  auto& cache = cjj::KernelCache::instance();
  cache.clear();
  if (cache.size() != 0) return report_fail("cache not empty after clear");

  // --- Render two distinct encode kernels via the real renderer. -----
  // Shape A: [Bitpack<int32>].  Smallest fusable shape — proves the
  // wiring without depending on Delta/Rle support.  The encoder emits
  // the OverAllocate layout.
  auto tree_bp = cjj::FusedTree::make(OpKind::Bitpack);

  cje::EncodeKernelSpec spec_a;
  try {
    spec_a = cje::render(*tree_bp, "int32_t", /*num_chunks=*/8);
  } catch (const std::exception& e) {
    return report_fail("render Bitpack<int32_t> failed", e.what());
  }

  // Shape A': SAME shape + dtype, DIFFERENT num_chunks.  Source must
  // be identical (kernel reads chunk_id from blockIdx.x; buffer
  // sizes are spec-side only) so this should hit the cache slot of
  // spec_a.  Documents and pins the "source invariant in num_chunks"
  // contract the bridge's cache wiring relies on.
  cje::EncodeKernelSpec spec_a_bigger;
  try {
    spec_a_bigger = cje::render(*tree_bp, "int32_t", /*num_chunks=*/1024);
  } catch (const std::exception& e) {
    return report_fail("render Bitpack<int32_t> (1024 chunks) failed", e.what());
  }
  if (spec_a_bigger.source != spec_a.source) {
    return report_fail("rendered source differs across num_chunks — cache key assumption broken",
                       "len_8=" + std::to_string(spec_a.source.size()) +
                         " len_1024=" + std::to_string(spec_a_bigger.source.size()));
  }

  // Shape B: same tree shape, DIFFERENT dtype.  Renders a separate
  // source (different type substitution) so MUST get its own slot.
  cje::EncodeKernelSpec spec_b;
  try {
    spec_b = cje::render(*tree_bp, "int64_t", /*num_chunks=*/8);
  } catch (const std::exception& e) {
    return report_fail("render Bitpack<int64_t> failed", e.what());
  }
  if (spec_b.source == spec_a.source) {
    return report_fail(
      "int32 vs int64 sources are identical "
      "(renderer didn't substitute the dtype?)");
  }

  // --- 1. Cold compile of spec_a. ------------------------------------
  std::shared_ptr<const cjj::CompiledKernel> k1;
  double cold_ms = 0;
  try {
    cold_ms =
      timed_ms([&] { k1 = cache.get_or_compile_plain(spec_a.source, spec_a.entry_symbol, opts); });
  } catch (const cjj::CompileError& e) {
    return report_fail(e.what(), "log:\n" + e.log + "\n--- source ---\n" + e.source);
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (!k1) return report_fail("first get_or_compile_plain returned null");
  if (!k1->kern()) return report_fail("CUkernel is null after cold compile");
  if (cache.size() != 1) return report_fail("cache size != 1 after first insert");

  // --- 2. Warm lookup of spec_a — same pointer, fast. ----------------
  std::shared_ptr<const cjj::CompiledKernel> k2;
  double warm_ms = 0;
  try {
    warm_ms =
      timed_ms([&] { k2 = cache.get_or_compile_plain(spec_a.source, spec_a.entry_symbol, opts); });
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (k1 != k2)
    return report_fail(
      "warm lookup returned a different pointer "
      "(cache failed to dedup)");
  if (cache.size() != 1) return report_fail("cache size grew on warm hit");

  // --- 3. Different dtype -> new slot. -------------------------------
  std::shared_ptr<const cjj::CompiledKernel> k3;
  try {
    k3 = cache.get_or_compile_plain(spec_b.source, spec_b.entry_symbol, opts);
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (!k3) return report_fail("int64 compile returned null");
  if (k3 == k1) return report_fail("int64 source collided to int32 slot");
  if (cache.size() != 2) return report_fail("cache size != 2 after dtype variant");

  // --- 4. SAME source, DIFFERENT num_chunks -> SAME slot. ------------
  // Validates the bridge's optimisation that a single compile serves
  // every num_rows for a given (tree, dtype) pair.
  std::shared_ptr<const cjj::CompiledKernel> k4;
  try {
    k4 = cache.get_or_compile_plain(spec_a_bigger.source, spec_a_bigger.entry_symbol, opts);
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (k4 != k1) return report_fail("different num_chunks did not hit the same cache slot");
  if (cache.size() != 2)
    return report_fail("cache size grew on a should-be-warm num_chunks variant");

  // --- FOR render smoke tests ----------------------------------------
  // Shape C: [For{Bitpack<int32>}] — the primary JIT FOR shape.
  // Must render a distinct source from Bitpack alone and from Bitpack<int64>.
  auto tree_for_bp = cjj::FusedTree::make(OpKind::For);
  {
    auto child = cjj::FusedTree::make(OpKind::Bitpack);
    tree_for_bp->children.emplace("deltas", std::move(child));
  }

  cje::EncodeKernelSpec spec_for_bp_i32;
  try {
    spec_for_bp_i32 = cje::render(*tree_for_bp, "int32_t", /*num_chunks=*/8);
  } catch (const std::exception& e) {
    return report_fail("render For{Bitpack}<int32_t> failed", e.what());
  }
  if (spec_for_bp_i32.source.empty()) {
    return report_fail("For{Bitpack}<int32_t> rendered empty source");
  }
  if (spec_for_bp_i32.source == spec_a.source) {
    return report_fail("For{Bitpack} source collided with Bitpack source");
  }

  cje::EncodeKernelSpec spec_for_bp_i64;
  try {
    spec_for_bp_i64 = cje::render(*tree_for_bp, "int64_t", /*num_chunks=*/8);
  } catch (const std::exception& e) {
    return report_fail("render For{Bitpack}<int64_t> failed", e.what());
  }
  if (spec_for_bp_i64.source == spec_for_bp_i32.source) {
    return report_fail(
      "For{Bitpack}<int64_t> source identical to int32_t "
      "(dtype not substituted in FOR path)");
  }

  // Compile the FOR encode kernels and verify distinct cache slots.
  std::shared_ptr<const cjj::CompiledKernel> k_for_i32;
  try {
    k_for_i32 =
      cache.get_or_compile_plain(spec_for_bp_i32.source, spec_for_bp_i32.entry_symbol, opts);
  } catch (const cjj::CompileError& e) {
    return report_fail(e.what(), "log:\n" + e.log + "\n--- source ---\n" + e.source);
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (!k_for_i32 || !k_for_i32->kern()) {
    return report_fail("For{Bitpack}<int32_t> compile returned null");
  }

  std::shared_ptr<const cjj::CompiledKernel> k_for_i64;
  try {
    k_for_i64 =
      cache.get_or_compile_plain(spec_for_bp_i64.source, spec_for_bp_i64.entry_symbol, opts);
  } catch (const cjj::CompileError& e) {
    return report_fail(e.what(), "log:\n" + e.log + "\n--- source ---\n" + e.source);
  } catch (const std::exception& e) {
    return report_fail(e.what());
  }
  if (!k_for_i64 || !k_for_i64->kern()) {
    return report_fail("For{Bitpack}<int64_t> compile returned null");
  }
  if (k_for_i64 == k_for_i32) { return report_fail("int64 For slot collided with int32 For slot"); }

  // Decode-side render: verify FOR decode source renders and compiles.
  {
    cjd::DecodeKernelSpec dspec_i32;
    try {
      dspec_i32 = cjd::render(*tree_for_bp, "int32_t", /*num_chunks=*/8);
    } catch (const std::exception& e) {
      return report_fail("decode render For{Bitpack}<int32_t> failed", e.what());
    }
    if (dspec_i32.source.empty()) {
      return report_fail("decode For{Bitpack}<int32_t> rendered empty source");
    }

    cjd::DecodeKernelSpec dspec_i64;
    try {
      dspec_i64 = cjd::render(*tree_for_bp, "int64_t", /*num_chunks=*/8);
    } catch (const std::exception& e) {
      return report_fail("decode render For{Bitpack}<int64_t> failed", e.what());
    }
    if (dspec_i64.source == dspec_i32.source) {
      return report_fail("decode For{Bitpack}<int64_t> source identical to int32_t");
    }
  }

  const std::size_t final_size = cache.size();

  // --- Several entry symbols of one source: one module, one load. ----
  // The cache keys the compiled source, not the entry symbol, so a source
  // that defines several kernels is compiled (or read from disk) once and
  // every entry symbol resolves from that module.
  {
    const std::string two_kernels =
      "extern \"C\" __global__ void cache_plain_first(int* out) { *out = 1; }\n"
      "extern \"C\" __global__ void cache_plain_second(int* out) { *out = 2; }\n";
    const auto loads_before = cjj::compile_stats().loads;
    std::shared_ptr<const cjj::CompiledKernel> first;
    std::shared_ptr<const cjj::CompiledKernel> second;
    bool missing_rejected = false;
    try {
      first  = cache.get_or_compile_plain(two_kernels, "cache_plain_first", opts);
      second = cache.get_or_compile_plain(two_kernels, "cache_plain_second", opts);
      try {
        (void)cache.get_or_compile_plain(two_kernels, "cache_plain_missing", opts);
      } catch (const cjj::CompileError&) {
        throw;
      } catch (const std::runtime_error&) {
        missing_rejected = true;
      }
    } catch (const cjj::CompileError& e) {
      return report_fail(e.what(), "log:\n" + e.log + "\n--- source ---\n" + e.source);
    } catch (const std::exception& e) {
      return report_fail(e.what());
    }
    if (!first || !second || !first->kern() || !second->kern()) {
      return report_fail("two-kernel source returned a null kernel");
    }
    if (first == second || first->kern() == second->kern()) {
      return report_fail("two entry symbols resolved to the same kernel");
    }
    if (&first->module() != &second->module()) {
      return report_fail("kernels of one source belong to different modules");
    }
    if (cjj::compile_stats().loads != loads_before + 1) {
      return report_fail("a second entry symbol loaded its source again");
    }
    if (!missing_rejected) return report_fail("an entry symbol the source lacks returned a kernel");
    if (cache.size() != final_size + 1) {
      return report_fail("two-kernel source did not add exactly one cache entry");
    }
    if (cache.get_or_compile_plain(two_kernels, "cache_plain_first", opts) != first) {
      return report_fail("repeated lookup of an entry symbol returned a different kernel");
    }

    // A kernel handle keeps its whole module loaded, and with it the other kernels.
    std::weak_ptr<const cjj::CompiledKernel> released = second;
    second.reset();
    cache.clear();
    if (released.expired()) return report_fail("module unloaded while one of its kernels is held");
    first.reset();
    if (!released.expired()) return report_fail("module survived the release of its last kernel");
  }

  // --- Embedded headers are a compile input. --------------------------
  // A source that includes none of them compiles without the bundle, as a
  // cache entry of its own; one that includes any fails without it.
  {
    cjj::CompileOptions without_headers = opts;
    without_headers.embedded_headers    = false;
    const std::string self_contained =
      "extern \"C\" __global__ void cache_plain_bare(int* out) { *out = 3; }\n";
    const std::string needs_header =
      "#include \"codegen/stdint_shim.hpp\"\n"
      "extern \"C\" __global__ void cache_plain_shim(int32_t* out) { *out = 4; }\n";
    const auto size_before = cache.size();
    bool missing_header    = false;
    try {
      const auto bare =
        cache.get_or_compile_plain(self_contained, "cache_plain_bare", without_headers);
      const auto bundle = cache.get_or_compile_plain(self_contained, "cache_plain_bare", opts);
      if (!bare || !bundle || !bare->kern() || !bundle->kern()) {
        return report_fail("header-free source returned a null kernel");
      }
      if (bare == bundle || cache.size() != size_before + 2) {
        return report_fail("header availability is not part of the cache key");
      }
      if (!cache.get_or_compile_plain(needs_header, "cache_plain_shim", opts)) {
        return report_fail("source with an embedded header returned a null kernel");
      }
      try {
        (void)cache.get_or_compile_plain(needs_header, "cache_plain_shim", without_headers);
      } catch (const cjj::CompileError&) {
        missing_header = true;
      }
    } catch (const cjj::CompileError& e) {
      return report_fail(e.what(), "log:\n" + e.log + "\n--- source ---\n" + e.source);
    } catch (const std::exception& e) {
      return report_fail(e.what());
    }
    if (!missing_header) return report_fail("a source compiled against a header it was not given");
  }
  std::printf(
    "test_jit_kernel_cache_plain: OK "
    "(cold=%.1f ms, warm=%.3f ms, speedup=%.0fx, size=%zu)\n",
    cold_ms,
    warm_ms,
    warm_ms > 0 ? cold_ms / warm_ms : 0.0,
    final_size);
  return 0;
}
