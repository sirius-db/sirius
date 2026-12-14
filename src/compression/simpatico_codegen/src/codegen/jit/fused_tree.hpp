// Runtime FusedTree IR.  Used by callers (beam-search explorer, DSL
// parser, Rust FFI) to describe a compression-tree shape at runtime;
// the encode/decode JIT renderers (`encode/jit/renderer.cpp`,
// `decode/jit/renderer.cpp`) walk it and emit plain CUDA source text,
// which is then compiled at runtime via NVRTC and cached by shape (see
// `KernelCache` in `kernel_cache.hpp`, keyed on compilation inputs).
// The beam-search explorer enumerates hundreds
// of thousands of candidate shapes, so this has to be a runtime value
// rather than a compile-time template instantiation per shape.
//
// Determinism contract: `children` is `std::map` so iteration yields
// lex-sorted key order.  Two structurally equal trees therefore
// produce byte-identical rendered output, which is what the cubin
// cache hashes on.
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace codegen {

enum class OpKind : int { Bitpack, For, Delta, Rle, Raw, Zigzag, None };

inline constexpr int kChunkSize = 1024;
inline constexpr int kTBSize    = 128;

// Bitpack's live packed-word count is summed into a `lw_shards` slab of
// kBitpackLiveWordShards uint32 counters, one every kBitpackLiveWordShardStride
// words (128 bytes, so each shard has its own L2 line); chunk c adds to shard
// c % kBitpackLiveWordShards. The renderer sizes the slab and emits the atomicAdd
// from these; the host reads the shards back with the same stride.
inline constexpr std::size_t kBitpackLiveWordShards      = 16;
inline constexpr std::size_t kBitpackLiveWordShardStride = 32;
static_assert((kBitpackLiveWordShards & (kBitpackLiveWordShards - 1)) == 0,
              "the kernel picks a shard with a mask");
// Word 1 of the slab is not a counter: a chunk whose folded-in divisor is not 1 sets it,
// and the host drops the `chunk_divisors` channel of a Bitpack that never set it.
inline constexpr std::size_t kBitpackDivisorFlagWord = 1;
static_assert(kBitpackDivisorFlagWord % kBitpackLiveWordShardStride != 0,
              "the divisor flag must not alias a shard counter");

inline constexpr int32_t num_chunks_for(int64_t n) noexcept
{
  int64_t nc = (n + kChunkSize - 1) / kChunkSize;
  return static_cast<int32_t>(nc < 1 ? 1 : nc);
}

}  // namespace codegen

namespace codegen::jit {

struct FusedTree {
  OpKind op{OpKind::None};

  // Named child branches keyed by output-port name ("values", "runs").
  // Shared-ownership so callers can reuse subtrees across multiple
  // FusedTrees without copying (the same subtree can appear in more
  // than one place).
  std::map<std::string, std::shared_ptr<FusedTree>> children;

  // Bitpack only: the encoder detects a per-chunk divisor of the residuals. Without it
  // every chunk's divisor is 1 and the detection code is not emitted.
  bool bitpack_gcd = false;

  bool is_leaf() const noexcept { return children.empty(); }

  static std::shared_ptr<FusedTree> make(OpKind op)
  {
    auto t = std::make_shared<FusedTree>();
    t->op  = op;
    return t;
  }

  static std::shared_ptr<FusedTree> make(OpKind op,
                                         std::map<std::string, std::shared_ptr<FusedTree>> children)
  {
    auto t      = std::make_shared<FusedTree>();
    t->op       = op;
    t->children = std::move(children);
    return t;
  }
};

// Equal for structurally equal trees, however allocated.
inline void append_tree_shape(std::string& key, FusedTree const& node)
{
  key += std::to_string(static_cast<int>(node.op));
  if (node.bitpack_gcd) key += 'g';
  key += '(';
  for (auto const& [port, child] : node.children) {
    key += port;
    key += '=';
    append_tree_shape(key, *child);
    key += ';';
  }
  key += ')';
}

// Human-readable op tag for diagnostics (error messages).
inline std::string op_kind_name(OpKind op)
{
  switch (op) {
    case OpKind::Bitpack: return "BITPACK";
    case OpKind::For: return "FOR";
    case OpKind::Delta: return "DELTA";
    case OpKind::Rle: return "RLE";
    case OpKind::Raw: return "RAW";
    case OpKind::Zigzag: return "ZIGZAG";
    case OpKind::None: return "NONE";
  }
  return "UNKNOWN";
}

// Thrown when a renderer rejects a tree shape (an op it can't emit). Distinct
// from CompileError (nvrtc) so call sites can tell "shape not supported yet"
// from "shape rendered but the source didn't compile". Shared by the encode and
// decode renderers.
struct RenderError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------
// Buffer contract between the JIT encoder and decoder: a tree-wide set of
// device buffers keyed by "<node_id>.<field_name>". The encoder produces them;
// the decoder binds them by the same key.
// ---------------------------------------------------------------------------

struct LabeledBuffer {
  const void* ptr{nullptr};  // device pointer
  std::size_t length{0};     // in elements
  std::size_t elem_size{0};  // bytes per element
};

using LabeledBuffers = std::unordered_map<std::string, LabeledBuffer>;

// Key construction shared by producer and consumer.
inline std::string buffer_key(int32_t node_id, std::string_view field_name)
{
  std::string out;
  out.reserve(field_name.size() + 8);
  out.append(std::to_string(node_id));
  out.push_back('.');
  out.append(field_name);
  return out;
}

}  // namespace codegen::jit
