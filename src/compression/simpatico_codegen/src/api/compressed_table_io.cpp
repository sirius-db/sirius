// SPDX-License-Identifier: Apache-2.0
//
// C++-native .hpln write/read for compressed_table.
// See compressed_table_io.hpp for the on-disk layout.

#include "api/compressed_table_io.hpp"

#include "api/chunk_decode.hpp"
#include "codegen/device_buffer.hpp"
#include "codegen/plan/operator_registry.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/representation.hpp"
#include "codegen/util/cuda_check.hpp"
#include "codegen/util/nvtx.hpp"
#include "util/host_observation.hpp"
#include "util/nvcomp_payload_format.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <rmm/aligned.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

// Implemented in bridge/offsets_cumsum.cu.
extern "C" int simpatico_check_bp_offsets(const void* d_chunk_count_v,
                                          void* d_chunk_bits_v,
                                          std::int32_t num_chunks,
                                          void* d_bp_offsets_v,
                                          std::int64_t packed_words,
                                          std::uint64_t* mismatch,
                                          void* stream_v);

namespace simpatico {
namespace {

// ---------------------------------------------------------------------------
// LE binary helpers — std::bit_cast (C++20); asserts little-endian platform.
// ---------------------------------------------------------------------------
static_assert(std::endian::native == std::endian::little, "LE-only serialization");

template <typename T>
static void push_le(std::vector<std::uint8_t>& v, T x)
{
  auto b = std::bit_cast<std::array<std::uint8_t, sizeof(T)>>(x);
  v.insert(v.end(), b.begin(), b.end());
}

static void push_str16(std::vector<std::uint8_t>& v, std::string const& s)
{
  push_le(v, static_cast<std::uint16_t>(s.size()));
  v.insert(v.end(), s.begin(), s.end());
}

struct Reader {
  const std::uint8_t* p = nullptr;
  std::size_t rem       = 0;

  bool read(void* dst, std::size_t n)
  {
    if (n > rem) return false;
    std::memcpy(dst, p, n);
    p += n;
    rem -= n;
    return true;
  }

  template <typename T>
  bool read_le(T& x)
  {
    std::array<std::uint8_t, sizeof(T)> b;
    if (!read(b.data(), sizeof(T))) return false;
    x = std::bit_cast<T>(b);
    return true;
  }

  bool read_str16(std::string& s)
  {
    std::uint16_t len;
    if (!read_le(len)) return false;
    if (len > rem) return false;
    s.assign(reinterpret_cast<const char*>(p), len);
    p += len;
    rem -= len;
    return true;
  }
};

// ---------------------------------------------------------------------------
// leaf_meta_v ↔ binary encoding
// meta_kind tags: 0=none 1=alp_rd 2=ans 3=bitcomp 4=cascaded 5=snappy 6=lz4 7=deflate
// 8=onpair
// ---------------------------------------------------------------------------
enum : std::uint8_t {
  META_NONE     = 0,
  META_ALP_RD   = 1,
  META_ANS      = 2,
  META_BITCOMP  = 3,
  META_CASCADED = 4,
  META_SNAPPY   = 5,
  META_LZ4      = 6,
  META_DEFLATE  = 7,
  META_ONPAIR   = 8,
};

static void push_meta(std::vector<std::uint8_t>& v, leaf_meta_v const& m)
{
  struct Visitor {
    std::vector<std::uint8_t>& v;
    void operator()(leaf_meta::none const&) { push_le(v, META_NONE); }
    void operator()(leaf_meta::alp_rd const& a)
    {
      push_le(v, META_ALP_RD);
      push_le(v, a.right_bw);
    }
    void operator()(leaf_meta::ans const& a)
    {
      push_le(v, META_ANS);
      push_le(v, a.uncompressed_size);
      push_le(v, a.original_type_id);
      push_le(v, a.payload_format);
    }
    void operator()(leaf_meta::bitcomp const& b)
    {
      push_le(v, META_BITCOMP);
      push_le(v, b.uncompressed_size);
      push_le(v, b.original_type_id);
      push_le(v, b.algorithm);
    }
    void operator()(leaf_meta::nvcomp_cascaded const& c)
    {
      push_le(v, META_CASCADED);
      push_le(v, c.uncompressed_size);
      push_le(v, c.original_type_id);
      push_le(v, c.num_deltas);
      push_le(v, c.num_RLEs);
      push_le(v, c.use_bp);
      push_le(v, c.payload_format);
    }
    void operator()(leaf_meta::snappy const& s)
    {
      push_le(v, META_SNAPPY);
      push_le(v, s.uncompressed_size);
      push_le(v, s.original_type_id);
    }
    void operator()(leaf_meta::lz4 const& l)
    {
      push_le(v, META_LZ4);
      push_le(v, l.uncompressed_size);
      push_le(v, l.original_type_id);
    }
    void operator()(leaf_meta::deflate const& d)
    {
      push_le(v, META_DEFLATE);
      push_le(v, d.uncompressed_size);
      push_le(v, d.original_type_id);
    }
    void operator()(leaf_meta::onpair const& o)
    {
      push_le(v, META_ONPAIR);
      push_le(v, o.uncompressed_size);
      push_le(v, o.original_type_id);
      push_le(v, o.original_scale);
      push_le(v, o.n_tokens);
      push_le(v, o.code_bits);
      push_le(v, o.w);
      push_le(v, o.string_aligned);
    }
  };
  std::visit(Visitor{v}, m);
}

static bool read_meta(Reader& r, leaf_meta_v& out)
{
  std::uint8_t mk;
  if (!r.read_le(mk)) return false;
  switch (mk) {
    case META_NONE: out = leaf_meta::none{}; return true;
    case META_ALP_RD: {
      std::uint8_t rbw;
      if (!r.read_le(rbw)) return false;
      out = leaf_meta::alp_rd{rbw};
      return true;
    }
    case META_ANS: {
      leaf_meta::ans a;
      if (!r.read_le(a.uncompressed_size) || !r.read_le(a.original_type_id) ||
          !r.read_le(a.payload_format))
        return false;
      out = a;
      return true;
    }
    case META_BITCOMP: {
      leaf_meta::bitcomp b;
      if (!r.read_le(b.uncompressed_size) || !r.read_le(b.original_type_id) ||
          !r.read_le(b.algorithm))
        return false;
      out = b;
      return true;
    }
    case META_CASCADED: {
      std::uint64_t us;
      std::int32_t ti, num_deltas, nr, bp;
      std::uint8_t payload_format;
      if (!r.read_le(us) || !r.read_le(ti) || !r.read_le(num_deltas) || !r.read_le(nr) ||
          !r.read_le(bp) || !r.read_le(payload_format))
        return false;
      out = leaf_meta::nvcomp_cascaded{us, ti, num_deltas, nr, bp, payload_format};
      return true;
    }
    case META_SNAPPY: {
      std::uint64_t us;
      std::int32_t ti;
      if (!r.read_le(us) || !r.read_le(ti)) return false;
      out = leaf_meta::snappy{us, ti};
      return true;
    }
    case META_LZ4: {
      std::uint64_t us;
      std::int32_t ti;
      if (!r.read_le(us) || !r.read_le(ti)) return false;
      out = leaf_meta::lz4{us, ti};
      return true;
    }
    case META_DEFLATE: {
      std::uint64_t us;
      std::int32_t ti;
      if (!r.read_le(us) || !r.read_le(ti)) return false;
      out = leaf_meta::deflate{us, ti};
      return true;
    }
    case META_ONPAIR: {
      leaf_meta::onpair o;
      if (!r.read_le(o.uncompressed_size) || !r.read_le(o.original_type_id) ||
          !r.read_le(o.original_scale) || !r.read_le(o.n_tokens) || !r.read_le(o.code_bits) ||
          !r.read_le(o.w) || !r.read_le(o.string_aligned))
        return false;
      out = o;
      return true;
    }
    default: return false;
  }
}

// ---------------------------------------------------------------------------
// rep_from_leaf_desc: per-kind rep factory
// ---------------------------------------------------------------------------

// A Bitpack leaf's extra buffer: the encoder's per-chunk word offsets, which the reader hands to
// the rep so each decode skips its offsets scan.
static constexpr std::string_view kWordOffsetsBuffer = "word_offsets";

// `fill(i, dst_device, size, stream)` copies buffer i's `size` bytes into the
// pre-allocated device pointer `dst_device`. It abstracts the byte source so the
// same reconstruction serves both the file reader (contiguous host payload) and
// the in-memory reader (a caller-owned, possibly multi-block pinned payload).
using leaf_buffer_fill =
  std::function<void(std::size_t i, void* dst_device, std::size_t size, ::cuda::stream_ref)>;

// Logical bytes of one reconstructed leaf channel, including any decode guard words.
static std::uint64_t leaf_data_bytes(std::uint8_t type_tag, std::uint64_t num_rows)
{
  cudf::data_type const dt = tag_to_dtype(type_tag);
  auto const width         = static_cast<std::uint64_t>(cudf::size_of(dt));
  return num_rows * width;
}

// CUDA byte buffers round allocation requests up to their requested alignment.
static std::uint64_t leaf_alloc_bytes(std::uint8_t type_tag, std::uint64_t num_rows)
{
  auto const bytes = leaf_data_bytes(type_tag, num_rows);
  if constexpr (std::is_same_v<column_data_buffer, rmm::device_buffer>) {
    return bytes;
  } else {
    return rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  }
}

// Hands out one fixed slice of a resident payload and frees nothing: the payload's owner does.
class payload_slice_resource {
 public:
  payload_slice_resource(void* slice, std::size_t bytes) : slice_{slice}, bytes_{bytes} {}

  [[nodiscard]] void* allocate(::cuda::stream_ref, std::size_t bytes, std::size_t = 0)
  {
    return take(bytes);
  }
  void deallocate(::cuda::stream_ref, void*, std::size_t, std::size_t = 0) noexcept {}
  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t = 0) { return take(bytes); }
  void deallocate_sync(void*, std::size_t, std::size_t = 0) noexcept {}

  [[nodiscard]] bool operator==(payload_slice_resource const& other) const noexcept
  {
    return slice_ == other.slice_ && bytes_ == other.bytes_;
  }

  friend void get_property(payload_slice_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  [[nodiscard]] void* take(std::size_t bytes) const
  {
    if (bytes == 0) { return nullptr; }
    // A CUDA byte buffer asks for its size rounded up to its alignment, of which it uses only
    // its size.
    if (bytes > rmm::align_up(bytes_, rmm::CUDA_ALLOCATION_ALIGNMENT)) { throw std::bad_alloc(); }
    return slice_;
  }

  void* slice_;
  std::size_t bytes_;
};

// The @p bytes of @p resident at @p offset, as a buffer over them in place, if it holds them at
// the alignment a fresh allocation would have.
template <typename Buffer = column_data_buffer>
static std::optional<Buffer> place_in_resident(resident_payload const& resident,
                                               std::uint64_t offset,
                                               std::size_t bytes,
                                               ::cuda::stream_ref stream)
{
  if (resident.data == nullptr || bytes == 0 || offset % payload_buffer_alignment != 0 ||
      offset > resident.size || bytes > resident.size - offset) {
    return std::nullopt;
  }
  auto* const slice = static_cast<std::byte*>(resident.data) + offset;
  return make_column_data_buffer_from<Buffer>(bytes, stream, payload_slice_resource{slice, bytes});
}

// The device columns of @p ld's buffers, allocated from @p leaf_mr (the enumerated leaf
// buffers, which a caller may want placed in a dedicated arena/slab) and filled from the
// payload, or built in place over @p resident where it holds them. Any codec decode scratch
// allocated below the leaf level goes through the decode's own resource instead, so leaf
// placement stays exact.
static std::vector<std::unique_ptr<cudf::column>> make_leaf_columns(
  leaf_desc const& ld,
  std::vector<std::uint64_t> const& offsets,
  leaf_buffer_fill const& fill,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref leaf_mr,
  resident_payload const& resident)
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.reserve(ld.buffers.size());
  for (std::size_t i = 0; i < ld.buffers.size(); ++i) {
    auto const& bd = ld.buffers[i];
    if (bd.num_rows > static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max())) {
      throw std::invalid_argument("read: leaf row count exceeds the column size limit");
    }
    auto const num_rows   = static_cast<cudf::size_type>(bd.num_rows);
    cudf::data_type dt    = tag_to_dtype(bd.type_tag);
    auto const data_bytes = static_cast<std::size_t>(leaf_data_bytes(bd.type_tag, bd.num_rows));
    auto placed           = bd.size_bytes > 0 && bd.size_bytes <= data_bytes
                              ? place_in_resident(resident, offsets[i], data_bytes, stream)
                              : std::nullopt;
    // Decode kernels vector-load even byte-typed leaves; retain their allocation alignment.
    auto col = std::make_unique<cudf::column>(
      dt,
      num_rows,
      placed ? std::move(*placed) : make_column_data_buffer(data_bytes, stream, leaf_mr),
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, leaf_mr),
      0);
    if (bd.size_bytes > 0 && !placed) {
      fill(i, col->mutable_view().head<void>(), static_cast<std::size_t>(bd.size_bytes), stream);
    }
    cols.push_back(std::move(col));
  }
  return cols;
}

// Check the word offsets @p rep was read with against its chunk_count, chunk_bits and packed
// buffers on @p stream, where its buffers are filled, giving each chunk that fails width 0 and base
// 0 so a decode of it reads no further than the packed guard words, and record the result for each
// decode that uses them. Offsets it cannot check, those of a rep whose metadata another node
// decodes, are dropped, so its decodes derive them.
static void check_stored_word_offsets(codegen_fused_representation& rep,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr)
{
  auto const buffer = [&](std::string_view name) -> cudf::column* {
    for (auto const& [n, col] : rep.buffers)
      if (n == name) return col.get();
    return nullptr;
  };
  auto const* const counts = buffer("chunk_count");
  auto* const bits         = buffer("chunk_bits");
  auto const* const packed = buffer("packed");
  if (counts == nullptr || bits == nullptr || packed == nullptr ||
      cudf::size_of(counts->type()) != sizeof(std::int32_t) ||
      cudf::size_of(bits->type()) != sizeof(std::uint8_t) || bits->size() < counts->size() ||
      rep.word_offsets.size() !=
        (static_cast<std::size_t>(counts->size()) + 1) * sizeof(std::int32_t)) {
    rep.word_offsets = rmm::device_buffer{0, stream, mr};
    return;
  }
  auto const packed_words = static_cast<std::int64_t>(packed->size()) *
                              cudf::size_of(packed->type()) /
                              static_cast<std::int64_t>(sizeof(std::uint32_t)) -
                            static_cast<std::int64_t>(kBitpackGuardWords);
  if (packed_words < 0) {
    throw std::runtime_error("read: a bitpack packed buffer is shorter than its guard words");
  }
  rep.word_offsets_mismatch = rmm::device_buffer(sizeof(std::uint64_t), stream, mr);
  throw_if_cuda_error(
    cudaMemsetAsync(rep.word_offsets_mismatch.data(), 0, sizeof(std::uint64_t), stream.get()),
    "read: clear the word offsets check");
  auto const rc =
    simpatico_check_bp_offsets(counts->view().head(),
                               bits->mutable_view().head(),
                               counts->size(),
                               rep.word_offsets.data(),
                               packed_words,
                               static_cast<std::uint64_t*>(rep.word_offsets_mismatch.data()),
                               stream.get());
  if (rc != 0) {
    throw std::runtime_error("read: word offsets check failed (cudaError=" + std::to_string(rc) +
                             ")");
  }
}

// The rep of @p ld over @p cols, its buffers' columns from make_leaf_columns, whose fills
// must already be ordered before @p stream's work: a codec's rep may read its buffers while
// it is built.
static std::unique_ptr<compressed_representation> rep_from_leaf_desc(
  leaf_desc const& ld,
  std::vector<std::unique_ptr<cudf::column>> cols,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* err)
{
  auto const& bufs = ld.buffers;

  // Delta, Rle, For, Zigzag and Bitpack are codegen-only operators: encode always
  // produces a JIT codegen_fused_representation carrying the fused region's
  // manifest buffers, so their leaves are reconstructed unconditionally as a fused
  // rep. num_rows -- the node's own output length, round-tripped in leaf_desc --
  // drives the codegen decode grid (for Bitpack it is not derivable from any
  // buffer, since chunk_min/count/bits are per-chunk and packed is words).
  const cudf::size_type node_rows = static_cast<cudf::size_type>(ld.num_rows);
  auto make_fused_rep             = [&](OpId op_id) {
    auto rep =
      std::make_unique<codegen_fused_representation>(op_id, tag_to_dtype(ld.type_tag), node_rows);
    for (std::size_t i = 0; i < bufs.size(); ++i) {
      if (op_id == OpId::Bitpack && bufs[i].name == kWordOffsetsBuffer) {
        rep->word_offsets = to_rmm_device_buffer(std::move(*cols[i]->release().data), stream, mr);
        continue;
      }
      rep->buffers.emplace_back(bufs[i].name, std::move(cols[i]));
    }
    if (rep->word_offsets.size() != 0) { check_stored_word_offsets(*rep, stream, mr); }
    return std::unique_ptr<compressed_representation>(std::move(rep));
  };

  if (ld.kind == OpId::Delta || ld.kind == OpId::Rle || ld.kind == OpId::For ||
      ld.kind == OpId::Zigzag || ld.kind == OpId::Bitpack) {
    return make_fused_rep(ld.kind);
  }
  if (ld.kind == OpId::Identity) {
    bool is_fused = !(bufs.size() == 1 && bufs[0].name == "data");
    if (is_fused) return make_fused_rep(ld.kind);
  }

  // All other kinds (and non-fused identity): route through reconstruct_representation.
  if (ld.kind == OpId::Unknown) {
    if (err) *err = "rep_from_leaf_desc: unknown leaf kind in file";
    return nullptr;
  }
  std::string_view cname = op_info(ld.kind).name;
  if (cname.empty()) {
    if (err)
      *err = "rep_from_leaf_desc: unsupported kind " + std::to_string(static_cast<int>(ld.kind));
    return nullptr;
  }
  std::vector<std::string> names;
  names.reserve(bufs.size());
  for (auto const& buf : bufs) {
    names.push_back(buf.name);
  }
  return reconstruct_representation(
    std::string(cname), names, std::move(cols), stream, mr, err, ld.meta);
}

// Payload layout identifier. A reader accepts only an exact match (parse_hpln_header),
// so this must advance whenever the meaning of the serialized bytes changes — including
// changes that keep every field in place but reinterpret one, which no structural check
// downstream could catch.
//
// 11: a Bitpack "packed" buffer counts its decode gather guard words in num_rows, so the
//     stored word count is what the reader allocates and the guard needs no read-side
//     reconstruction (see compact_bitpack_packed).
//
// 12: a per-column validity sidecar record sits beside each column's plan tree (see
//     push_validity), so a nullable column compresses instead of falling back.
//
// 13: a Bitpack "packed" buffer carries five decode guard words rather than three,
//     because the 128-bit gather spans five uint32 words. The count is part of the
//     buffer's num_rows, so a v12 payload read with a v13 decoder would over-read.
//
// 14: ANS and Cascaded leaf metadata explicitly records the nvCOMP payload format.
//     File layout and codec compatibility can now evolve independently.
//
// 15: a ZigZag output no fused op consumes is stored like Delta's and FOR's, as a Raw
//     passthrough {data, offsets} parked on the ZigZag node, instead of as a "zigzag"
//     buffer on the ZigZag node's own rep.
//
// 16: Bitpack carries a trailing `chunk_divisors` channel (the folded-in common
//     divisor), decoded as chunk_min + divisor * residual. Buffers bind by name, so a
//     v15 reader would load the channel, never apply it, and silently decode wrong
//     values; the exact version match is what makes it reject the payload instead.
//
// 17: an OnPair leaf (META_ONPAIR) records its uncompressed size, original type and
//     decimal scale, code count and width, dictionary plane layout and whether it is
//     string-aligned.
//
// 18: a `dictionary` node records its key width hint, longest key and decoded chars, so
//     neither the reader nor the small-dictionary decode reads key offsets back. An `alp_rd`
//     node records its right-part bit width, 0 when unknown, so its rebuild reads none back. A
//     Bitpack leaf may carry a trailing `word_offsets` buffer, its chunks' word offsets. Every
//     payload buffer starts at a multiple of payload_buffer_alignment, so a reader can use the
//     payload in place.
//
// 19: a column dtype may be DICTIONARY32 (type tag 25), a dictionary-encoded string
//     column whose plan is rooted at `dictionary`; it decodes back to DICTIONARY32.
static constexpr std::uint8_t kVersion = 19;

// Per-column validity record, written right after num_rows:
//
//   kind (uint8)                        [validity_kind]
//   if kind != all_valid: null_count (int64 LE)
//   if kind == mask:      size_bytes (uint64 LE) + payload_offset (uint64 LE)
//
// An all-valid column costs exactly one byte, and an all-null one costs nine
// with no payload at all -- only a genuinely mixed column pays for a bitmask.
// The mask is appended to the payload region like any leaf buffer, so callers
// that stage the payload themselves need no special case for it.

// Parsed form of a column record's validity; the mask bytes are pulled from the payload
// later (reconstruct_from_records), like every leaf buffer.
struct ValidityRecord {
  validity_kind kind           = validity_kind::all_valid;
  std::int64_t null_count      = 0;
  std::uint64_t size_bytes     = 0;
  std::uint64_t payload_offset = 0;
};

// Inverse of push_validity. Returns false on a truncated or unknown record.
static bool read_validity(Reader& r, ValidityRecord& v)
{
  std::uint8_t k;
  if (!r.read_le(k)) return false;
  if (k > static_cast<std::uint8_t>(validity_kind::mask)) return false;
  v.kind = static_cast<validity_kind>(k);
  if (v.kind == validity_kind::all_valid) return true;

  if (!r.read_le(v.null_count)) return false;
  if (v.kind != validity_kind::mask) return true;

  return r.read_le(v.size_bytes) && r.read_le(v.payload_offset);
}

// Serialize one node's structure (op, bitjoin params, edges, output names).
// Other ops carry their params in the op name, so only bitjoin needs attrs.
static void push_node(std::vector<std::uint8_t>& hdr, PlanNode const& node)
{
  push_str16(hdr, node.op);
  if (node.attrs.bitjoin.has_value()) {
    auto const& bj = *node.attrs.bitjoin;
    // Flags are read back as std::uint8_t — write them at that exact width.
    // (push_le deduces T from the argument, so a bare `1`/`0` would emit a
    // 4-byte int and desync the reader.)
    push_le(hdr, std::uint8_t{1});
    push_le(hdr, dtype_to_tag(bj.output_type));
    push_le(hdr, static_cast<std::uint16_t>(bj.inputs.size()));
    for (auto const& in : bj.inputs) {
      push_le(hdr, in.node);
      push_str16(hdr, in.channel);
      push_le(hdr, static_cast<std::uint8_t>(in.range.has_value() ? 1 : 0));
      if (in.range.has_value()) {
        push_le(hdr, in.range->first);
        push_le(hdr, in.range->second);
      }
    }
  } else {
    push_le(hdr, std::uint8_t{0});
  }
  push_le(hdr, static_cast<std::uint16_t>(node.children.size()));
  for (auto const& e : node.children) {
    push_str16(hdr, e.channel);
    push_le(hdr, e.child);
  }
  push_le(hdr, static_cast<std::uint16_t>(node.output_names.size()));
  for (auto const& n : node.output_names)
    push_str16(hdr, n);
  if (op_id_from_name(node.op) == OpId::Dictionary) {
    push_le(hdr, node.dictionary_key_width_hint);
    push_le(hdr, node.dictionary_max_key_bytes);
    push_le(hdr, node.dictionary_decoded_chars);
  }
  if (op_id_from_name(node.op) == OpId::AlpRd) {
    auto const* m = std::get_if<leaf_meta::alp_rd>(&node.meta);
    push_le(hdr, m ? m->right_bw : std::uint8_t{0});
  }
}

// Inverse of push_node. output_paths mirror output_names as the node-local
// channel key; bitjoin input arity/ranges live on the bitjoin attrs, and each
// node's structural input_sources are rebuilt by compute_input_sources after
// the whole tree is read.
static bool read_node(Reader& r, PlanNode& node)
{
  if (!r.read_str16(node.op)) return false;
  std::uint8_t is_bitjoin;
  if (!r.read_le(is_bitjoin)) return false;
  if (is_bitjoin) {
    bitjoin_attrs bj;
    std::uint8_t out_tag;
    if (!r.read_le(out_tag)) return false;
    bj.output_type = tag_to_dtype(out_tag);
    std::uint16_t num_inputs;
    if (!r.read_le(num_inputs)) return false;
    bj.inputs.resize(num_inputs);
    for (auto& in : bj.inputs) {
      if (!r.read_le(in.node) || !r.read_str16(in.channel)) return false;
      std::uint8_t has_range;
      if (!r.read_le(has_range)) return false;
      if (has_range) {
        std::uint32_t hi, lo;
        if (!r.read_le(hi) || !r.read_le(lo)) return false;
        in.range = bit_range{hi, lo};
      }
    }
    node.attrs.bitjoin = std::move(bj);
  }
  std::uint16_t ne;
  if (!r.read_le(ne)) return false;
  node.children.resize(ne);
  for (auto& e : node.children) {
    if (!r.read_str16(e.channel) || !r.read_le(e.child)) return false;
  }
  std::uint16_t no;
  if (!r.read_le(no)) return false;
  node.output_names.resize(no);
  node.output_paths.resize(no);
  for (std::uint16_t i = 0; i < no; ++i) {
    if (!r.read_str16(node.output_names[i])) return false;
    node.output_paths[i] = node.output_names[i];
  }
  if (op_id_from_name(node.op) == OpId::Dictionary) {
    if (!r.read_le(node.dictionary_key_width_hint) || !r.read_le(node.dictionary_max_key_bytes) ||
        !r.read_le(node.dictionary_decoded_chars))
      return false;
    if (node.dictionary_key_width_hint < -1 || node.dictionary_max_key_bytes < -1 ||
        node.dictionary_decoded_chars < -1)
      return false;
    node.dictionary_key_width_read = node.dictionary_key_width_hint > 0;
  }
  if (op_id_from_name(node.op) == OpId::AlpRd) {
    std::uint8_t right_bw;
    if (!r.read_le(right_bw)) return false;
    if (right_bw != 0) node.meta = leaf_meta::alp_rd{right_bw};
  }
  return true;
}

// Per-column parsed structure (header only; buffer bytes live in the payload
// region and are pulled in separately during reconstruction).
struct ColRecord {
  std::string name;
  std::uint8_t dtype_tag = 0;
  std::int32_t scale     = 0;  // fixed-point scale for the column dtype (0 otherwise)
  std::int64_t num_rows  = 0;
  ValidityRecord validity;
  PlanTree tree;
  std::vector<leaf_desc> leaf_descs;
  std::vector<std::vector<std::uint64_t>> buf_offsets;  // [leaf][buffer] -> payload offset
};

// Parse the .hpln header from `r` into one ColRecord per column. On success
// `r` is left pointing just past the header (i.e. at the payload region for the
// concatenated file layout). Returns false and sets *err on any structural error.
static bool parse_hpln_header(Reader& r, std::vector<ColRecord>& out, std::string* err)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::parse_header"};
  auto bad = [&](std::string const& m) {
    if (err) *err = m;
    return false;
  };

  std::uint8_t magic[4];
  if (!r.read(magic, 4)) return bad("truncated header");
  if (magic[0] != 'H' || magic[1] != 'P' || magic[2] != 'L' || magic[3] != 'N')
    return bad("not a HPLN file");
  std::uint8_t ver;
  if (!r.read_le(ver)) return bad("truncated header");
  if (ver != kVersion)
    return bad("unsupported version " + std::to_string(ver) + " (expected " +
               std::to_string(kVersion) + ")");

  std::uint16_t num_cols;
  if (!r.read_le(num_cols)) return bad("truncated header");
  out.clear();
  out.resize(num_cols);

  for (std::uint16_t ci = 0; ci < num_cols; ++ci) {
    auto& cr = out[ci];
    if (!r.read_str16(cr.name)) return bad("truncated col name");
    if (!r.read_le(cr.dtype_tag)) return bad("truncated col dtype");
    if (!r.read_le(cr.scale)) return bad("truncated col scale");
    if (!r.read_le(cr.num_rows)) return bad("truncated col num_rows");
    if (!read_validity(r, cr.validity)) return bad("truncated/unknown col validity");
    // Reject an inconsistent record here: a corrupt file must not reach attach_validity
    // with a short mask or a null_count that disagrees with the row count.
    if (cr.validity.kind == validity_kind::mask) {
      auto const min_mask_bytes =
        cr.num_rows < 0 ? std::uint64_t{0}
                        : static_cast<std::uint64_t>(
                            cudf::num_bitmask_words(static_cast<cudf::size_type>(cr.num_rows))) *
                            sizeof(cudf::bitmask_type);
      if (cr.num_rows < 0 || cr.validity.size_bytes < min_mask_bytes ||
          cr.validity.null_count < 0 || cr.validity.null_count > cr.num_rows)
        return bad("col validity mask undersized or null_count out of range");
    } else if (cr.validity.kind == validity_kind::all_null) {
      if (cr.validity.null_count != cr.num_rows)
        return bad("all-null col validity null_count != num_rows");
    }

    std::uint16_t nn;
    if (!r.read_le(nn)) return bad("truncated num_nodes");
    cr.tree.nodes.resize(nn);
    for (std::uint16_t ni = 0; ni < nn; ++ni) {
      if (!read_node(r, cr.tree.nodes[ni])) return bad("truncated plan node");
    }

    std::uint16_t nl;
    if (!r.read_le(nl)) return bad("truncated num_leaves");
    cr.leaf_descs.resize(nl);
    cr.buf_offsets.resize(nl);

    for (std::uint16_t li = 0; li < nl; ++li) {
      auto& ld = cr.leaf_descs[li];
      if (!r.read_le(ld.node_index)) return bad("truncated leaf node_index");
      if (!r.read_le(ld.slot)) return bad("truncated leaf slot");
      std::uint8_t k;
      if (!r.read_le(k)) return bad("truncated leaf kind");
      ld.kind = static_cast<OpId>(k);
      if (!r.read_le(ld.type_tag)) return bad("truncated leaf type_tag");
      if (!r.read_le(ld.num_rows)) return bad("truncated leaf num_rows");
      if (!read_meta(r, ld.meta)) return bad("truncated/unknown leaf meta");
      if (auto const* meta = std::get_if<leaf_meta::ans>(&ld.meta)) {
        auto const error = detail::nvcomp_payload_compatibility_error("ans", meta->payload_format);
        if (!error.empty()) return bad(error);
      }
      if (auto const* meta = std::get_if<leaf_meta::nvcomp_cascaded>(&ld.meta)) {
        auto const error =
          detail::nvcomp_payload_compatibility_error("nvcomp_cascaded", meta->payload_format);
        if (!error.empty()) return bad(error);
      }

      std::uint8_t nb;
      if (!r.read_le(nb)) return bad("truncated num_bufs");
      ld.buffers.resize(nb);
      cr.buf_offsets[li].resize(nb);

      for (std::uint8_t bi = 0; bi < nb; ++bi) {
        auto& bd = ld.buffers[bi];
        if (!r.read_str16(bd.name)) return bad("truncated buf name");
        if (!r.read_le(bd.type_tag)) return bad("truncated buf type_tag");
        if (!r.read_le(bd.size_bytes)) return bad("truncated buf size_bytes");
        std::uint64_t poff;
        if (!r.read_le(poff)) return bad("truncated buf payload_offset");
        cr.buf_offsets[li][bi] = poff;
        bd.num_rows =
          (bd.size_bytes > 0 && bd.type_tag < 255)
            ? bd.size_bytes / static_cast<std::uint64_t>(cudf::size_of(tag_to_dtype(bd.type_tag)))
            : 0;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// PlanNode::dictionary_key_width_hint derivation
// ---------------------------------------------------------------------------

// Bounds the host derivation; a larger key set leaves the hint unknown and decode measures the
// width as before. TPC-H dictionary key sets hold a few keys.
static constexpr std::size_t kMaxHintOffsets = std::size_t{1} << 16;

// -1 when the offsets do not start at zero, since the decoders assume the key chars begin at
// offsets[0] == 0.
static std::int64_t constant_key_width_from_offsets(std::span<std::int32_t const> offsets)
{
  if (offsets.size() < 2) return 0;
  if (offsets.front() != 0) return -1;
  auto const width = static_cast<std::int64_t>(offsets[1]) - offsets[0];
  if (width <= 0) return 0;
  for (std::size_t i = 2; i < offsets.size(); ++i) {
    if (static_cast<std::int64_t>(offsets[i]) - offsets[i - 1] != width) return 0;
  }
  return width;
}

// Sets the hint on every `dictionary` node of `tree` before the tree is published: from the
// self-stored representation, or from a terminal identity INT32 `keys_offsets` leaf whose offsets
// are read back on `stream`, the stream the leaf fetches were enqueued on (one staged read per such
// column, host memory only). INT64 offsets and a consumed `keys_offsets` stay unknown. Returns an
// error message, or empty on success; a readback that finds the device out of memory throws
// rmm::out_of_memory.
static std::string derive_dictionary_key_width_hints(PlanTree& tree, ::cuda::stream_ref stream)
{
  for (auto& node : tree.nodes) {
    if (op_id_from_name(node.op) != OpId::Dictionary) continue;
    if (node.rep) {
      if (auto const* dictionary =
            dynamic_cast<dictionary_compressed_representation const*>(node.rep.get())) {
        node.dictionary_key_width_hint = dictionary->constant_key_width;
      }
      continue;
    }
    if (node.dictionary_key_width_hint >= 0) continue;
    auto const* stored = terminal_identity_channel(node, "keys_offsets");
    if (!stored) continue;
    cudf::column_view const offsets = stored->view();
    if (offsets.type().id() != cudf::type_id::INT32 || offsets.null_count() != 0) continue;
    auto const count = static_cast<std::size_t>(offsets.size());
    if (count < 2) {
      node.dictionary_key_width_hint = 0;
      continue;
    }
    if (count > kMaxHintOffsets) continue;
    std::vector<std::int32_t> host(count);
    try {
      read_device_bytes_completed(
        host.data(), offsets.data<std::int32_t>(), count * sizeof(std::int32_t), stream);
    } catch (std::bad_alloc const&) {
      // A full device (rmm::out_of_memory) is the caller's to retry: as a message it would lose
      // its type.
      throw;
    } catch (std::exception const& error) {
      return std::string("dictionary key width readback: ") + error.what();
    }
    node.dictionary_key_width_hint = constant_key_width_from_offsets(host);
  }
  return {};
}

// Reconstruct a compressed_table from parsed column records, pulling each leaf
// buffer's bytes into device memory via `fetch(offset, size, dst_device, stream)`.
// `recs` is consumed (plan trees are moved into the result).
static compressed_table reconstruct_from_records(std::vector<ColRecord>& recs,
                                                 payload_fetch_fn const& fetch,
                                                 payload_flush_fn const& flush_fetches,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref mr,
                                                 ::cuda::mr::device_resource_ref leaf_mr,
                                                 std::string* err,
                                                 resident_payload const& resident = {})
{
  nvtx_scoped_range nvtx_range{"simpatico::io::fetch_payload"};
  auto fail = [&](std::string const& m) -> compressed_table {
    if (err) *err = m;
    return {};
  };

  std::function<void()> const flush = [&] {
    if (flush_fetches) flush_fetches(stream);
  };
  compressed_table result;
  result.columns.resize(recs.size());
  // Every column's leaves are allocated and their fetches enqueued before any rep is built,
  // so the fetches flush once rather than before each rep that reads its buffers.
  std::vector<std::unique_ptr<PlanTree>> plan_trees(recs.size());
  std::vector<std::vector<std::vector<std::unique_ptr<cudf::column>>>> leaf_cols(recs.size());

  for (std::size_t ci = 0; ci < recs.size(); ++ci) {
    auto& cr      = recs[ci];
    auto& out_col = result.columns[ci];

    if (!cr.name.empty()) out_col.name = cr.name;
    auto const dtype_id = tag_to_dtype(cr.dtype_tag).id();
    out_col.dtype = (dtype_id == cudf::type_id::DECIMAL32 || dtype_id == cudf::type_id::DECIMAL64 ||
                     dtype_id == cudf::type_id::DECIMAL128)
                      ? cudf::data_type{dtype_id, cr.scale}
                      : cudf::data_type{dtype_id};
    out_col.num_rows = cr.num_rows;

    if (cr.tree.nodes.empty()) continue;  // column stored without a plan

    auto& plan_tree = plan_trees[ci];
    plan_tree       = std::make_unique<PlanTree>();
    *plan_tree      = std::move(cr.tree);

    // Rebuild the validity sidecar. all_valid and all_null carry no payload, so
    // only a mixed column costs a fetch here.
    auto& validity      = plan_tree->validity;
    validity.kind       = cr.validity.kind;
    validity.null_count = cr.validity.null_count;
    if (validity.kind == validity_kind::mask) {
      auto const sz = static_cast<std::size_t>(cr.validity.size_bytes);
      // From leaf_mr, like every enumerated payload buffer: the writer lists the mask
      // among them (push_validity), and a caller placing them in its own slab hands
      // slices out by allocation order, so a mask taken from mr would shift every
      // later leaf onto the wrong slice.
      if (auto placed = place_in_resident<rmm::device_buffer>(
            resident, cr.validity.payload_offset, sz, stream)) {
        validity.mask = std::move(*placed);
      } else {
        validity.mask = rmm::device_buffer(sz, stream, leaf_mr);
        if (sz > 0) fetch(cr.validity.payload_offset, sz, validity.mask.data(), stream);
      }
    }

    leaf_cols[ci].reserve(cr.leaf_descs.size());
    for (std::size_t li = 0; li < cr.leaf_descs.size(); ++li) {
      auto const& boffs = cr.buf_offsets[li];
      auto fill         = [&](std::size_t bi, void* dst, std::size_t sz, ::cuda::stream_ref s) {
        fetch(boffs[bi], sz, dst, s);
      };
      leaf_cols[ci].push_back(
        make_leaf_columns(cr.leaf_descs[li], boffs, fill, stream, leaf_mr, resident));
    }
  }
  flush();

  for (std::size_t ci = 0; ci < recs.size(); ++ci) {
    auto& cr        = recs[ci];
    auto& plan_tree = plan_trees[ci];
    if (!plan_tree) continue;
    auto& nodes = plan_tree->nodes;
    for (std::size_t li = 0; li < cr.leaf_descs.size(); ++li) {
      auto const& ld = cr.leaf_descs[li];
      if (ld.node_index >= nodes.size())
        return fail("leaf node_index out of range in col " + std::to_string(ci));

      std::string rep_err;
      auto rep = rep_from_leaf_desc(ld, std::move(leaf_cols[ci][li]), stream, mr, &rep_err);
      if (!rep) return fail("rep_from_leaf_desc (col " + std::to_string(ci) + "): " + rep_err);

      PlanNode& node = nodes[ld.node_index];
      if (ld.slot == kSelfRepSlot) {
        node.meta = rep->describe_meta();
        node.rep  = std::move(rep);
      } else if (ld.slot >= 0 && static_cast<std::size_t>(ld.slot) < node.output_paths.size()) {
        node.channels.emplace(node.output_paths[ld.slot], std::move(rep));
      } else {
        return fail("leaf slot out of range in col " + std::to_string(ci));
      }
    }

    try {
      compute_input_sources(*plan_tree);
    } catch (std::invalid_argument const& error) {
      return fail(std::string{error.what()} + " in col " + std::to_string(ci));
    }
    if (auto message = derive_dictionary_key_width_hints(*plan_tree, stream); !message.empty()) {
      return fail(message + " in col " + std::to_string(ci));
    }
    result.columns[ci].plan_tree = std::move(plan_tree);
  }
  return result;
}

}  // anonymous namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

std::string write_compressed_table(compressed_table const& table,
                                   std::string const& path,
                                   ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::write_table[file]"};
  // Build the header + payload buffer list once (shared with the in-memory
  // writer), then gather the payload into one contiguous blob for the file.
  std::vector<std::uint8_t> hdr;
  std::vector<payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  std::string err = build_compressed_table_header(table, hdr, buffers, payload_bytes, stream);
  if (!err.empty()) return err;

  std::vector<std::uint8_t> payload(static_cast<std::size_t>(payload_bytes));
  for (auto const& b : buffers) {
    if (b.size_bytes > 0 && b.device_ptr) {
      cudaMemcpyAsync(payload.data() + b.offset,
                      b.device_ptr,
                      static_cast<std::size_t>(b.size_bytes),
                      cudaMemcpyDeviceToHost,
                      stream.get());
    }
  }
  stream.sync();  // D→H copies must complete before the file write

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return "failed to open '" + path + "' for writing";
  f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  f.write(reinterpret_cast<const char*>(payload.data()),
          static_cast<std::streamsize>(payload.size()));
  if (!f) return "write error on '" + path + "'";
  return {};
}

compressed_table read_compressed_table(std::string const& path,
                                       ::cuda::stream_ref stream,
                                       ::cuda::mr::device_resource_ref mr,
                                       std::string* error_out)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::read_table[file]"};
  auto fail = [&](std::string const& msg) -> compressed_table {
    if (error_out) *error_out = msg;
    return {};
  };

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return fail("failed to open '" + path + "' for reading");
  auto file_size = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<std::uint8_t> raw(file_size);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(file_size));
  if (!f) return fail("read error on '" + path + "'");

  Reader r{raw.data(), file_size};
  std::vector<ColRecord> col_records;
  if (!parse_hpln_header(r, col_records, error_out)) return {};

  // The payload region is whatever follows the header in the file.
  const std::uint8_t* payload_base = r.p;
  const std::size_t payload_total  = r.rem;

  // Bounds-check every buffer up front so a truncated file is reported here
  // rather than faulting mid-copy, then copy each buffer straight to device.
  auto in_payload = [&](std::uint64_t off, std::size_t sz) {
    // Subtraction form: `off + sz` could overflow for a corrupt/hostile file's
    // huge declared offset and wrap below payload_total, passing the check and
    // then faulting in fetch(). Compare against the remaining space instead so
    // it can never overflow.
    return sz == 0 || (off <= payload_total && sz <= payload_total - off);
  };
  for (auto const& cr : col_records) {
    if (cr.validity.kind == validity_kind::mask &&
        !in_payload(cr.validity.payload_offset, static_cast<std::size_t>(cr.validity.size_bytes)))
      return fail("payload out of bounds");
    for (std::size_t li = 0; li < cr.leaf_descs.size(); ++li) {
      for (std::size_t bi = 0; bi < cr.leaf_descs[li].buffers.size(); ++bi) {
        std::size_t sz = static_cast<std::size_t>(cr.leaf_descs[li].buffers[bi].size_bytes);
        std::uint64_t const off = cr.buf_offsets[li][bi];
        if (!in_payload(off, sz)) return fail("payload out of bounds");
      }
    }
  }

  payload_fetch_fn fetch = [&](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
    cudaMemcpyAsync(dst, payload_base + off, sz, cudaMemcpyHostToDevice, s.get());
  };

  return reconstruct_from_records(col_records, fetch, {}, stream, mr, /*leaf_mr=*/mr, error_out);
}

// ---------------------------------------------------------------------------
// compressed_table::describe() — the leaf manifest the writer below walks.
// ---------------------------------------------------------------------------
namespace {

leaf_desc make_leaf_desc(std::uint32_t node_index,
                         std::int32_t slot,
                         OpId kind,
                         compressed_representation const* rep,
                         ::cuda::stream_ref stream)
{
  leaf_desc d;
  d.node_index = node_index;
  d.slot       = slot;
  d.kind       = kind;
  d.type_tag   = dtype_to_tag(rep->decoded_type());
  // The node's own output length. Decode sizes the codegen kernel grid from this,
  // so a nested fused subtree (whose length is far below the column row count)
  // must round-trip its true length rather than inherit the column's.
  d.num_rows = rep->num_rows > 0 ? static_cast<std::uint64_t>(rep->num_rows) : 0;
  d.meta     = rep->describe_meta();
  for (auto const& ch : rep->named_channels(stream)) {
    leaf_buffer_desc bd;
    bd.name       = ch.name;
    bd.type_tag   = dtype_to_tag(ch.view.type());
    bd.num_rows   = static_cast<std::uint64_t>(ch.view.size());
    bd.size_bytes = static_cast<std::uint64_t>(ch.view.size()) *
                    static_cast<std::uint64_t>(cudf::size_of(ch.view.type()));
    bd.device_ptr = ch.view.head<void>();
    d.buffers.push_back(std::move(bd));
  }
  if (auto const* fused = dynamic_cast<codegen_fused_representation const*>(rep);
      fused != nullptr && kind == OpId::Bitpack && fused->word_offsets.size() > 0) {
    leaf_buffer_desc bd;
    bd.name       = std::string{kWordOffsetsBuffer};
    bd.type_tag   = dtype_to_tag(cudf::data_type{cudf::type_id::INT32});
    bd.num_rows   = fused->word_offsets.size() / sizeof(std::int32_t);
    bd.size_bytes = fused->word_offsets.size();
    bd.device_ptr = fused->word_offsets.data();
    d.buffers.push_back(std::move(bd));
  }
  return d;
}

}  // namespace

// Walk each column's PlanTree; for every stored rep emit one leaf_desc. Two
// storage slots per PlanNode:
//   * node.rep      (the op's own representation)
//   * node.channels (path = the map key)
// rep->kind() is used for all rep types including codegen_fused_representation,
// which maps its fused op tag to a leaf kind (delta->Delta, rle->Rle,
// bitpack->Bitpack, for->For, zigzag->Zigzag, RawFused->Identity).
namespace {

std::vector<leaf_desc> describe_column(compressed_column const& col, ::cuda::stream_ref stream)
{
  std::vector<leaf_desc> descs;
  if (col.plan_tree) {
    auto const& nodes = col.plan_tree->nodes;
    for (std::uint32_t ni = 0; ni < nodes.size(); ++ni) {
      auto const& node = nodes[ni];
      if (node.rep) {
        descs.push_back(make_leaf_desc(ni, kSelfRepSlot, node.rep->kind(), node.rep.get(), stream));
      }
      for (std::size_t k = 0; k < node.output_paths.size(); ++k) {
        auto it = node.channels.find(node.output_paths[k]);
        if (it != node.channels.end() && it->second) {
          descs.push_back(make_leaf_desc(
            ni, static_cast<std::int32_t>(k), it->second->kind(), it->second.get(), stream));
        }
      }
    }
  }
  return descs;
}

}  // namespace

std::vector<std::vector<leaf_desc>> compressed_table::describe(::cuda::stream_ref stream) const
{
  std::vector<std::vector<leaf_desc>> result;
  result.reserve(columns.size());
  for (auto const& col : columns) {
    result.push_back(describe_column(col, stream));
  }
  return result;
}

// ─── In-memory (pinned host) serialization ──────────────────────────────────

bool has_serialization_tag(cudf::data_type type) noexcept { return dtype_to_tag(type) != 255; }

std::string build_compressed_column_record(compressed_column const& col,
                                           compressed_column_record& out,
                                           ::cuda::stream_ref stream)
{
  auto const descs = describe_column(col, stream);
  out              = compressed_column_record{};
  auto& hdr        = out.bytes;
  // Offsets count from the column's first buffer; their positions let the assembly rebase them.
  std::uint64_t payload_offset = 0;
  auto const push_offset       = [&] {
    payload_offset = rmm::align_up(payload_offset, payload_buffer_alignment);
    out.offset_fields.push_back(hdr.size());
    push_le(hdr, payload_offset);
  };

  push_str16(hdr, col.name.value_or(std::string{}));
  if (dtype_to_tag(col.dtype) == 255) {
    return "write: column '" + col.name.value_or(std::string{}) +
           "' has an unsupported dtype (id " + std::to_string(static_cast<int>(col.dtype.id())) +
           ") with no serialization tag";
  }
  push_le(hdr, dtype_to_tag(col.dtype));
  push_le(hdr, col.dtype.scale());  // fixed-point scale (0 for non-decimal)
  push_le(hdr, col.num_rows);

  // Structural plan tree (identical layout to the file header, so the same
  // parser reconstructs it): the node array is the source of truth on read.
  static const PlanTree kEmptyTree;
  PlanTree const& tree = col.plan_tree ? *col.plan_tree : kEmptyTree;

  // Validity rides beside the tree, not inside it: it is not a leaf and has no
  // node, so it is written here rather than through describe().
  auto const& v = tree.validity;
  push_le(hdr, static_cast<std::uint8_t>(v.kind));
  if (v.kind != validity_kind::all_valid) {
    push_le(hdr, v.null_count);
    if (v.kind == validity_kind::mask) {
      auto const size_bytes = static_cast<std::uint64_t>(v.mask.size());
      push_le(hdr, size_bytes);
      push_offset();
      out.buffers.push_back(
        payload_buffer_ref{payload_offset, v.mask.data(), size_bytes, size_bytes, 0});
      payload_offset += size_bytes;
    }
  }
  push_le(hdr, static_cast<std::uint16_t>(tree.nodes.size()));
  for (auto const& node : tree.nodes)
    push_node(hdr, node);

  push_le(hdr, static_cast<std::uint16_t>(descs.size()));
  for (auto const& ld : descs) {
    if (ld.type_tag == 255) {
      return "write: leaf node " + std::to_string(ld.node_index) +
             " has an unsupported dtype with no serialization tag";
    }
    push_le(hdr, ld.node_index);
    push_le(hdr, ld.slot);
    push_le(hdr, static_cast<std::uint8_t>(ld.kind));
    push_le(hdr, ld.type_tag);
    push_le(hdr, ld.num_rows);
    push_meta(hdr, ld.meta);
    push_le(hdr, static_cast<std::uint8_t>(ld.buffers.size()));

    for (auto const& bd : ld.buffers) {
      if (bd.type_tag == 255) {
        return "write: leaf buffer '" + bd.name +
               "' has an unsupported dtype with no serialization tag";
      }
      push_str16(hdr, bd.name);
      push_le(hdr, bd.type_tag);
      push_le(hdr, bd.size_bytes);
      push_offset();

      // Record the buffer for the caller to stage out of device memory; no
      // bytes are copied here.
      out.buffers.push_back(payload_buffer_ref{payload_offset,
                                               bd.device_ptr,
                                               bd.size_bytes,
                                               leaf_alloc_bytes(bd.type_tag, bd.num_rows),
                                               0});
      payload_offset += bd.size_bytes;
    }
  }
  out.payload_bytes = rmm::align_up(payload_offset, payload_buffer_alignment);
  return {};
}

std::vector<std::uint8_t> assemble_compressed_table_header(
  std::span<compressed_column_record const> records,
  std::vector<payload_buffer_ref>& out_buffers,
  std::uint64_t& out_payload_bytes,
  std::span<std::uint64_t const> column_offsets)
{
  if (!column_offsets.empty() && column_offsets.size() != records.size()) {
    throw std::invalid_argument(
      "assemble_compressed_table_header: " + std::to_string(column_offsets.size()) +
      " column offsets for " + std::to_string(records.size()) + " columns");
  }
  std::vector<std::uint8_t> hdr;
  hdr.push_back('H');
  hdr.push_back('P');
  hdr.push_back('L');
  hdr.push_back('N');
  push_le(hdr, kVersion);
  push_le(hdr, static_cast<std::uint16_t>(records.size()));

  out_buffers.clear();
  std::uint64_t base = 0;
  std::uint64_t end  = 0;
  for (std::size_t ci = 0; ci < records.size(); ++ci) {
    auto const& record = records[ci];
    if (!column_offsets.empty()) { base = column_offsets[ci]; }
    auto const start = hdr.size();
    hdr.insert(hdr.end(), record.bytes.begin(), record.bytes.end());
    for (auto const field : record.offset_fields) {
      std::uint64_t offset = 0;
      std::memcpy(&offset, hdr.data() + start + field, sizeof offset);
      offset += base;
      std::memcpy(hdr.data() + start + field, &offset, sizeof offset);
    }
    for (auto buffer : record.buffers) {
      buffer.offset += base;
      buffer.column_index = ci;
      out_buffers.push_back(buffer);
    }
    base += record.payload_bytes;
    end = std::max(end, base);
  }
  out_payload_bytes = end;
  return hdr;
}

std::string build_compressed_table_header(compressed_table const& table,
                                          std::vector<std::uint8_t>& out_header,
                                          std::vector<payload_buffer_ref>& out_buffers,
                                          std::uint64_t& out_payload_bytes,
                                          ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::build_header"};
  std::vector<compressed_column_record> records(table.columns.size());
  for (std::size_t ci = 0; ci < table.columns.size(); ++ci) {
    if (auto error = build_compressed_column_record(table.columns[ci], records[ci], stream);
        !error.empty()) {
      if (!table.columns[ci].name) { error += " (column " + std::to_string(ci) + ")"; }
      return error;
    }
  }
  out_header = assemble_compressed_table_header(records, out_buffers, out_payload_bytes);
  return {};
}

compressed_table read_compressed_table_from_memory(
  std::span<const std::uint8_t> header,
  payload_fetch_fn const& fetch,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out,
  std::optional<::cuda::mr::device_resource_ref> leaf_mr,
  payload_flush_fn const& flush,
  resident_payload resident)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::read_table[memory]"};
  Reader r{header.data(), header.size()};
  std::vector<ColRecord> col_records;
  if (!parse_hpln_header(r, col_records, error_out)) return {};
  // Leaf (enumerated) buffers come from leaf_mr when supplied, so a caller can place
  // them in a dedicated slab/arena; codec decode scratch always comes from mr.
  return reconstruct_from_records(
    col_records, fetch, flush, stream, mr, leaf_mr.value_or(mr), error_out, resident);
}

compressed_table read_compressed_table_subset_from_memory(
  std::span<const std::uint8_t> header,
  payload_fetch_fn const& fetch,
  std::span<const std::size_t> selected_columns,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out,
  payload_flush_fn const& flush,
  std::optional<::cuda::mr::device_resource_ref> leaf_mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::io::read_table[memory,subset]"};
  Reader r{header.data(), header.size()};
  std::vector<ColRecord> col_records;
  if (!parse_hpln_header(r, col_records, error_out)) return {};
  // Keep only the requested columns' records; reconstruct_from_records fetches
  // payload buffers only for the records handed to it, so a subset read pulls
  // just those columns' bytes to the GPU (buffer offsets in the header are
  // absolute, so dropping columns does not disturb the survivors' fetches).
  std::vector<ColRecord> selected;
  selected.reserve(selected_columns.size());
  std::vector<bool> consumed(col_records.size(), false);
  for (auto idx : selected_columns) {
    if (idx >= col_records.size()) {
      if (error_out) {
        *error_out = "read_compressed_table_subset_from_memory: column index out of range";
      }
      return {};
    }
    if (!consumed[idx]) {
      selected.push_back(std::move(col_records[idx]));
      consumed[idx] = true;
      continue;
    }

    // ColRecord owns a PlanTree and is intentionally move-only. Reparse the
    // header for a repeated selection so each output column gets independent
    // ownership while retaining the same absolute payload offsets.
    Reader duplicate_reader{header.data(), header.size()};
    std::vector<ColRecord> duplicate_records;
    if (!parse_hpln_header(duplicate_reader, duplicate_records, error_out)) return {};
    selected.push_back(std::move(duplicate_records[idx]));
  }
  return reconstruct_from_records(
    selected, fetch, flush, stream, mr, leaf_mr.value_or(mr), error_out);
}

// ─── Header-only description ────────────────────────────────────────────────

namespace detail {

// The header-only .hpln parse behind describe_hpln_header (api/chunk_decode.hpp): runs the
// reader's own header parser and copies the records out, so the description can never disagree
// with what read_compressed_table_from_memory fetches. Returns an error message, or empty on
// success. Touches neither the payload nor the device. May throw on a corrupt type tag.
std::string parse_hpln_description(std::span<const std::uint8_t> header, hpln_description& out)
{
  Reader r{header.data(), header.size()};
  std::vector<ColRecord> recs;
  std::string err;
  if (!parse_hpln_header(r, recs, &err)) return err.empty() ? "malformed header" : err;

  out = hpln_description{};
  // parse_hpln_header accepts exactly this version.
  out.version = kVersion;
  out.columns.reserve(recs.size());

  for (auto& cr : recs) {
    auto& col = out.columns.emplace_back();
    if (!cr.name.empty()) col.name = std::move(cr.name);
    // Same dtype rule as reconstruct_from_records: only decimals carry the scale.
    auto const dtype_id = tag_to_dtype(cr.dtype_tag).id();
    col.dtype    = (dtype_id == cudf::type_id::DECIMAL32 || dtype_id == cudf::type_id::DECIMAL64 ||
                 dtype_id == cudf::type_id::DECIMAL128)
                     ? cudf::data_type{dtype_id, cr.scale}
                     : cudf::data_type{dtype_id};
    col.num_rows = cr.num_rows;
    col.validity = static_cast<hpln_validity>(cr.validity.kind);
    col.null_count = cr.validity.null_count;
    if (cr.validity.kind == validity_kind::mask) {
      col.validity_size           = cr.validity.size_bytes;
      col.validity_payload_offset = cr.validity.payload_offset;
      out.payload_bytes += rmm::align_up(cr.validity.size_bytes, payload_buffer_alignment);
    }

    col.nodes.reserve(cr.tree.nodes.size());
    for (auto& node : cr.tree.nodes) {
      auto& described      = col.nodes.emplace_back();
      described.op         = std::move(node.op);
      described.is_bitjoin = node.attrs.bitjoin.has_value();
      described.edges.reserve(node.children.size());
      for (auto& e : node.children)
        described.edges.emplace_back(std::move(e.channel), e.child);
      described.outputs = std::move(node.output_names);
    }

    col.leaves.reserve(cr.leaf_descs.size());
    for (std::size_t li = 0; li < cr.leaf_descs.size(); ++li) {
      auto& ld        = cr.leaf_descs[li];
      auto& leaf      = col.leaves.emplace_back();
      leaf.node_index = ld.node_index;
      leaf.slot       = ld.slot;
      leaf.kind       = ld.kind;
      leaf.type_tag   = ld.type_tag;
      leaf.meta       = ld.meta;
      leaf.buffers.reserve(ld.buffers.size());
      for (std::size_t bi = 0; bi < ld.buffers.size(); ++bi) {
        auto& bd = ld.buffers[bi];
        leaf.buffers.push_back(hpln_buffer_range{
          std::move(bd.name), bd.type_tag, bd.size_bytes, cr.buf_offsets[li][bi]});
        out.payload_bytes += rmm::align_up(bd.size_bytes, payload_buffer_alignment);
      }
    }
  }

  // The writer lays the buffers out from offset 0, each at the next multiple of
  // payload_buffer_alignment, so the payload region of a header is the sum of its buffer sizes
  // rounded up to that alignment, and every buffer lies inside it. The chunk decoders
  // add these offsets to the payload's base without a second check. Subtraction form, as in
  // read_compressed_table_from_memory: a corrupt offset cannot wrap.
  auto const in_payload = [&out](std::uint64_t offset, std::uint64_t size) {
    return size == 0 || (offset <= out.payload_bytes && size <= out.payload_bytes - offset);
  };
  for (auto const& col : out.columns) {
    if (col.validity == hpln_validity::mask &&
        !in_payload(col.validity_payload_offset, col.validity_size)) {
      return "payload out of bounds";
    }
    for (auto const& leaf : col.leaves) {
      for (auto const& buffer : leaf.buffers) {
        if (!in_payload(buffer.payload_offset, buffer.size)) { return "payload out of bounds"; }
      }
    }
  }
  return {};
}

}  // namespace detail

hpln_description describe_hpln_header(std::span<const std::byte> header)
{
  hpln_description out;
  std::string err;
  try {
    err = detail::parse_hpln_description(
      {reinterpret_cast<const std::uint8_t*>(header.data()), header.size()}, out);
  } catch (std::exception const& e) {
    // The parser sizes buffers with cudf::size_of, which throws on a corrupt type tag.
    err = e.what();
  }
  if (!err.empty()) throw std::runtime_error("describe_hpln_header: " + err);
  return out;
}

}  // namespace simpatico
