// SPDX-License-Identifier: Apache-2.0
//
// Tests for write_compressed_table / read_compressed_table (.hpln).
//
// Each test_* function throws std::runtime_error on failure; main() catches and
// reports.  Tests are intentionally independent so a failure in one does not
// mask others.

#include "api/compressed_table_io.hpp"
#include "api/simpatico_codegen.hpp"
#include "codegen/device_buffer.hpp"
#include "codegen/plan/leaf_desc.hpp"
#include "codegen/plan/operator_registry.hpp"
#include "codegen/plan/plan_dsl.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/plan_tree.hpp"
#include "codegen/plan/representation.hpp"
#include "codegen/plan/validity.hpp"
#include "decode_session_test_access.hpp"
#include "operators/dictionary_keys_cache.hpp"
#include "operators/onpair_representation.hpp"
#include "test_utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <nvcomp/version.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

// RAII temp file: created on construction, deleted on destruction.
struct TmpFile {
  std::string path;
  TmpFile()
  {
    char buf[] = "/tmp/simpatico_io_test_XXXXXX";
    int fd     = mkstemp(buf);
    if (fd != -1) ::close(fd);
    path = std::string(buf) + ".hpln";
  }
  ~TmpFile() { std::remove(path.c_str()); }
};

// Flatten leaf kinds from describe() into a simple vector for comparison.
std::vector<simpatico::OpId> leaf_kinds(simpatico::compressed_table const& ct)
{
  std::vector<simpatico::OpId> out;
  for (auto const& descs : ct.describe())
    for (auto const& ld : descs)
      out.push_back(ld.kind);
  return out;
}

// Flatten buffer names from describe() into a simple vector for comparison.
std::vector<std::string> buf_names(simpatico::compressed_table const& ct)
{
  std::vector<std::string> out;
  for (auto const& descs : ct.describe())
    for (auto const& ld : descs)
      for (auto const& bd : ld.buffers)
        out.push_back(bd.name);
  return out;
}

// ---------------------------------------------------------------------------
// Core roundtrip helper
// ---------------------------------------------------------------------------

void io_roundtrip(char const* label,
                  cudf::table_view input,
                  std::string const& dsl,
                  std::vector<std::string> column_names = {})
{
  ::cuda::stream_ref stream = cudf::get_default_stream();

  // Compress.
  simpatico::compressed_table ct1 = simpatico::compress_with_plan(
    input, dsl, stream, rmm::mr::get_current_device_resource_ref(), column_names);
  expect(ct1.columns.size() == static_cast<std::size_t>(input.num_columns()),
         (std::string(label) + ": compress column count").c_str());

  // Write.
  TmpFile tmp;
  std::string werr = simpatico::write_compressed_table(ct1, tmp.path);
  expect(werr.empty(), (std::string(label) + ": write error: " + werr).c_str());

  // Read.
  std::string rerr;
  simpatico::compressed_table ct2 = simpatico::read_compressed_table(
    tmp.path, stream, rmm::mr::get_current_device_resource_ref(), &rerr);
  expect(rerr.empty(), (std::string(label) + ": read error: " + rerr).c_str());
  expect(ct2.columns.size() == ct1.columns.size(),
         (std::string(label) + ": read column count").c_str());

  {
    std::ifstream file(tmp.path, std::ios::binary);
    file.seekg(4);
    char version = 0;
    file.read(&version, 1);
    expect(version == 19, "file version is independent of codec and nvCOMP build");
  }

  // Metadata survives.
  for (std::size_t i = 0; i < ct1.columns.size(); ++i) {
    auto const& c1 = ct1.columns[i];
    auto const& c2 = ct2.columns[i];
    expect(c1.dtype == c2.dtype, (std::string(label) + ": dtype col " + std::to_string(i)).c_str());
    expect(c1.num_rows == c2.num_rows,
           (std::string(label) + ": num_rows col " + std::to_string(i)).c_str());
    expect(c1.name == c2.name, (std::string(label) + ": name col " + std::to_string(i)).c_str());
    // The plan is persisted structurally (node array), not as DSL text, so the
    // plan_tree's presence round-trips even though plan_dsl is not restored.
    expect((c1.plan_tree != nullptr) == (c2.plan_tree != nullptr),
           (std::string(label) + ": plan_tree presence col " + std::to_string(i)).c_str());
  }

  // Leaf structure survives (same kinds and buffer names).
  expect(leaf_kinds(ct1) == leaf_kinds(ct2),
         (std::string(label) + ": leaf kinds mismatch").c_str());
  expect(buf_names(ct1) == buf_names(ct2),
         (std::string(label) + ": buffer names mismatch").c_str());

  // Decompress and compare pixel-exact to original.
  auto out = simpatico::decompress(ct2, stream, rmm::mr::get_current_device_resource_ref());
  expect(out != nullptr, (std::string(label) + ": decompress returned null").c_str());
  expect(out->num_columns() == input.num_columns(),
         (std::string(label) + ": decompressed column count").c_str());
  for (int i = 0; i < input.num_columns(); ++i)
    expect(columns_equal_any(input.column(i), out->view().column(i), stream),
           (std::string(label) + ": data mismatch col " + std::to_string(i)).c_str());

  // Codec format identifiers survive reconstruction and re-description.
  auto const before = ct1.describe(stream);
  auto const after  = ct2.describe(stream);
  for (std::size_t ci = 0; ci < before.size(); ++ci) {
    for (std::size_t li = 0; li < before[ci].size(); ++li) {
      auto const& a = before[ci][li].meta;
      auto const& b = after[ci][li].meta;
      if (auto const* meta = std::get_if<simpatico::leaf_meta::ans>(&a)) {
        auto const* restored = std::get_if<simpatico::leaf_meta::ans>(&b);
        expect(restored && restored->payload_format == meta->payload_format &&
                 restored->payload_format == (NVCOMP_VER_MAJOR >= 6 ? 6 : 5),
               "ANS payload format survives reconstruction");
      }
      if (auto const* meta = std::get_if<simpatico::leaf_meta::nvcomp_cascaded>(&a)) {
        auto const* restored = std::get_if<simpatico::leaf_meta::nvcomp_cascaded>(&b);
        expect(restored && restored->payload_format == meta->payload_format &&
                 restored->payload_format == 5,
               "Cascaded payload format survives reconstruction");
      }
    }
  }
}

// Serialize `ct` through the production pin-path entry points and read it back:
// build_compressed_table_header enumerates payload buffers, we assemble the
// payload host-side, then read_compressed_table_from_memory reconstructs
// through the same fetch seam pin_table uses. Read errors land in `rerr`.
simpatico::compressed_table memory_reread(
  char const* label,
  simpatico::compressed_table const& ct,
  std::string& rerr,
  std::optional<::cuda::mr::device_resource_ref> leaf_mr = std::nullopt)
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();

  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  auto const herr =
    simpatico::build_compressed_table_header(ct, header, buffers, payload_bytes, stream);
  expect(herr.empty(), (std::string(label) + ": header error: " + herr).c_str());

  std::vector<std::uint8_t> payload(payload_bytes);
  stream.sync();
  for (auto const& b : buffers) {
    if (b.size_bytes == 0 || b.device_ptr == nullptr) continue;
    expect(cudaMemcpy(payload.data() + b.offset,
                      b.device_ptr,
                      static_cast<std::size_t>(b.size_bytes),
                      cudaMemcpyDeviceToHost) == cudaSuccess,
           (std::string(label) + ": payload staging copy failed").c_str());
  }

  simpatico::payload_fetch_fn fetch =
    [&payload](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
      if (cudaMemcpyAsync(dst, payload.data() + off, sz, cudaMemcpyHostToDevice, s.get()) !=
          cudaSuccess)
        throw std::runtime_error("memory_roundtrip: fetch copy failed");
    };

  return simpatico::read_compressed_table_from_memory(header, fetch, stream, mr, &rerr, leaf_mr);
}

// In-memory (pinned-blob) roundtrip; see memory_reread.
void memory_roundtrip(char const* label, cudf::table_view input, std::string const& dsl)
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();

  simpatico::compressed_table ct = simpatico::compress_with_plan(input, dsl, stream, mr);
  std::string rerr;
  simpatico::compressed_table ct2 = memory_reread(label, ct, rerr);
  expect(rerr.empty(), (std::string(label) + ": read error: " + rerr).c_str());

  auto out = simpatico::decompress(ct2, stream, mr);
  expect(out != nullptr, (std::string(label) + ": decompress returned null").c_str());
  expect(out->num_columns() == input.num_columns(),
         (std::string(label) + ": decompressed column count").c_str());
  for (int i = 0; i < input.num_columns(); ++i)
    expect(columns_equal_any(input.column(i), out->view().column(i), stream),
           (std::string(label) + ": data mismatch col " + std::to_string(i)).c_str());
}

void expect_selected_columns(char const* label,
                             cudf::table const& output,
                             cudf::table_view const& input,
                             std::span<const std::size_t> selected,
                             ::cuda::stream_ref stream)
{
  expect(output.num_columns() == static_cast<cudf::size_type>(selected.size()),
         (std::string(label) + ": output column count").c_str());
  for (std::size_t i = 0; i < selected.size(); ++i) {
    expect(columns_equal_any(input.column(static_cast<cudf::size_type>(selected[i])),
                             output.view().column(static_cast<cudf::size_type>(i)),
                             stream),
           (std::string(label) + ": data mismatch at output column " + std::to_string(i)).c_str());
  }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// 1. Fused delta→rle→bitpack plan: exercises codegen_fused_representation
//    serialisation and the multi-buffer fused detect path in rep_from_leaf_desc.
void test_fused_delta_rle_bitpack()
{
  auto t = make_int32_table(1, 4096, 7);
  io_roundtrip("fused_delta_rle_bitpack",
               t->view(),
               "input -> delta -> differences\n"
               "delta.differences -> rle -> values, runs\n"
               "delta.differences.values -> bitpack\n"
               "delta.differences.runs -> bitpack\n");
}

// 1b. Regression: tail-routed nested RLE on a bitpack metadata channel, at a
//     scale where the metadata channel is far shorter than the column.
//
//     `bitpack` is a fused-tree LEAF (build_fused_tree), so `bitpack.chunk_count
//     -> rle` is decoded as a SEPARATE codegen subtree whose true length is the
//     parent's per-chunk count (~ceil(col_rows/kChunkSize)), i.e. ~1000x below
//     the column row count. The decode grid is ceil(rep->num_rows / kChunkSize),
//     so the subtree's rep MUST carry its own length. Before the fix,
//     reconstruction gave every fused rep the *column* row count, so this
//     subtree launched ceil(col_rows/1024) blocks against per-chunk metadata
//     built for only ceil(chunk_count_len/1024) chunks — a device out-of-bounds
//     read (context-fatal on real data / hardware). ~300k rows yields ~293
//     parent chunks, so the buggy grid overran a 2-entry rle_runs_offsets by
//     ~290 blocks. The tiny hand-written plans elsewhere never dispatch a nested
//     metadata subtree at this scale, which is why this went uncaught.
void test_nested_metadata_rle_scale()
{
  auto t = make_int32_table(1, 300000, 5);
  io_roundtrip("nested_metadata_rle_scale",
               t->view(),
               "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
               "bitpack.chunk_min -> identity\n"
               "bitpack.chunk_bits -> identity\n"
               "bitpack.packed -> identity\n"
               "bitpack.chunk_count -> rle -> runs, values\n"
               "bitpack.chunk_count.runs -> rle -> runs, values\n"
               "bitpack.chunk_count.values -> rle -> runs, values\n");
}

// 1c. A re-read table keeps the encoder's Bitpack word offsets. Without them,
//     keep_bitpack_word_offsets recomputes the encoder's for a rep owning its metadata, skips one
//     whose chunk_count is tail-routed, and the decode reads them correctly.
void test_keep_bitpack_word_offsets()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto offsets_of           = [](simpatico::compressed_table const& ct) {
    auto const& nodes = ct.columns.at(0).plan_tree->nodes;
    auto const node =
      std::find_if(nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "bitpack"; });
    expect(node != nodes.end(), "keep offsets: plan has no bitpack node");
    auto const* rep = dynamic_cast<simpatico::codegen_fused_representation const*>(node->rep.get());
    expect(rep != nullptr, "keep offsets: root is not a fused rep");
    return const_cast<rmm::device_buffer*>(&rep->word_offsets);
  };
  auto t = make_int32_table(1, 300000, 5);
  for (bool routed : {false, true}) {
    std::string const dsl = routed
                              ? "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
                                "bitpack.chunk_count -> rle -> runs, values\n"
                              : "input -> bitpack\n";
    auto const ct         = simpatico::compress_with_plan(t->view(), dsl, stream, mr);
    std::string rerr;
    auto ct2 = memory_reread("keep offsets", ct, rerr);
    expect(rerr.empty(), ("keep offsets: read error: " + rerr).c_str());
    expect(offsets_of(ct2)->size() == offsets_of(ct)->size(),
           "keep offsets: a re-read rep lost its offsets");
    *offsets_of(ct2)      = rmm::device_buffer{0, stream, mr};
    auto const kept_bytes = simpatico::keep_bitpack_word_offsets(ct2, stream, mr);
    auto const* kept      = offsets_of(ct2);
    expect(kept_bytes.size() == 1 && kept_bytes[0] == kept->size(),
           "keep offsets: reported bytes differ from the kept buffer");
    if (routed) {
      expect(kept->size() == 0, "keep offsets: tail-routed metadata got offsets");
    } else {
      auto const* encoded = offsets_of(ct);
      expect(kept->size() > 0 && kept->size() == encoded->size(), "keep offsets: size");
      std::vector<std::uint8_t> a(kept->size()), b(encoded->size());
      expect(
        cudaMemcpy(a.data(), kept->data(), a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(b.data(), encoded->data(), b.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
        "keep offsets: copy");
      expect(a == b, "keep offsets: differ from the encoder's");
    }
    auto out = simpatico::decompress(ct2, stream, mr);
    expect(columns_equal_any(t->view().column(0), out->view().column(0), stream),
           "keep offsets: data mismatch");
  }
}

// 1d. Stored word offsets that are not the ones the chunk sizes give fail the decode of a re-read
//     table, whether they would leave the packed words or only point at another chunk's.
void test_stored_bitpack_word_offsets_checked()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto t                    = make_int32_table(1, 300000, 5);
  auto ct     = simpatico::compress_with_plan(t->view(), "input -> bitpack\n", stream, mr);
  auto& nodes = ct.columns.at(0).plan_tree->nodes;
  auto node =
    std::find_if(nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "bitpack"; });
  expect(node != nodes.end(), "stored offsets: plan has no bitpack node");
  auto* rep = dynamic_cast<simpatico::codegen_fused_representation*>(node->rep.get());
  expect(rep != nullptr && rep->word_offsets.size() >= 3 * sizeof(std::int32_t),
         "stored offsets: the rep holds offsets for several chunks");
  std::vector<std::int32_t> offsets(rep->word_offsets.size() / sizeof(std::int32_t));
  expect(
    cudaMemcpy(
      offsets.data(), rep->word_offsets.data(), rep->word_offsets.size(), cudaMemcpyDeviceToHost) ==
      cudaSuccess,
    "stored offsets: copy");

  std::string error;
  auto intact = memory_reread("stored offsets intact", ct, error);
  expect(error.empty(), "stored offsets: intact read");
  auto out = simpatico::decompress(intact, stream, mr);
  expect(columns_equal_any(t->view().column(0), out->view().column(0), stream),
         "stored offsets: the intact table decodes");
  // Without Meld in the build, no table has an encoding.
  bool const meld = simpatico::fused_encoding_of(*ct.columns.at(0).plan_tree, stream).has_value();
  expect(simpatico::fused_encoding_of(*intact.columns.at(0).plan_tree, stream).has_value() == meld,
         "stored offsets: Meld is given checked offsets");

  struct corruption {
    char const* what;
    std::size_t chunk;
    std::int32_t value;
  };
  corruption const corruptions[] = {
    {"a negative first offset", 0, -1},
    {"a first offset past the packed words", 0, std::numeric_limits<std::int32_t>::max()},
    {"an offset into the chunk before", 1, offsets[1] - 1},
  };
  for (auto const& c : corruptions) {
    auto changed     = offsets;
    changed[c.chunk] = c.value;
    expect(cudaMemcpy(rep->word_offsets.data(),
                      changed.data(),
                      changed.size() * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice) == cudaSuccess,
           "stored offsets: corrupt");
    auto corrupt = memory_reread("stored offsets corrupt", ct, error);
    expect(error.empty(), (std::string("stored offsets: ") + c.what + " reads").c_str());
    expect(throws<std::runtime_error>([&] { (void)simpatico::decompress(corrupt, stream, mr); }),
           (std::string("stored offsets: ") + c.what + " fails the decode").c_str());
    expect(!simpatico::fused_encoding_of(*corrupt.columns.at(0).plan_tree, stream),
           (std::string("stored offsets: Meld is not given ") + c.what).c_str());
  }
}

// 1e. A stored chunk width under which the chunk alone needs more words than the packed buffer
//     holds fails the decode of a re-read table without the decode reading past the buffer.
void test_stored_bitpack_chunk_wider_than_packed()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto t                    = make_int32_table(1, 2048, 7);
  auto ct     = simpatico::compress_with_plan(t->view(), "input -> bitpack\n", stream, mr);
  auto& nodes = ct.columns.at(0).plan_tree->nodes;
  auto node =
    std::find_if(nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "bitpack"; });
  expect(node != nodes.end(), "wide chunk: plan has no bitpack node");
  auto* rep = dynamic_cast<simpatico::codegen_fused_representation*>(node->rep.get());
  expect(rep != nullptr && rep->word_offsets.size() != 0, "wide chunk: the rep holds offsets");
  cudf::column* bits   = nullptr;
  cudf::column* packed = nullptr;
  for (auto& [name, col] : rep->buffers) {
    if (name == "chunk_bits") { bits = col.get(); }
    if (name == "packed") { packed = col.get(); }
  }
  expect(bits != nullptr && packed != nullptr, "wide chunk: the rep has bits and packed buffers");
  std::uint8_t const wide = 128;
  expect(1024 * wide / 32 > packed->size() * cudf::size_of(packed->type()) / 4,
         "wide chunk: the widened chunk needs more words than the packed buffer holds");
  expect(cudaMemcpy(
           bits->mutable_view().head<std::uint8_t>(), &wide, sizeof wide, cudaMemcpyHostToDevice) ==
           cudaSuccess,
         "wide chunk: corrupt");

  std::string error;
  auto corrupt = memory_reread("wide chunk", ct, error);
  expect(error.empty(), "wide chunk: reads");
  expect(throws<std::runtime_error>([&] { (void)simpatico::decompress(corrupt, stream, mr); }),
         "wide chunk: fails the decode");
  expect(!simpatico::fused_encoding_of(*corrupt.columns.at(0).plan_tree, stream),
         "wide chunk: Meld is not given its offsets");
}

// 2. FOR + fused bitpack on deltas: JIT fused region covers both ops.
void test_for_bitpack()
{
  auto t = make_int32_table(1, 4096, 11);
  io_roundtrip("for_bitpack",
               t->view(),
               "input -> for -> deltas, references\n"
               "for.deltas -> bitpack\n");
}

// 3. FOR only: deltas stored as Raw fixed-stride leaf (no downstream bitpack).
void test_for_only()
{
  auto t = make_int32_table(1, 4096, 13);
  io_roundtrip("for_only", t->view(), "input -> for -> deltas, references\n");
}

// 3b. ZigZag over a Raw passthrough: the stored `zigzag` channel round-trips
//     terminal and with an entropy tail on it.
void test_zigzag()
{
  auto t = make_int32_table(1, 4096, 113);
  io_roundtrip("ans_only", t->view(), "input -> ans\n");
#if NVCOMP_VER_MAJOR < 6
  io_roundtrip("cascaded_only", t->view(), "input -> nvcomp_cascaded\n");
#endif
  io_roundtrip("zigzag_terminal",
               t->view(),
               "input -> delta -> differences\n"
               "delta.differences -> zigzag -> zigzag\n");
  io_roundtrip("zigzag_ans",
               t->view(),
               "input -> delta -> differences\n"
               "delta.differences -> zigzag -> zigzag\n"
               "delta.differences.zigzag -> ans\n");
}

// 4. ALP (floating-point): exercises alp_compressed_representation with its
//    four output channels and alp_rd leaf_meta on a FLOAT32 column.
void test_alp_f32()
{
  auto t = make_f32_table(1, 4096, 17);
  io_roundtrip("alp_f32", t->view(), "input -> alp\n");
}

// Bitextract: multi-output op whose planes are terminal channel leaves,
// exercising per-node output_names + terminal-slot attachment on read.
void test_bitextract_f32()
{
  auto t = make_f32_table(1, 4096, 29);
  io_roundtrip(
    "bitextract_f32", t->view(), "input -> bitextract_f32 -> sign, exponent, mantissa\n");
}

// Bitjoin DAG: the reconvergent node carries structured attrs (input node refs
// + channels) that must survive the structural node serialization.
void test_bitjoin_f32()
{
  auto t = make_f32_table(1, 4096, 31);
  io_roundtrip("bitjoin_f32",
               t->view(),
               "input -> bitextract_f32 -> sign, exponent, mantissa\n"
               "bitextract_f32.sign, bitextract_f32.exponent, bitextract_f32.mantissa "
               "-> bitjoin_f32 -> rejoined\n");
}

// ALP-RD (f64): six output channels + right_bw carried in a channel.
void test_alp_rd_f64()
{
  auto t = make_f64_table(1, 4096, 37);
  io_roundtrip("alp_rd_f64", t->view(), "input -> alp_rd\n");
}

// ALP-RD whose right parts compress further: the node is no leaf, so its node record carries the
// right-part bit width the rebuild would otherwise read back.
void test_alp_rd_routed()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto t                    = make_f32_table(1, 4096, 41);
  std::string const dsl =
    "input -> alp_rd -> right_parts, dict_indices, dict, metadata, exceptions, "
    "exception_positions\n"
    "alp_rd.right_parts -> bitpack\n";
  io_roundtrip("alp_rd_routed", t->view(), dsl);
  auto const right_bw_of = [](simpatico::compressed_table const& table) {
    auto const& nodes = table.columns.front().plan_tree->nodes;
    auto const node =
      std::find_if(nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "alp_rd"; });
    expect(node != nodes.end(), "alp_rd routed: plan has no alp_rd node");
    auto const* m = std::get_if<simpatico::leaf_meta::alp_rd>(&node->meta);
    return m ? int{m->right_bw} : 0;
  };
  auto const ct = simpatico::compress_with_plan(
    t->view(), dsl, stream, rmm::mr::get_current_device_resource_ref());
  std::string error;
  auto const reread = memory_reread("alp_rd routed", ct, error);
  expect(error.empty(), ("alp_rd routed: read error: " + error).c_str());
  expect(right_bw_of(ct) > 0 && right_bw_of(reread) == right_bw_of(ct),
         "alp_rd routed: the node record carries the right-part bit width");
}

// Dictionary (STRING): variable channel set on a STRING column, exercising the
// STRING column dtype tag and keys_offsets/keys_chars/indices channels.
void test_dictionary()
{
  auto t = make_string_table(4096, cudf::get_default_stream());
  io_roundtrip("dictionary", t->view(), "input -> dictionary\n");
}

// `dictionary_lowcard` encodes as a Dictionary that skips the cardinality check, and is stored as
// one: the persisted tree, and so the reader, see a plain `dictionary` node.
void test_dictionary_lowcard()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  std::vector<std::string> values(5000);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = "key_" + std::to_string(i % 37);
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_strings_column(values, {}, stream));
  cudf::table const t{std::move(cols)};
  std::string const plan =
    "input -> dictionary_lowcard -> keys_offsets, keys_chars, indices\n"
    "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
  io_roundtrip("dictionary_lowcard", t.view(), plan);
  memory_roundtrip("dictionary_lowcard_memory", t.view(), plan);

  auto ct          = simpatico::compress_with_plan(t.view(), plan, stream, mr);
  auto const& tree = *ct.columns.front().plan_tree;
  expect(tree.nodes[1].op == "dictionary" && tree.nodes[1].attrs.dictionary_lowcard,
         "dictionary_lowcard: parses to a dictionary node");
  expect(simpatico::probe_column(tree).dictionary_key_count == std::size_t{37},
         "dictionary_lowcard: the key count is recorded");
  std::string rerr;
  auto reread = memory_reread("dictionary_lowcard_reread", ct, rerr);
  expect(rerr.empty() && !reread.columns.front().plan_tree->nodes[1].attrs.dictionary_lowcard,
         "dictionary_lowcard: the reader sees a plain dictionary");
}

// The keys of the dictionary at node 1 of `ct`'s first column, in stored order.
std::vector<std::string> stored_keys(simpatico::compressed_table const& ct)
{
  auto const& node    = ct.columns.front().plan_tree->nodes[1];
  auto const* offsets = simpatico::terminal_identity_channel(node, "keys_offsets");
  auto const* chars   = simpatico::terminal_identity_channel(node, "keys_chars");
  expect(offsets && chars, "stored_keys: the keys are identity leaves");
  std::vector<std::int32_t> host_offsets(static_cast<std::size_t>(offsets->size()));
  std::vector<char> host_chars(static_cast<std::size_t>(chars->size()));
  expect(cudaMemcpy(host_offsets.data(),
                    offsets->view().head(),
                    host_offsets.size() * sizeof(std::int32_t),
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(
             host_chars.data(), chars->view().head(), host_chars.size(), cudaMemcpyDeviceToHost) ==
             cudaSuccess,
         "stored_keys: copy failed");
  std::vector<std::string> keys;
  for (std::size_t k = 0; k + 1 < host_offsets.size(); ++k)
    keys.emplace_back(host_chars.data() + host_offsets[k], host_chars.data() + host_offsets[k + 1]);
  return keys;
}

std::vector<std::string> sorted(std::vector<std::string> keys)
{
  std::sort(keys.begin(), keys.end());
  return keys;
}

std::string dictionary_plan(std::string const& dictionary)
{
  return "input -> " + dictionary +
         " -> keys_offsets, keys_chars, indices\n"
         "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
}

std::string keyed_dictionary_plan(std::uint64_t token)
{
  return dictionary_plan("dictionary_lowcard(keys=" + std::to_string(token) + ")");
}

cudf::table string_table(std::vector<std::string> const& values,
                         std::vector<bool> const& valid = {})
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_strings_column(values, valid, cudf::get_default_stream()));
  return cudf::table{std::move(cols)};
}

// Encodes `input` with the keys cached under `token`, checks that it has the plain dictionary's
// keys when `same_keys`, and that it decodes back either way. Returns the keyed encode.
simpatico::compressed_table expect_keyed_encode(char const* label,
                                                cudf::table_view input,
                                                std::uint64_t token,
                                                bool same_keys)
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto keyed = simpatico::compress_with_plan(input, keyed_dictionary_plan(token), stream, mr);
  if (same_keys) {
    auto const plain =
      simpatico::compress_with_plan(input, dictionary_plan("dictionary"), stream, mr);
    expect(sorted(stored_keys(keyed)) == sorted(stored_keys(plain)),
           (std::string(label) + ": the plain dictionary's keys").c_str());
  }
  std::string rerr;
  auto const reread = memory_reread(label, keyed, rerr);
  expect(rerr.empty(), (std::string(label) + ": read error: " + rerr).c_str());
  auto const out = simpatico::decompress(reread, stream, mr);
  expect(columns_equal_any(input.column(0), out->view().column(0), stream),
         (std::string(label) + ": data mismatch").c_str());
  return keyed;
}

// The keys `keys` holds, in order.
std::vector<std::string> key_strings(simpatico::cached_dictionary_keys const& keys)
{
  std::vector<std::string> out;
  for (std::size_t k = 0; k < keys.size(); ++k)
    out.emplace_back(keys.key(k));
  return out;
}

std::vector<std::string> cycled_keys(std::size_t rows,
                                     std::size_t keys,
                                     char const* prefix = "key_")
{
  std::vector<std::string> values(rows);
  for (std::size_t i = 0; i < rows; ++i)
    values[i] = prefix + std::to_string(i * 7 % keys);
  return values;
}

void test_dictionary_name_keys()
{
  auto const keyed = simpatico::parse_dictionary_name("dictionary_lowcard(keys=42)");
  expect(keyed && keyed->lowcard && keyed->keys == std::uint64_t{42},
         "dictionary name: lowcard with a keys token");
  auto const plain = simpatico::parse_dictionary_name("dictionary(keys=7)");
  expect(plain && !plain->lowcard && plain->keys == std::uint64_t{7},
         "dictionary name: plain with a keys token");
  for (auto const* bad :
       {"dictionary(keys=)", "dictionary(keys=x)", "dictionary(keys=1", "dictionary_x"}) {
    expect(!simpatico::parse_dictionary_name(bad),
           ("dictionary name: rejects " + std::string(bad)).c_str());
  }

  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  simpatico::erase_cached_dictionary_keys(42);
  auto const t     = string_table(cycled_keys(5000, 37));
  auto const ct    = simpatico::compress_with_plan(t.view(), keyed_dictionary_plan(42), stream, mr);
  auto const& node = ct.columns.front().plan_tree->nodes[1];
  expect(node.op == "dictionary" && node.attrs.dictionary_lowcard &&
           node.attrs.dictionary_keys == std::uint64_t{42},
         "dictionary name: parses to a keyed dictionary node");
  std::string rerr;
  auto const reread = memory_reread("dictionary_keys_reread", ct, rerr);
  expect(rerr.empty() && !reread.columns.front().plan_tree->nodes[1].attrs.dictionary_keys,
         "dictionary name: the reader sees a plain dictionary");
  io_roundtrip("dictionary_keys_io", t.view(), keyed_dictionary_plan(42));
}

// The first keyed encode caches its keys, sorted; one whose keys are all cached stores them, and
// leaves the cache as it was.
void test_dictionary_cached_keys_hits()
{
  constexpr std::uint64_t token = 1001;
  simpatico::erase_cached_dictionary_keys(token);
  auto const t = string_table(cycled_keys(5000, 37));
  expect_keyed_encode("cached_keys_first", t.view(), token, true);
  auto const cached = simpatico::find_cached_dictionary_keys(token);
  expect(cached && cached->size() == 37, "cached_keys: the first encode caches its keys");
  expect(cached->constant_width() == 0, "cached_keys: the keys are variable-width");
  expect(key_strings(*cached) == sorted(key_strings(*cached)), "cached_keys: the keys are sorted");
  auto const hits = expect_keyed_encode("cached_keys_hits", t.view(), token, true);
  expect(stored_keys(hits) == key_strings(*cached), "cached_keys: hits store the cached keys");
  expect(simpatico::find_cached_dictionary_keys(token) == cached,
         "cached_keys: hits leave the cached keys");
  auto const expect_key_metadata = [](char const* label,
                                      simpatico::compressed_table const& ct,
                                      std::vector<std::string> const& values) {
    std::int64_t chars   = 0;
    std::int32_t longest = 0;
    for (auto const& v : values) {
      chars += static_cast<std::int64_t>(v.size());
      longest = std::max(longest, static_cast<std::int32_t>(v.size()));
    }
    auto const& node = ct.columns.front().plan_tree->nodes[1];
    expect(node.dictionary_max_key_bytes == longest && node.dictionary_decoded_chars == chars,
           (std::string(label) + ": records the longest key and decoded chars").c_str());
  };
  expect_key_metadata("cached_keys_hits", hits, cycled_keys(5000, 37));
  auto const all_values = cycled_keys(5000, 37);
  auto const sliced     = cudf::slice(t.view(), {1000, 3500}).front();
  auto const slice_hits = expect_keyed_encode("cached_keys_slice_hits", sliced, token, false);
  expect_key_metadata(
    "cached_keys_slice_hits",
    slice_hits,
    std::vector<std::string>(all_values.begin() + 1000, all_values.begin() + 3500));

  auto const fixed = string_table(cycled_keys(5000, 10, "k"));
  simpatico::erase_cached_dictionary_keys(token);
  expect_keyed_encode("cached_keys_fixed_first", fixed.view(), token, true);
  expect(simpatico::find_cached_dictionary_keys(token)->constant_width() == 2,
         "cached_keys: constant-width keys");
  expect_keyed_encode("cached_keys_fixed_hits", fixed.view(), token, true);
}

// Strings the cached keys lack are merged into them in byte order, unsigned bytes included.
void test_dictionary_cached_keys_misses()
{
  constexpr std::uint64_t token = 1002;
  simpatico::erase_cached_dictionary_keys(token);
  expect_keyed_encode("cached_keys_seed", string_table(cycled_keys(5000, 37)).view(), token, true);

  auto values = cycled_keys(6000, 41);
  for (std::size_t i = 0; i < values.size(); i += 97)
    values[i] = std::vector<std::string>{"\xC3\xA9t\xC3\xA9", "Zeta", "", "key_", "\x7F"}[i % 5];
  auto const t      = string_table(values);
  auto const misses = expect_keyed_encode("cached_keys_misses", t.view(), token, true);
  expect(stored_keys(misses) == sorted(stored_keys(misses)), "cached_keys: misses are merged in");
  auto const merged = simpatico::find_cached_dictionary_keys(token);
  expect(merged && merged->size() == 46, "cached_keys: the new strings are merged");
  for (std::size_t k = 1; k < merged->size(); ++k)
    expect(merged->key(k - 1) < merged->key(k), "cached_keys: merged keys are sorted");
  expect_keyed_encode("cached_keys_merged_hits", t.view(), token, true);

  // Cached keys the column lacks stay in its dictionary.
  auto const subset   = string_table(cycled_keys(3000, 5));
  auto const superset = expect_keyed_encode("cached_keys_superset", subset.view(), token, false);
  expect(stored_keys(superset) == key_strings(*merged), "cached_keys: the cached keys are stored");
  expect(simpatico::find_cached_dictionary_keys(token) == merged,
         "cached_keys: a column of cached keys leaves them");
}

// Keys past the cap fall back to the guarded encode and drop the cache entry.
void test_dictionary_cached_keys_overflow()
{
  constexpr std::uint64_t token = 1003;
  simpatico::erase_cached_dictionary_keys(token);
  expect_keyed_encode("cached_keys_seed", string_table(cycled_keys(5000, 37)).view(), token, true);
  std::vector<std::string> distinct(20000);
  for (std::size_t i = 0; i < distinct.size(); ++i)
    distinct[i] = "distinct_" + std::to_string(i % 3000);
  expect_keyed_encode("cached_keys_overflow", string_table(distinct).view(), token, true);
  expect(!simpatico::find_cached_dictionary_keys(token),
         "cached_keys: an overflow drops the cached keys");

  // A short column skips a seed of more keys than it may hold, and caches its own.
  expect_keyed_encode("cached_keys_seed", string_table(cycled_keys(5000, 300)).view(), token, true);
  auto const seed = simpatico::find_cached_dictionary_keys(token);
  expect(seed && seed->size() == 300, "cached_keys: the seed is cached");
  expect_keyed_encode("cached_keys_short", string_table(cycled_keys(1000, 20)).view(), token, true);
  expect(simpatico::find_cached_dictionary_keys(token)->size() == 20,
         "cached_keys: a short column caches its own keys");
}

// Null rows, sliced input and an empty seed.
void test_dictionary_cached_keys_shapes()
{
  constexpr std::uint64_t token = 1004;
  auto const values             = cycled_keys(8000, 29);
  std::vector<bool> valid(values.size());
  for (std::size_t i = 0; i < valid.size(); ++i)
    valid[i] = i % 11 != 0;
  auto const nullable = string_table(values, valid);
  simpatico::erase_cached_dictionary_keys(token);
  expect_keyed_encode("cached_keys_nulls_first", nullable.view(), token, true);
  expect_keyed_encode("cached_keys_nulls_hits", nullable.view(), token, true);
  io_roundtrip("cached_keys_nulls_io", nullable.view(), keyed_dictionary_plan(token));

  auto const sliced         = cudf::slice(nullable.view(), {1234, 7000}).front();
  auto const sliced_encoded = expect_keyed_encode("cached_keys_sliced", sliced, token, true);
  expect(stored_keys(sliced_encoded) == sorted(stored_keys(sliced_encoded)),
         "cached_keys: a slice encodes against the cached keys");
  // The null rows' empty string stays among the keys.
  auto const plain        = string_table(values);
  auto const plain_sliced = cudf::slice(plain.view(), {77, 6000}).front();
  expect_keyed_encode("cached_keys_sliced_plain", plain_sliced, token, false);

  simpatico::cache_dictionary_keys(token,
                                   std::make_shared<simpatico::cached_dictionary_keys const>(
                                     std::vector<std::int32_t>{0}, std::vector<char>{}));
  auto const empty_seed = expect_keyed_encode("cached_keys_empty_seed", plain.view(), token, true);
  expect(stored_keys(empty_seed) == sorted(stored_keys(empty_seed)),
         "cached_keys: an empty seed is merged into");
  expect(simpatico::find_cached_dictionary_keys(token)->size() == 29,
         "cached_keys: an empty seed takes the column's keys");
}

// A DICTIONARY32 column of strings is compressed by a `dictionary` root as it is encoded, nulls,
// slices and all, and decodes back to DICTIONARY32.
void test_dictionary32_column()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  std::vector<std::string> values(6000);
  std::vector<bool> valid(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = "value_" + std::to_string(i * 7 % 101);
    valid[i]  = i % 9 != 0;
  }
  auto const strings = make_strings_column(values, valid, stream);
  auto const encoded =
    cudf::dictionary::encode(strings->view(), cudf::data_type{cudf::type_id::INT32}, stream);
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::make_unique<cudf::column>(encoded->view(), stream));
  cudf::table const t{std::move(cols)};
  for (auto const* plan : {"input -> dictionary\n",
                           "input -> dictionary_lowcard -> keys_offsets, keys_chars, indices\n"
                           "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, "
                           "packed\n"}) {
    io_roundtrip("dictionary32", t.view(), plan);
    memory_roundtrip("dictionary32_memory", t.view(), plan);
  }

  memory_roundtrip("dictionary32_identity", t.view(), "input -> identity\n");
  auto const sliced = cudf::slice(t.view(), {1000, 5500}).front();
  memory_roundtrip("dictionary32_sliced", sliced, "input -> dictionary\n");

  // store_column adopts a null-free STRING DICTIONARY32 column zero-copy and falls back through
  // identity for a nullable one; both serialize and decode back to DICTIONARY32.
  auto mr = rmm::mr::get_current_device_resource_ref();
  for (bool nullable : {false, true}) {
    auto const src_strings =
      make_strings_column(values, nullable ? valid : std::vector<bool>{}, stream);
    auto col = cudf::dictionary::encode(
      src_strings->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
    auto const expected_view = cudf::dictionary::encode(
      src_strings->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
    simpatico::compressed_table ct;
    ct.columns.push_back(simpatico::store_column(col, stream, mr));
    std::string rerr;
    auto ct2 = memory_reread(nullable ? "dictionary32_store_null" : "dictionary32_store", ct, rerr);
    expect(rerr.empty(), ("dictionary32 store read error: " + rerr).c_str());
    auto out = simpatico::decompress(ct2, stream, mr);
    expect(out != nullptr && out->num_columns() == 1 &&
             out->get_column(0).type().id() == cudf::type_id::DICTIONARY32,
           "dictionary32 store: decoded type is DICTIONARY32");
    auto const dec_in  = cudf::dictionary::decode(expected_view->view(), stream, mr);
    auto const dec_out = cudf::dictionary::decode(out->get_column(0).view(), stream, mr);
    expect(strings_equal(dec_in->view(), dec_out->view(), stream),
           "dictionary32 store: decoded strings match");
  }
}

// PlanNode::dictionary_key_width_hint is never serialized: both readers derive it from the stored
// tree, so a read publishes the value the compress walk did, -1 where neither can know (a consumed
// keys_offsets), and -1 where only the reader declines to look (a key set above its readback bound,
// kMaxHintOffsets in api/compressed_table_io.cpp).
void test_dictionary_key_width_hint()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto const make_input     = [&](std::vector<std::string> const& keys) {
    std::vector<std::string> values(2048);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = keys[(i * 5 + i / 7) % keys.size()];
    return make_strings_column(values, {}, stream);
  };
  // 65536 distinct six-byte keys, one per row, give 65537 offsets: one past the bound the reader
  // had when it read the keys back. The hint now travels in the header.
  std::vector<std::string> many_keys(65536);
  for (std::size_t i = 0; i < many_keys.size(); ++i) {
    auto const digits = std::to_string(i);
    many_keys[i]      = "K" + std::string(5 - digits.size(), '0') + digits;
  }
  constexpr char const* identity_offsets_plan =
    "input -> dictionary -> keys_offsets, keys_chars, indices\n"
    "dictionary.indices -> bitpack\n";
  struct shape {
    char const* label;
    std::unique_ptr<cudf::column> input;
    char const* plan;
    std::int64_t encode_expected;
    std::int64_t read_expected;
  };
  std::vector<std::string> const uniform{"AB", "CD", "EF"};
  std::vector<std::string> const variable{"A", "BB", "CCC"};
  shape const shapes[] = {
    {"self", make_input(uniform), "input -> dictionary\n", 2, 2},
    {"one-byte keys", make_input({"A", "N", "R"}), identity_offsets_plan, 1, 1},
    {"variable width self", make_input(variable), "input -> dictionary\n", 0, 0},
    {"identity offsets", make_input(uniform), identity_offsets_plan, 2, 2},
    {"bitpacked offsets",
     make_input(uniform),
     "input -> dictionary -> keys_offsets, keys_chars, indices\n"
     "dictionary.keys_offsets -> bitpack\n"
     "dictionary.indices -> bitpack\n",
     -1,
     -1},
    {"variable width", make_input(variable), identity_offsets_plan, 0, 0},
    {"key set above the readback bound",
     make_strings_column(many_keys, {}, stream),
     identity_offsets_plan,
     6,
     6},
  };
  auto hint_of = [](simpatico::compressed_table const& table) {
    auto const& nodes = table.columns.front().plan_tree->nodes;
    auto const node   = std::find_if(nodes.begin(), nodes.end(), [](simpatico::PlanNode const& n) {
      return n.op == "dictionary";
    });
    expect(node != nodes.end(), "dictionary hint: plan has no dictionary node");
    return node->dictionary_key_width_hint;
  };
  auto verify = [&](shape const& s,
                    char const* producer,
                    simpatico::compressed_table const& table,
                    std::int64_t expected) {
    auto const context = std::string("dictionary hint: ") + s.label + ", " + producer;
    expect(hint_of(table) == expected, (context + ": value").c_str());
    auto out = simpatico::decompress(table, stream, mr);
    expect(out != nullptr && out->num_columns() == 1 &&
             columns_equal_any(s.input->view(), out->view().column(0), stream),
           (context + ": data mismatch").c_str());
  };
  for (auto const& s : shapes) {
    auto ct =
      simpatico::compress_with_plan(cudf::table_view{{s.input->view()}}, s.plan, stream, mr);
    verify(s, "encode", ct, s.encode_expected);
    TmpFile tmp;
    std::string werr = simpatico::write_compressed_table(ct, tmp.path);
    expect(werr.empty(), "dictionary hint: write error");
    std::string rerr;
    auto from_file = simpatico::read_compressed_table(tmp.path, stream, mr, &rerr);
    expect(rerr.empty(), "dictionary hint: file read error");
    verify(s, "file read", from_file, s.read_expected);
    std::string merr;
    auto from_memory = memory_reread("dictionary_key_width_hint", ct, merr);
    expect(merr.empty(), "dictionary hint: memory read error");
    verify(s, "memory read", from_memory, s.read_expected);
  }
}

// A stored key width whose extent matches the keys' chars but not their offsets must fail the
// decode that uses it: keys "a" and "bcd" at offsets [0, 1, 4] read back as "ab" and "cd" at
// width 2. A leaf dictionary is read back without it, measuring its keys, so it still decodes.
void test_dictionary_stored_key_width_checked()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  std::vector<std::string> values(2048);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = i % 3 == 0 ? "bcd" : "a";
  auto const input = make_strings_column(values, {}, stream);
  struct case_t {
    char const* plan;
    bool reads_width;
  };
  case_t const cases[] = {{"input -> dictionary\n", false},
                          {"input -> dictionary -> keys_offsets, keys_chars, indices\n"
                           "dictionary.indices -> bitpack\n",
                           true}};
  for (auto const& [plan, reads_width] : cases) {
    auto const context = std::string("stored key width (") + plan + "): ";
    auto ct = simpatico::compress_with_plan(cudf::table_view{{input->view()}}, plan, stream, mr);
    auto& nodes = ct.columns.front().plan_tree->nodes;
    auto node =
      std::find_if(nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "dictionary"; });
    expect(node != nodes.end() && node->dictionary_key_width_hint == 0,
           (context + "the variable-width keys store width 0").c_str());

    std::string error;
    auto intact = memory_reread("stored_key_width_intact", ct, error);
    expect(error.empty(), (context + "intact read").c_str());
    auto out = simpatico::decompress(intact, stream, mr);
    expect(out != nullptr && columns_equal_any(input->view(), out->view().column(0), stream),
           (context + "the intact table decodes").c_str());

    // A write takes the width of a dictionary node's own rep over its hint.
    node->dictionary_key_width_hint = 2;
    if (auto* rep = dynamic_cast<simpatico::dictionary_compressed_representation*>(node->rep.get()))
      rep->constant_key_width = 2;
    auto corrupt = memory_reread("stored_key_width_corrupt", ct, error);
    expect(error.empty(), (context + "a width matching the chars extent reads").c_str());
    if (reads_width) {
      expect(throws<std::runtime_error>([&] { (void)simpatico::decompress(corrupt, stream, mr); }),
             (context + "a width the offsets contradict fails the decode").c_str());
    } else {
      auto measured = simpatico::decompress(corrupt, stream, mr);
      expect(
        measured != nullptr && columns_equal_any(input->view(), measured->view().column(0), stream),
        (context + "a leaf measures its keys").c_str());
    }
  }
}

// 5. Multi-column: three columns with three different plans in one file.
//    Verifies the column loop in write/read and that per-column plans don't bleed.
void test_multi_column()
{
  auto t = make_int32_table(3, 2048, 21);
  io_roundtrip("multi_column",
               t->view(),
               "input -> delta -> differences\n"
               "delta.differences -> rle -> values, runs\n"
               "delta.differences.values -> bitpack\n"
               "delta.differences.runs -> bitpack\n"
               "---\n"
               "input -> for -> deltas, references\n"
               "for.deltas -> bitpack\n"
               "---\n"
               "input -> for -> deltas, references\n");
}

// Selective decompression preserves requested order and duplicates, accepts an
// empty projection, rejects invalid indices, and never touches an unselected
// column. Exercise all three overload families.
void test_selective_decompression()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto t                    = make_int32_table(3, 2048, 29);
  auto ct                   = simpatico::compress_with_plan(t->view(),
                                          "input -> for -> deltas, references\n"
                                                            "---\n"
                                                            "input -> delta -> differences\n"
                                                            "delta.differences -> bitpack\n"
                                                            "---\n"
                                                            "input -> bitpack\n",
                                          stream,
                                          mr);

  // If an implementation accidentally decompresses every column before
  // projecting, this deliberately invalid unselected column makes that visible.
  ct.columns[1].plan_tree.reset();

  std::vector<std::size_t> reordered_with_duplicate{2, 0, 2};
  auto sequential = simpatico::decompress(ct, reordered_with_duplicate, stream, mr);
  expect(sequential != nullptr, "selective sequential: decompress returned null");
  expect_selected_columns(
    "selective sequential", *sequential, t->view(), reordered_with_duplicate, stream);

  std::vector<std::size_t> reordered{2, 0};
  auto threaded = simpatico::decompress(ct, reordered, 2, mr);
  expect(threaded != nullptr, "selective threaded: decompress returned null");
  expect_selected_columns("selective threaded", *threaded, t->view(), reordered, stream);

  simpatico::stream_pool pool;
  expect(pool.init(2), "selective stream_pool: init failed");
  auto pooled = simpatico::decompress(ct, reordered, pool, mr);
  pool.sync_all();
  expect(pooled != nullptr, "selective stream_pool: decompress returned null");
  expect_selected_columns("selective stream_pool", *pooled, t->view(), reordered, stream);

  std::vector<std::size_t> empty_selection;
  auto empty = simpatico::decompress(ct, empty_selection, stream, mr);
  expect(empty != nullptr && empty->num_columns() == 0, "selective empty: expected an empty table");

  std::vector<std::size_t> invalid{0, 3};
  bool threw = false;
  try {
    (void)simpatico::decompress(ct, invalid, stream, mr);
  } catch (std::runtime_error const&) {
    threw = true;
  }
  expect(threw, "selective invalid: expected out-of-range exception");
}

// The subset in-memory reader must reconstruct only requested columns. Its
// payload callback is instrumented so this test checks I/O exclusion directly,
// in addition to metadata, order, duplicate, empty, and error behavior.
void test_memory_subset_read()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto t                    = make_int32_table(3, 2048, 37);
  auto ct                   = simpatico::compress_with_plan(t->view(),
                                          "input -> for -> deltas, references\n"
                                                            "---\n"
                                                            "input -> delta -> differences\n"
                                                            "delta.differences -> bitpack\n"
                                                            "---\n"
                                                            "input -> bitpack\n",
                                          stream,
                                          mr,
                                                            {"first", "second", "third"});

  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  auto const herr =
    simpatico::build_compressed_table_header(ct, header, buffers, payload_bytes, stream);
  expect(herr.empty(), ("memory subset: header error: " + herr).c_str());

  std::vector<std::uint8_t> payload(payload_bytes);
  stream.sync();
  for (auto const& b : buffers) {
    if (b.size_bytes == 0 || b.device_ptr == nullptr) continue;
    expect(cudaMemcpy(payload.data() + b.offset,
                      b.device_ptr,
                      static_cast<std::size_t>(b.size_bytes),
                      cudaMemcpyDeviceToHost) == cudaSuccess,
           "memory subset: payload staging copy failed");
  }

  auto const descriptions = ct.describe(stream);
  std::vector<std::size_t> buffer_owner;
  for (std::size_t ci = 0; ci < ct.num_columns(); ++ci) {
    for (auto const& leaf : descriptions[ci]) {
      for (std::size_t bi = 0; bi < leaf.buffers.size(); ++bi)
        buffer_owner.push_back(ci);
    }
  }
  expect(buffer_owner.size() == buffers.size(), "memory subset: buffer owner map mismatch");

  bool fetched_first      = false;
  bool fetched_third      = false;
  std::size_t fetch_count = 0;
  simpatico::payload_fetch_fn fetch =
    [&](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
      ++fetch_count;
      auto const it = std::find_if(buffers.begin(), buffers.end(), [&](auto const& b) {
        return b.offset == off && b.size_bytes == sz;
      });
      expect(it != buffers.end(), "memory subset: fetched unknown payload range");
      auto const bi    = static_cast<std::size_t>(std::distance(buffers.begin(), it));
      auto const owner = buffer_owner[bi];
      expect(owner != 1, "memory subset: fetched unselected second column");
      fetched_first = fetched_first || owner == 0;
      fetched_third = fetched_third || owner == 2;
      if (cudaMemcpyAsync(dst, payload.data() + off, sz, cudaMemcpyHostToDevice, s.get()) !=
          cudaSuccess)
        throw std::runtime_error("memory subset: fetch copy failed");
    };

  std::vector<std::size_t> selected{2, 0, 2};
  std::string rerr;
  auto subset =
    simpatico::read_compressed_table_subset_from_memory(header, fetch, selected, stream, mr, &rerr);
  expect(rerr.empty(), ("memory subset: read error: " + rerr).c_str());
  expect(subset.num_columns() == selected.size(), "memory subset: compressed column count");
  expect(subset.columns[0].name == std::optional<std::string>{"third"} &&
           subset.columns[1].name == std::optional<std::string>{"first"} &&
           subset.columns[2].name == std::optional<std::string>{"third"},
         "memory subset: names do not preserve selection order and duplicates");
  expect(fetch_count > 0 && fetched_first && fetched_third,
         "memory subset: selected payloads were not fetched");

  auto out = simpatico::decompress(subset, stream, mr);
  expect(out != nullptr, "memory subset: decompress returned null");
  expect_selected_columns("memory subset", *out, t->view(), selected, stream);

  std::size_t empty_fetch_count = 0;
  simpatico::payload_fetch_fn empty_fetch =
    [&](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) { ++empty_fetch_count; };
  std::vector<std::size_t> empty_selection;
  rerr.clear();
  auto empty = simpatico::read_compressed_table_subset_from_memory(
    header, empty_fetch, empty_selection, stream, mr, &rerr);
  expect(rerr.empty(), "memory subset empty: unexpected read error");
  expect(empty.num_columns() == 0, "memory subset empty: expected zero columns");
  expect(empty_fetch_count == 0, "memory subset empty: payload callback was invoked");

  std::vector<std::size_t> invalid{0, 3};
  rerr.clear();
  auto invalid_result = simpatico::read_compressed_table_subset_from_memory(
    header, empty_fetch, invalid, stream, mr, &rerr);
  expect(!rerr.empty(), "memory subset invalid: expected an error");
  expect(invalid_result.num_columns() == 0, "memory subset invalid: expected empty result");
  expect(empty_fetch_count == 0, "memory subset invalid: payload callback was invoked");
}

// 6. Column names survive write→read.
void test_column_names_survive()
{
  auto t = make_int32_table(2, 1024, 3);
  io_roundtrip("column_names_survive",
               t->view(),
               "input -> for -> deltas, references\n"
               "---\n"
               "input -> for -> deltas, references\n",
               {"price", "volume"});
}

// 7. Zero-row table: edge case that should produce an empty but valid file
//    that round-trips without error.
void test_zero_rows()
{
  auto t = make_int32_table(1, 0, 0);
  io_roundtrip("zero_rows",
               t->view(),
               "input -> delta -> differences\n"
               "delta.differences -> rle -> values, runs\n"
               "delta.differences.values -> bitpack\n"
               "delta.differences.runs -> bitpack\n");
}

// 8. Error: file does not exist.
void test_error_not_found()
{
  std::string err;
  auto ct = simpatico::read_compressed_table("/nonexistent/path/that/does/not/exist.hpln",
                                             cudf::get_default_stream(),
                                             rmm::mr::get_current_device_resource_ref(),
                                             &err);
  expect(!err.empty(), "error_not_found: expected non-empty error");
  expect(ct.columns.empty(), "error_not_found: expected empty result");
}

// Error: a stored edge that names a channel its producer does not output is reported through the
// reader's error string, not thrown and not wired to another channel.
void test_error_unknown_edge_channel()
{
  auto t         = make_int32_table(1, 4096, 17);
  auto ct        = simpatico::compress_with_plan(t->view(),
                                          "input -> for -> deltas, references\n"
                                                 "for.deltas -> bitpack\n",
                                          cudf::get_default_stream(),
                                          rmm::mr::get_current_device_resource_ref());
  auto& producer = ct.columns[0].plan_tree->nodes[1];
  expect(producer.op == "for" && producer.children.size() == 1, "error_unknown_edge: plan shape");
  producer.children.front().channel = "unknown";
  std::string err;
  auto const reread = memory_reread("error_unknown_edge", ct, err);
  expect(err.find("does not output") != std::string::npos,
         ("error_unknown_edge: unexpected error '" + err + "'").c_str());
  expect(reread.columns.empty(), "error_unknown_edge: expected empty result");
}

// Error: a non-HPLN file (garbage) is rejected rather than crashing.
void test_error_garbage()
{
  TmpFile tmp;
  {
    std::ofstream f(tmp.path, std::ios::binary);
    f.write("garbage data", 12);
  }
  std::string err;
  auto ct = simpatico::read_compressed_table(
    tmp.path, cudf::get_default_stream(), rmm::mr::get_current_device_resource_ref(), &err);
  expect(!err.empty(), "error_garbage: expected non-empty error");
  expect(ct.columns.empty(), "error_garbage: expected empty result");
}

// Error: wrong magic bytes.
void test_error_bad_magic()
{
  TmpFile tmp;
  {
    std::ofstream f(tmp.path, std::ios::binary);
    char bad[] = {'X', 'X', 'X', 'X', 8, 0, 0};
    f.write(bad, sizeof(bad));
  }
  std::string err;
  auto ct = simpatico::read_compressed_table(
    tmp.path, cudf::get_default_stream(), rmm::mr::get_current_device_resource_ref(), &err);
  expect(!err.empty(), "error_bad_magic: expected non-empty error");
}

// Malformed/incompatible codec metadata must be rejected while parsing, before
// payload allocation/fetch or a codec call. Construct only the header prefix
// through the format byte: parsing an accepted format would hit a truncated
// buffer count instead, which must not satisfy these assertions.
void test_nvcomp_payload_compatibility()
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  for (bool cascaded : {false, true}) {
    for (std::uint8_t format :
         {std::uint8_t{0}, std::uint8_t{5}, std::uint8_t{6}, std::uint8_t{255}}) {
      bool const matches     = format == (NVCOMP_VER_MAJOR >= 6 ? 6 : 5);
      bool const unavailable = cascaded && NVCOMP_VER_MAJOR >= 6;
      if (matches && !unavailable) continue;
      std::vector<std::uint8_t> header{'H', 'P', 'L', 'N', 19};
      auto append = [&](std::uint64_t value, int bytes) {
        for (int i = 0; i < bytes; ++i)
          header.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
      };
      append(1, 2);  // columns
      append(0, 2);  // name length
      append(static_cast<std::uint8_t>(cudf::type_id::INT32), 1);
      append(0, 4);           // scale
      append(1, 8);           // rows
      append(0, 1);           // all-valid
      append(0, 2);           // nodes
      append(1, 2);           // leaves
      append(0, 4);           // node index
      append(0xffffffff, 4);  // own representation
      append(static_cast<std::uint8_t>(cascaded ? simpatico::OpId::NvcompCascaded
                                                : simpatico::OpId::Ans),
             1);
      append(static_cast<std::uint8_t>(cudf::type_id::INT32), 1);
      append(1, 8);                 // leaf rows
      append(cascaded ? 4 : 2, 1);  // metadata kind
      append(4, 8);                 // uncompressed bytes
      append(static_cast<std::int32_t>(cudf::type_id::INT32), 4);
      if (cascaded) {
        append(1, 4);  // deltas
        append(2, 4);  // RLEs
        append(1, 4);  // bitpack
      }
      append(format, 1);
      bool fetched = false;
      std::string error;
      auto result = simpatico::read_compressed_table_from_memory(
        header,
        [&](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) { fetched = true; },
        stream,
        mr,
        &error);
      expect(result.columns.empty() && !fetched,
             "incompatible codec rejected before payload fetch");
      auto const expected = matches ? "unavailable with nvCOMP 6" : "incompatible payload format";
      expect(error.find(expected) != std::string::npos, "codec metadata compatibility error");
    }
  }
}

// An nvCOMP frame whose header no longer describes its chunks gives them no bytes, which nvCOMP
// decodes to nothing without an error. The decode's session fails once it completes instead.
void test_nvcomp_corrupt_frame_fails_decode()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto t                    = make_int32_table(1, 300000, 7);
  // Header words: the chunk count, the chunk size, then each chunk's compressed size.
  std::pair<char const*, std::size_t> const corruptions[] = {{"a chunk count of 0", 0},
                                                             {"chunk 1 of no bytes", 24}};
  for (auto const& [what, offset] : corruptions) {
    auto ct     = simpatico::compress_with_plan(t->view(), "input -> ans\n", stream, mr);
    auto& nodes = ct.columns.front().plan_tree->nodes;
    auto node   = std::find_if(
      nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "ans" && n.rep; });
    expect(node != nodes.end(), "corrupt nvcomp frame: plan has no ans leaf");
    auto const* rep = dynamic_cast<simpatico::nvcomp_payload_rep const*>(node->rep.get());
    expect(rep != nullptr && rep->payload_size() > offset + 8,
           "corrupt nvcomp frame: the leaf holds a multi-chunk frame");
    auto const intact =
      simpatico::decompress_standalone_representation(node->rep.get(), stream, mr, nullptr);
    expect(intact != nullptr && columns_equal_any(t->view().column(0), intact->view(), stream),
           "corrupt nvcomp frame: the intact frame decodes");
    cuda_check(
      cudaMemsetAsync(static_cast<std::uint8_t*>(const_cast<void*>(rep->payload_data())) + offset,
                      0,
                      8,
                      stream.get()));
    expect(throws<std::runtime_error>([&] {
             (void)simpatico::decompress_standalone_representation(
               node->rep.get(), stream, mr, nullptr);
           }),
           (std::string("corrupt nvcomp frame: ") + what + " fails the decode").c_str());
  }
}

// The small-dictionary decode sizes its output from the stored longest key and decoded chars. One
// that understates either only bounds the gather, and the decode fails once its session completes.
void test_dictionary_stored_sizes_checked()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  std::vector<std::string> const keys{"A", "BB", "CCC", "DDDDDDDD", "EEEEEEEEEEEEEEEEEEEE"};
  std::vector<std::string> values(5000);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = keys[(i * 3 + i / 11) % keys.size()];
  auto const input = make_strings_column(values, {}, stream);
  auto ct          = simpatico::compress_with_plan(
    cudf::table_view{{input->view()}}, "input -> dictionary\n", stream, mr);
  auto& nodes = ct.columns.front().plan_tree->nodes;
  auto node   = std::find_if(
    nodes.begin(), nodes.end(), [](auto const& n) { return n.op == "dictionary" && n.rep; });
  expect(node != nodes.end(), "dictionary stored sizes: plan has no dictionary leaf");
  auto* rep = dynamic_cast<simpatico::dictionary_compressed_representation*>(node->rep.get());
  expect(rep != nullptr && rep->max_key_bytes == 20 && rep->decoded_chars > 0,
         "dictionary stored sizes: the leaf stores its longest key and decoded chars");
  auto const max_key_bytes = rep->max_key_bytes;
  auto const decoded_chars = rep->decoded_chars;
  auto const decode        = [&] {
    return simpatico::decompress_standalone_representation(node->rep.get(), stream, mr, nullptr);
  };
  auto const intact = decode();
  expect(intact != nullptr && strings_equal(input->view(), intact->view(), stream),
         "dictionary stored sizes: the intact leaf decodes");

  struct corruption {
    char const* what;
    std::int32_t max_key_bytes;
    std::int64_t decoded_chars;
  };
  corruption const corruptions[] = {
    {"a longest key below the real one", max_key_bytes - 1, decoded_chars},
    {"decoded chars below the real count", max_key_bytes, decoded_chars - 7},
    {"decoded chars above the real count", max_key_bytes, decoded_chars + 16},
  };
  for (auto const& c : corruptions) {
    rep->max_key_bytes = c.max_key_bytes;
    rep->decoded_chars = c.decoded_chars;
    expect(throws<std::runtime_error>([&] { (void)decode(); }),
           (std::string("dictionary stored sizes: ") + c.what + " fails the decode").c_str());
  }
  rep->max_key_bytes  = max_key_bytes;
  rep->decoded_chars  = decoded_chars;
  auto const restored = decode();
  expect(restored != nullptr && strings_equal(input->view(), restored->view(), stream),
         "dictionary stored sizes: the leaf decodes again with its real sizes");
}

// Reconstruction must preserve the format, and must guard callers that do not
// come through the .hpln parser (e.g. the decode bridge).
void test_nvcomp_reconstruction_metadata()
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  for (bool cascaded : {false, true}) {
    for (std::uint8_t format :
         {std::uint8_t{0}, std::uint8_t{5}, std::uint8_t{6}, std::uint8_t{255}}) {
      simpatico::leaf_meta_v meta;
      if (cascaded) {
        meta = simpatico::leaf_meta::nvcomp_cascaded{
          0, static_cast<std::int32_t>(cudf::type_id::INT32), 1, 2, 1, format};
      } else {
        meta =
          simpatico::leaf_meta::ans{0, static_cast<std::int32_t>(cudf::type_id::INT32), format};
      }
      std::vector<std::unique_ptr<cudf::column>> channels;
      channels.push_back(cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::UINT8}, 0, cudf::mask_state::UNALLOCATED, stream, mr));
      std::string error;
      auto rep = simpatico::reconstruct_representation(cascaded ? "nvcomp_cascaded" : "ans",
                                                       {"output"},
                                                       std::move(channels),
                                                       stream,
                                                       mr,
                                                       &error,
                                                       meta);
      bool const supported =
        format == (NVCOMP_VER_MAJOR >= 6 ? 6 : 5) && !(cascaded && NVCOMP_VER_MAJOR >= 6);
      if (!supported) {
        expect(!rep && !error.empty(), "reconstruction rejects incompatible codec metadata");
        continue;
      }
      expect(rep != nullptr && error.empty(), "compatible codec reconstructs");
      auto const described = rep->describe_meta();
      auto const restored_format =
        cascaded ? std::get<simpatico::leaf_meta::nvcomp_cascaded>(described).payload_format
                 : std::get<simpatico::leaf_meta::ans>(described).payload_format;
      expect(restored_format == format, "reconstruction preserves codec format in describe_meta");

      // Directly constructed representations must also reject a mismatched
      // format, even when the empty payload would otherwise bypass the codec.
      auto const other_format = static_cast<std::uint8_t>(format == 5 ? 6 : 5);
      if (cascaded) {
        dynamic_cast<simpatico::cascaded_compressed_representation&>(*rep).payload_format =
          other_format;
      } else {
        dynamic_cast<simpatico::ans_compressed_representation&>(*rep).payload_format = other_format;
      }
      bool rejected = false;
      try {
        (void)simpatico::decompress_standalone_representation(rep.get(), stream, mr, &error);
      } catch (std::runtime_error const& e) {
        rejected =
          std::string_view(e.what()).find("incompatible payload format") != std::string_view::npos;
      }
      expect(rejected, "standalone decode rejects incompatible codec metadata");
    }
  }
}

// Error: correct magic but unsupported version number.
void test_error_bad_version()
{
  for (std::uint8_t version : {std::uint8_t{12}, std::uint8_t{13}, std::uint8_t{99}}) {
    std::vector<std::uint8_t> header{'H', 'P', 'L', 'N', version, 0, 0};
    bool fetched = false;
    std::string error;
    auto result = simpatico::read_compressed_table_from_memory(
      header,
      [&](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) { fetched = true; },
      cudf::get_default_stream(),
      rmm::mr::get_current_device_resource_ref(),
      &error);
    expect(result.columns.empty() && !fetched, "old/unknown file version rejected before fetch");
    expect(error.find("unsupported version") != std::string::npos,
           "unsupported file version error");
  }
}

// Error: identity on a STRING column has no single contiguous payload buffer;
// build_compressed_table_header must reject it loudly and clear its outputs.
// identity on a STRING column decomposes via str_split, so it round-trips to
// file (both the file path and the in-memory pin path).
void test_identity_string_roundtrip()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto input                = make_string_table(128, stream);
  io_roundtrip("identity_string", input->view(), "input -> identity\n");
  memory_roundtrip("identity_string_mem", input->view(), "input -> identity\n");
}

// The two production STRING plan shapes from plans/tpch_sf1000 (customer/
// supplier): variable-length "address" (offsets delta -> ans) and constant-
// length "phone" (offsets delta -> rle with terminal runs/values). Exercised
// through BOTH the file path and the in-memory pin path — the shapes the
// rerouted sf1000 plans serialize in production.
void test_str_split_plan_shapes_roundtrip()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();

  std::vector<std::string> addresses;
  std::vector<std::string> phones;
  addresses.reserve(512);
  phones.reserve(512);
  for (int i = 0; i < 512; ++i) {
    addresses.push_back("No. " + std::to_string((i * 37) % 990) + " Elm Street, Apt " +
                        std::to_string(i % 97));
    char buf[16];
    std::snprintf(buf,
                  sizeof(buf),
                  "%02d-%03d-%03d-%03d",
                  i % 100,
                  (i * 7) % 1000,
                  (i * 13) % 1000,
                  (i * 31) % 1000);
    phones.emplace_back(buf);  // constant length 14 — one RLE run of offset deltas
  }
  auto addr_tbl  = make_strings_table(addresses, {}, stream);
  auto phone_tbl = make_strings_table(phones, {}, stream);

  std::string const address_dsl =
    "input -> str_split -> offsets, chars\n"
    "str_split.offsets -> delta -> differences\n"
    "str_split.chars -> deflate\n"
    "str_split.offsets.differences -> ans\n";
  std::string const phone_dsl =
    "input -> str_split -> offsets, chars\n"
    "str_split.offsets -> delta -> differences\n"
    "str_split.offsets.differences -> rle -> runs, values\n"
    "str_split.chars -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "str_split.chars.packed -> deflate\n"
    "str_split.chars.chunk_count -> rle -> runs, values\n"
    "str_split.chars.chunk_bits -> bitcomp\n"
    "str_split.chars.chunk_min -> rle -> runs, values\n";

  io_roundtrip("str_split_address_shape", addr_tbl->view(), address_dsl);
  io_roundtrip("str_split_phone_shape", phone_tbl->view(), phone_dsl);
  memory_roundtrip("str_split_address_shape_mem", addr_tbl->view(), address_dsl);
  memory_roundtrip("str_split_phone_shape_mem", phone_tbl->view(), phone_dsl);

  // Bare terminal: the str_split rep itself is the node's stored leaf.
  std::string const bare_dsl = "input -> str_split\n";
  io_roundtrip("str_split_bare_terminal", addr_tbl->view(), bare_dsl);
  memory_roundtrip("str_split_bare_terminal_mem", addr_tbl->view(), bare_dsl);
}

// OnPair as str_split's chars codec, the comment-column shape: the four OnPair channels and
// its leaf metadata survive both serialization paths, and the strings decode exactly.
void test_str_split_onpair_roundtrip()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  char const* words[]       = {"carefully",
                               "final",
                               "deposits",
                               "sleep",
                               "furiously",
                               "pending",
                               "ironic",
                               "requests",
                               "boost",
                               "quickly"};
  std::vector<std::string> comments;
  comments.reserve(20000);
  for (int i = 0; i < 20000; ++i) {
    std::string s;
    for (int w = 0; w < 3 + i % 5; ++w) {
      s += words[(i * 7 + w * 3) % 10];
      s += ' ';
    }
    comments.push_back(s + std::to_string(i % 913));
  }
  auto tbl = make_strings_table(comments, {}, stream);
  std::vector<std::string> empty_rows(64, "");
  auto empty_tbl = make_strings_table(empty_rows, {}, stream);
  // Random bytes parse to about one code per byte, more than a segment's scratch slot
  // holds, so every segment takes the encoder's overflow path; the long strings make
  // string-aligned segments longer than segment_bytes.
  std::mt19937 rng(7);
  std::vector<std::string> noise(4000);
  for (std::size_t i = 0; i < noise.size(); ++i) {
    noise[i].resize(i % 997 == 0 ? 5000 : 1 + rng() % 200);
    for (auto& c : noise[i])
      c = static_cast<char>(rng());
  }
  auto noise_tbl = make_strings_table(noise, {}, stream);

  // onpair_strings parses each string on its own; the leaf records it.
  for (std::string const op : {"onpair", "onpair_strings"}) {
    std::string const name = "str_split_" + op;
    std::string const dsl =
      "input -> str_split -> offsets, chars\n"
      "str_split.offsets -> delta -> differences\n"
      "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
      "str_split.chars -> " +
      op + "\n";
    io_roundtrip(name.c_str(), tbl->view(), dsl);
    memory_roundtrip((name + "_mem").c_str(), tbl->view(), dsl);

    auto ct = simpatico::compress_with_plan(
      tbl->view(), dsl, stream, rmm::mr::get_current_device_resource_ref());
    bool found              = false;
    auto const descriptions = ct.describe(stream);
    for (auto const& ld : descriptions[0]) {
      if (ld.kind != simpatico::OpId::OnPair) continue;
      found         = true;
      auto const* m = std::get_if<simpatico::leaf_meta::onpair>(&ld.meta);
      expect(m && m->n_tokens > 0 && m->code_bits > 0 && (m->w == 8 || m->w == 16),
             "onpair leaf records its code count, width and plane layout");
      expect(m && m->string_aligned == (op == "onpair_strings"),
             "onpair leaf records whether it parsed strings on their own");
      std::vector<std::string> names;
      for (auto const& bd : ld.buffers)
        names.push_back(bd.name);
      expect(names == std::vector<std::string>{"codes", "sidecar", "dict", "lens"},
             "onpair leaf stores codes, sidecar, dict and lens");
    }
    expect(found, "the plan has an onpair leaf");

    io_roundtrip((name + "_empty_chars").c_str(), empty_tbl->view(), dsl);
    io_roundtrip((name + "_incompressible").c_str(), noise_tbl->view(), dsl);
  }
}

// The same strings with INT64 offsets, as cuDF stores columns past its large-strings threshold.
std::unique_ptr<cudf::table> with_int64_offsets(cudf::table_view t, ::cuda::stream_ref stream)
{
  auto mr = rmm::mr::get_current_device_resource_ref();
  cudf::strings_column_view const sv(t.column(0));
  auto offsets       = cudf::cast(sv.offsets(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
  auto const n_chars = static_cast<std::size_t>(sv.chars_size(stream));
  auto chars = simpatico::copy_column_data_buffer(sv.chars_begin(stream), n_chars, stream, mr);
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(cudf::make_strings_column(sv.size(),
                                           std::move(offsets),
                                           simpatico::strings_data_buffer(std::move(chars)),
                                           sv.null_count(),
                                           cudf::copy_bitmask(t.column(0), stream, mr)));
  return std::make_unique<cudf::table>(std::move(cols));
}

// onpair_strings answers equality / IN from its codes, decoding nothing: compared with a host
// reference over repeated values, empty strings, prefixes of other values, values longer than a
// token or a segment, literals absent from the column (one needing a byte no row has) and
// nulls, with INT32 and INT64 offsets, compressed and stored offsets, and after a reload.
void test_onpair_strings_equality()
{
  ::cuda::stream_ref stream            = cudf::get_default_stream();
  auto mr                              = rmm::mr::get_current_device_resource_ref();
  std::vector<std::string> const kinds = {"DELIVER IN PERSON",
                                          "COLLECT COD",
                                          "NONE",
                                          "TAKE BACK RETURN",
                                          "abc",
                                          "abcd",
                                          "ab",
                                          "",
                                          "furiously regular deposits sleep carefully"};
  std::mt19937 rng(11);
  std::vector<std::string> values(30000);
  std::vector<bool> valid(values.size(), true);
  std::string const long_value(5000, 'q');
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i % 4999 == 0) {
      values[i] = long_value;
    } else if (i % 3 == 0) {
      values[i] = "row " + std::to_string(rng() % 2000);
    } else {
      values[i] = kinds[rng() % kinds.size()];
    }
    valid[i] = i % 37 != 0;
  }
  std::vector<std::vector<std::string>> const queries = {
    {"NONE"},
    {"abc"},
    {"abcd", "ab"},
    {""},
    {"row 7", "row 1999", "row 2001"},
    {"NONF"},
    {"\xff\xfe"},
    {long_value},
    {"DELIVER IN PERSON", "TAKE BACK RETURN", "COLLECT COD", "missing value"},
    {"furiously regular deposits sleep carefully"},
  };

  auto check = [&](simpatico::PlanTree const& tree, bool nullable, std::string const& label) {
    expect(simpatico::probe_column(tree).can_answer_equality,
           (label + ": onpair_strings reports that it answers equality").c_str());
    for (auto const& query : queries) {
      simpatico::decode_predicate pred;
      pred.equals_any = query;
      std::string error;
      auto const decodes = simpatico::onpair_decode_launches();
      auto hits          = simpatico::decompress_column(tree, stream, mr, &error, &pred);
      expect(simpatico::onpair_decode_launches() == decodes,
             (label + ": equality is answered from the codes, decoding no characters").c_str());
      expect(hits && hits->type().id() == cudf::type_id::BOOL8 &&
               hits->size() == static_cast<cudf::size_type>(values.size()),
             (label + ": onpair_strings equality returns BOOL8 per row").c_str());
      std::vector<std::uint8_t> got(values.size());
      cuda_check(cudaMemcpyAsync(got.data(),
                                 hits->view().data<std::uint8_t>(),
                                 got.size(),
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
      std::vector<cudf::bitmask_type> mask(hits->nullable() ? cudf::num_bitmask_words(hits->size())
                                                            : 0);
      if (hits->nullable()) {
        cuda_check(cudaMemcpyAsync(mask.data(),
                                   hits->view().null_mask(),
                                   mask.size() * sizeof(mask[0]),
                                   cudaMemcpyDeviceToHost,
                                   stream.get()));
      }
      stream.sync();
      expect(hits->nullable() == nullable,
             (label + ": onpair_strings equality propagates nulls").c_str());
      for (std::size_t i = 0; i < values.size(); ++i) {
        bool const is_valid = !nullable || ((mask[i / 32] >> (i % 32)) & 1u);
        if (nullable && is_valid != valid[i])
          throw std::runtime_error(label + ": equality null mask differs");
        if (!is_valid) continue;
        bool const want = std::find(query.begin(), query.end(), values[i]) != query.end();
        if ((got[i] != 0) != want) {
          throw std::runtime_error(label + ": onpair_strings equality differs at row " +
                                   std::to_string(i) + " for '" + query.front().substr(0, 40) +
                                   "'");
        }
      }
    }
  };

  std::pair<char const*, std::string> const plans[] = {
    {"compressed offsets",
     "input -> str_split -> offsets, chars\n"
     "str_split.offsets -> delta -> differences\n"
     "str_split.offsets.differences -> bitpack\n"
     "str_split.chars -> onpair_strings\n"},
    {"stored offsets",
     "input -> str_split -> offsets, chars\n"
     "str_split.chars -> onpair_strings\n"},
  };
  for (bool const nullable : {false, true}) {
    auto tbl32 = make_strings_table(values, nullable ? valid : std::vector<bool>{}, stream);
    auto tbl64 = with_int64_offsets(tbl32->view(), stream);
    for (auto const* tbl : {tbl32.get(), tbl64.get()}) {
      for (auto const& [plan_name, plan] : plans) {
        std::string const label = std::string(plan_name) +
                                  (tbl == tbl64.get() ? ", INT64 offsets" : ", INT32 offsets") +
                                  (nullable ? ", nullable" : "");
        auto ct = simpatico::compress_with_plan(tbl->view(), plan, stream, mr);
        check(*ct.columns[0].plan_tree, nullable, label);
        std::string rerr;
        auto reloaded = memory_reread(label.c_str(), ct, rerr);
        expect(rerr.empty(), (label + ": read error: " + rerr).c_str());
        check(*reloaded.columns[0].plan_tree, nullable, label + ", reloaded");
      }
    }
  }
  auto plain =
    simpatico::compress_with_plan(make_strings_table(kinds, {}, stream)->view(),
                                  "input -> str_split -> offsets, chars\nstr_split.offsets -> "
                                  "bitpack\nstr_split.chars -> onpair\n",
                                  stream,
                                  mr);
  expect(!simpatico::probe_column(*plain.columns[0].plan_tree).can_answer_equality,
         "plain onpair, whose tokens span rows, does not answer equality");
}

// A DECIMAL column under OnPair keeps its scale through both serialization paths.
void test_onpair_decimal_scale()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  std::vector<std::int64_t> host(5000);
  for (std::size_t i = 0; i < host.size(); ++i)
    host[i] = static_cast<std::int64_t>(i % 97) * 125;
  auto col = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                           static_cast<cudf::size_type>(host.size()),
                                           cudf::mask_state::UNALLOCATED);
  cuda_check(cudaMemcpy(col->mutable_view().head<std::int64_t>(),
                        host.data(),
                        host.size() * sizeof(host[0]),
                        cudaMemcpyHostToDevice));
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  cudf::table const tbl(std::move(cols));
  io_roundtrip("onpair_decimal_scale", tbl.view(), "input -> onpair\n");
  memory_roundtrip("onpair_decimal_scale_mem", tbl.view(), "input -> onpair\n");
}

// A terminal codec's outputs cannot be named: its metadata lives on its leaf, so named
// outputs would decode in memory but not after a reload.
void test_terminal_outputs_unnamed()
{
  for (std::string const step : {"str_split.chars -> onpair -> codes, sidecar, dict, lens",
                                 "str_split.chars -> onpair_strings -> codes, sidecar, dict, lens",
                                 "str_split.chars -> deflate -> output"}) {
    std::vector<simpatico::plan_step> steps;
    std::string error;
    bool const parsed = simpatico::parse_plan_dsl(
      "input -> str_split -> offsets, chars\n" + step + "\n", &steps, &error);
    expect(!parsed && error.find("cannot be named") != std::string::npos,
           ("named terminal outputs rejected: " + step).c_str());
  }
}

struct aligned_leaf_resource {
  ::cuda::mr::device_resource_ref upstream;
  std::vector<std::size_t>* allocations;
  std::size_t offset    = 0;
  std::size_t max_bytes = std::numeric_limits<std::size_t>::max();

  void record_allocation(std::size_t bytes, std::size_t alignment)
  {
    allocations->push_back(bytes);
    expect(bytes <= max_bytes, "leaf allocation exceeds the test's bounded resource");
    expect(offset == 0 ? alignment >= rmm::CUDA_ALLOCATION_ALIGNMENT : alignment == 1,
           "leaf allocations request the expected alignment");
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    record_allocation(bytes, alignment);
    return static_cast<std::byte*>(upstream.allocate_sync(bytes + offset, alignment)) + offset;
  }
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept
  {
    upstream.deallocate_sync(static_cast<std::byte*>(ptr) - offset, bytes + offset, alignment);
  }
  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    record_allocation(bytes, alignment);
    return static_cast<std::byte*>(upstream.allocate(stream, bytes + offset, alignment)) + offset;
  }
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream.deallocate(stream, static_cast<std::byte*>(ptr) - offset, bytes + offset, alignment);
  }
  friend void get_property(aligned_leaf_resource const&, ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(aligned_leaf_resource const& a, aligned_leaf_resource const& b) noexcept
  {
    return a.upstream == b.upstream && a.allocations == b.allocations && a.offset == b.offset &&
           a.max_bytes == b.max_bytes;
  }
};

// A corrupt channel's row count must be rejected before attempting its allocation.
void test_oversized_leaf_rejected_before_allocation()
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  for (auto const bytes : {std::uint64_t{1} << 31, std::uint64_t{1} << 32}) {
    std::vector<std::uint8_t> header{'H', 'P', 'L', 'N', 19};
    auto append = [&](std::uint64_t value, int width) {
      for (int i = 0; i < width; ++i)
        header.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    };
    auto text = [&](std::string_view value) {
      append(value.size(), 2);
      header.insert(header.end(), value.begin(), value.end());
    };
    append(1, 2);  // columns
    text("");
    append(simpatico::dtype_to_tag(cudf::data_type{cudf::type_id::UINT8}), 1);
    append(0, 4);  // scale
    append(1, 8);  // rows
    append(0, 1);  // all-valid
    append(1, 2);  // nodes
    text("identity");
    append(0, 1);                                          // no bitjoin attributes
    append(0, 2);                                          // children
    append(0, 2);                                          // outputs
    append(1, 2);                                          // leaves
    append(0, 4);                                          // node index
    append(std::numeric_limits<std::uint32_t>::max(), 4);  // own representation
    append(static_cast<std::uint8_t>(simpatico::OpId::Identity), 1);
    append(simpatico::dtype_to_tag(cudf::data_type{cudf::type_id::UINT8}), 1);
    append(1, 8);  // leaf rows
    append(0, 1);  // no metadata
    append(1, 1);  // buffers
    text("data");
    append(simpatico::dtype_to_tag(cudf::data_type{cudf::type_id::UINT8}), 1);
    append(bytes, 8);
    append(0, 8);  // payload offset

    std::vector<std::size_t> allocations;
    aligned_leaf_resource bounded_resource{mr, &allocations, 0, 0};
    bool fetched  = false;
    bool rejected = false;
    std::string error;
    try {
      simpatico::read_compressed_table_from_memory(
        header,
        [&](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) { fetched = true; },
        stream,
        mr,
        &error,
        ::cuda::mr::device_resource_ref{bounded_resource});
    } catch (std::invalid_argument const& exception) {
      rejected =
        std::string_view(exception.what()).find("leaf row count") != std::string_view::npos;
    }
    expect(rejected && allocations.empty() && !fetched,
           "oversized leaf is rejected before allocation or payload fetch");
  }
}

// Stored OnPair metadata that does not describe its channels is rejected, not decoded.
void test_onpair_corrupt_metadata()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  auto tbl                  = make_strings_table({"carefully final deposits", "sleep"}, {}, stream);
  auto const dsl            = std::string(
    "input -> str_split -> offsets, chars\nstr_split.offsets -> bitpack\n"
               "str_split.chars -> onpair_strings\n");
  auto ct = simpatico::compress_with_plan(tbl->view(), dsl, stream, mr);
  simpatico::leaf_meta::onpair good;
  std::vector<std::pair<std::string, std::size_t>> channels;
  auto const descriptions = ct.describe(stream);
  for (auto const& ld : descriptions[0]) {
    if (ld.kind != simpatico::OpId::OnPair) continue;
    good = std::get<simpatico::leaf_meta::onpair>(ld.meta);
    for (auto const& bd : ld.buffers)
      channels.emplace_back(bd.name, static_cast<std::size_t>(bd.size_bytes));
  }
  expect(channels.size() == 4, "onpair leaf found");
  auto const& nodes = ct.columns[0].plan_tree->nodes;
  auto const leaf   = std::find_if(
    nodes.begin(), nodes.end(), [](auto const& node) { return node.op == "onpair_strings"; });
  expect(leaf != nodes.end() && leaf->rep, "onpair representation found");
  auto const stored = leaf->rep->named_channels(stream);
  stream.sync();
  rmm::cuda_stream channel_stream;
  ::cuda::stream_ref allocation_stream = channel_stream;
  // A copy of stored channel i, resized to @p bytes.
  auto column = [&](std::size_t i, std::size_t bytes) {
    auto const type  = stored[i].view.type();
    auto const width = static_cast<std::size_t>(cudf::size_of(type));
    auto out         = cudf::make_fixed_width_column(type,
                                             static_cast<cudf::size_type>(bytes / width),
                                             cudf::mask_state::UNALLOCATED,
                                             allocation_stream,
                                             mr);
    cuda_check(
      cudaMemsetAsync(out->mutable_view().head<void>(), 0, bytes, allocation_stream.get()));
    cuda_check(cudaMemcpyAsync(out->mutable_view().head<void>(),
                               stored[i].view.head<void>(),
                               std::min(bytes, channels[i].second),
                               cudaMemcpyDeviceToDevice,
                               allocation_stream.get()));
    return out;
  };
  auto rebuild = [&](simpatico::leaf_meta::onpair const& meta, std::size_t sidecar_bytes) {
    auto codes   = column(0, channels[0].second);
    auto sidecar = column(1, sidecar_bytes);
    auto dict    = column(2, channels[2].second);
    auto lens    = column(3, channels[3].second);
    allocation_stream.sync();
    auto const* codes_data   = codes->view().head<void>();
    auto const* sidecar_data = sidecar->view().head<void>();
    auto const* dict_data    = dict->view().head<void>();
    auto const* lens_data    = lens->view().head<void>();
    auto rep                 = simpatico::onpair_compressed_representation::from_channels(
      meta, std::move(codes), std::move(sidecar), std::move(dict), std::move(lens));
    expect(rep->codes_buf.data() == codes_data && rep->sidecar_buf.data() == sidecar_data &&
             rep->dict_buf.data() == dict_data && rep->lens_nib_buf.data() == lens_data,
           "onpair reload transfers all channel allocations without copying");
    expect(rep->codes_buf.stream() == allocation_stream &&
             rep->sidecar_buf.stream() == allocation_stream &&
             rep->dict_buf.stream() == allocation_stream &&
             rep->lens_nib_buf.stream() == allocation_stream,
           "onpair reload preserves channel allocation streams");
    return rep;
  };
  expect(rebuild(good, channels[1].second) != nullptr, "the stored metadata rebuilds");
  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  expect(
    simpatico::build_compressed_table_header(ct, header, buffers, payload_bytes, stream).empty(),
    "onpair header builds");
  std::vector<std::size_t> allocations;
  aligned_leaf_resource leaf_resource{mr, &allocations};
  std::string reread_error;
  auto aligned = memory_reread(
    "onpair aligned reload", ct, reread_error, ::cuda::mr::device_resource_ref{leaf_resource});
  expect(reread_error.empty() && !aligned.columns.empty() && !allocations.empty(),
         "onpair reload retains aligned leaf allocations");
  std::vector<std::size_t> advertised_allocations;
  for (auto const& ref : buffers) {
    if (ref.alloc_bytes != 0) advertised_allocations.push_back(ref.alloc_bytes);
  }
  expect(allocations == advertised_allocations,
         "advertised leaf allocations match memory-resource requests in payload order");
  if constexpr (!std::is_same_v<simpatico::column_data_buffer, rmm::device_buffer>) {
    std::vector<std::size_t> misaligned_allocations;
    aligned_leaf_resource misaligned_resource{mr, &misaligned_allocations, 1};
    for (int const width : {8, 16}) {
      auto codes   = column(0, channels[0].second);
      auto sidecar = column(1, channels[1].second);
      auto lens    = column(3, channels[3].second);
      auto dict =
        cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::UINT8},
                                      static_cast<cudf::size_type>(channels[2].second),
                                      cudf::mask_state::UNALLOCATED,
                                      allocation_stream,
                                      ::cuda::mr::device_resource_ref{misaligned_resource});
      expect(reinterpret_cast<std::uintptr_t>(dict->view().head<void>()) % 8 != 0,
             "dictionary fixture is misaligned for vector loads");
      allocation_stream.sync();
      auto metadata = good;
      metadata.w    = width;
      expect(throws<std::invalid_argument>([&] {
               simpatico::onpair_compressed_representation::from_channels(
                 metadata, std::move(codes), std::move(sidecar), std::move(dict), std::move(lens));
             }),
             "onpair rejects a misaligned dictionary before reading it");
    }
  }
  auto with = [&](auto change) {
    auto m = good;
    change(m);
    return m;
  };
  std::pair<char const*, simpatico::leaf_meta::onpair> const bad[] = {
    {"plane width", with([](auto& m) { m.w = 7; })},
    {"code width 0", with([](auto& m) { m.code_bits = 0; })},
    {"code width 17", with([](auto& m) { m.code_bits = 17; })},
    {"unknown type", with([](auto& m) { m.original_type_id = 9999; })},
    {"negative type", with([](auto& m) { m.original_type_id = -1; })},
    {"scale on a byte type", with([](auto& m) { m.original_scale = -2; })},
    {"string type",
     with([](auto& m) { m.original_type_id = static_cast<std::int32_t>(cudf::type_id::STRING); })},
    {"size not a multiple of the type", with([](auto& m) {
       m.original_type_id  = static_cast<std::int32_t>(cudf::type_id::INT32);
       m.uncompressed_size = 3;
     })},
    {"more codes than stored", with([](auto& m) { m.n_tokens += 100000; })},
  };
  for (auto const& [what, meta] : bad) {
    expect(throws<std::invalid_argument>([&] { rebuild(meta, channels[1].second); }),
           (std::string("corrupt onpair metadata rejected: ") + what).c_str());
  }
  expect(throws<std::invalid_argument>([&] { rebuild(good, channels[1].second + 4); }),
         "an onpair sidecar of the wrong size is rejected");
  // The rebuild reads nothing back, so a stored size the codes do not decode to fails the
  // decode, once its session completes, rather than the rebuild.
  for (std::uint64_t const size : {std::uint64_t{8}, good.uncompressed_size + 16}) {
    auto const rep =
      rebuild(with([&](auto& m) { m.uncompressed_size = size; }), channels[1].second);
    expect(throws<std::runtime_error>([&] {
             (void)simpatico::decompress_standalone_representation(rep.get(), stream, mr, nullptr);
           }),
           "an onpair stored size that differs from the decoded size fails the decode");
  }
  // A selected range reaching past the stored size fails the decode rather than decoding a batch
  // past the last one.
  {
    auto const total = good.uncompressed_size;
    auto const rep =
      rebuild(with([&](auto& m) { m.uncompressed_size = total - 1; }), channels[1].second);
    std::int64_t const src[1] = {static_cast<std::int64_t>(total) - 5};
    std::int32_t const dst[2] = {0, 5};
    rmm::device_buffer d_src(src, sizeof(src), stream, mr);
    rmm::device_buffer d_dst(dst, sizeof(dst), stream, mr);
    rmm::device_buffer out(5, stream, mr);
    std::array const streams{stream};
    simpatico::decode_session session{streams, mr};
    rep->copy_ranges(static_cast<std::int64_t const*>(d_src.data()),
                     static_cast<std::int32_t const*>(d_dst.data()),
                     1,
                     static_cast<std::uint8_t*>(out.data()),
                     simpatico::decode_session_test_access::frame(session));
    expect(throws<std::runtime_error>([&] { session.finish(); }),
           "an onpair range past the stored size fails the decode");
  }

  // Every truncation of the header fails to read, before fetching a payload it cannot place.
  for (std::size_t n = 0; n < header.size(); ++n) {
    std::vector<std::uint8_t> const cut(header.begin(), header.begin() + n);
    std::string error;
    auto result = simpatico::read_compressed_table_from_memory(
      cut, [](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) {}, stream, mr, &error);
    expect(result.columns.empty() && !error.empty(),
           ("a header cut to " + std::to_string(n) + " bytes is rejected").c_str());
  }
}

// str_split widens chars past 2 GiB to UINT32 and zero-pads them to a multiple of 4, so
// onpair_strings sees padding after the last string. Shown here on a small column: the padding
// encodes and decodes, and equality over the unpadded offsets still answers from the codes.
void test_onpair_strings_padded_chars()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  std::vector<std::string> values;
  for (int i = 0; i < 20001; ++i)
    values.push_back(i % 3 ? "carefully final deposits " + std::to_string(i % 50) : "x");
  std::vector<std::uint8_t> chars;
  std::vector<std::int32_t> offsets{0};
  for (auto const& v : values) {
    chars.insert(chars.end(), v.begin(), v.end());
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  for (std::size_t pad = 1; pad <= 3; ++pad) {
    std::vector<std::uint8_t> padded = chars;
    padded.resize(chars.size() + pad, 0);
    rmm::device_buffer d_chars(padded.data(), padded.size(), stream, mr);
    rmm::device_buffer d_offsets(offsets.data(), offsets.size() * sizeof(offsets[0]), stream, mr);
    cudf::column_view const offsets_view(cudf::data_type{cudf::type_id::INT32},
                                         static_cast<cudf::size_type>(offsets.size()),
                                         d_offsets.data(),
                                         nullptr,
                                         0);
    simpatico::onpair_encoder_config cfg;
    cfg.string_aligned = true;
    auto rep           = simpatico::onpair_compressed_representation::encode(
      static_cast<std::uint8_t const*>(d_chars.data()),
      padded.size(),
      cudf::data_type{cudf::type_id::UINT8},
      static_cast<cudf::size_type>(padded.size()),
      cfg,
      stream,
      mr,
      offsets_view);

    std::int64_t const src[1] = {0};
    std::int32_t const dst[2] = {0, static_cast<std::int32_t>(padded.size())};
    rmm::device_buffer d_src(src, sizeof(src), stream, mr);
    rmm::device_buffer d_dst(dst, sizeof(dst), stream, mr);
    rmm::device_buffer out(padded.size(), stream, mr);
    std::array const streams{stream};
    simpatico::decode_session session{streams, mr};
    rep->copy_ranges(static_cast<std::int64_t const*>(d_src.data()),
                     static_cast<std::int32_t const*>(d_dst.data()),
                     1,
                     static_cast<std::uint8_t*>(out.data()),
                     simpatico::decode_session_test_access::frame(session));
    std::vector<std::uint8_t> got(padded.size());
    cuda_check(
      cudaMemcpyAsync(got.data(), out.data(), got.size(), cudaMemcpyDeviceToHost, stream.get()));

    auto hits = rep->equal_any(offsets_view,
                               {"x", "carefully final deposits 7"},
                               simpatico::decode_session_test_access::frame(session));
    std::vector<std::uint8_t> h(values.size());
    cuda_check(cudaMemcpyAsync(
      h.data(), hits->view().data<std::uint8_t>(), h.size(), cudaMemcpyDeviceToHost, stream.get()));
    session.finish();
    stream.sync();
    expect(got == padded, ("padded chars decode exactly, pad " + std::to_string(pad)).c_str());
    for (std::size_t i = 0; i < values.size(); ++i) {
      bool const want = values[i] == "x" || values[i] == "carefully final deposits 7";
      expect((h[i] != 0) == want,
             ("equality over padded chars, pad " + std::to_string(pad)).c_str());
    }
  }
}

// A cached dictionary trained on near-random bytes fits any later data at about a byte per
// code, so it must not be reused for text it compresses far worse than a fresh one.
void test_onpair_reuse_after_random_bytes()
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  auto mr                   = rmm::mr::get_current_device_resource_ref();
  std::mt19937 rng(3);
  std::vector<std::uint8_t> noise(1u << 20);
  for (auto& b : noise)
    b = static_cast<std::uint8_t>(rng());
  char const* words[] = {"carefully ",
                         "final ",
                         "deposits ",
                         "sleep ",
                         "furiously ",
                         "pending ",
                         "ironic ",
                         "requests ",
                         "boost ",
                         "quickly "};
  std::string text;
  while (text.size() < (8u << 20))
    text += words[rng() % 10];
  auto encoded_bytes = [&](std::vector<std::uint8_t> const& host, bool reuse) {
    rmm::device_buffer chars(host.data(), host.size(), stream, mr);
    simpatico::onpair_encoder_config cfg;
    cfg.reuse_dictionaries = reuse;
    auto rep               = simpatico::onpair_compressed_representation::encode(
      static_cast<std::uint8_t const*>(chars.data()),
      host.size(),
      cudf::data_type{cudf::type_id::UINT8},
      static_cast<cudf::size_type>(host.size()),
      cfg,
      stream,
      mr);
    return rep->codes_buf.size() + rep->sidecar_buf.size() + rep->dict_buf.size() +
           rep->lens_nib_buf.size();
  };
  std::vector<std::uint8_t> const text_bytes(text.begin(), text.end());
  auto const cold = encoded_bytes(text_bytes, false);
  encoded_bytes(noise, true);
  auto const warm = encoded_bytes(text_bytes, true);
  expect(static_cast<double>(warm) <= 1.1 * static_cast<double>(cold),
         ("text after random bytes compresses within 10% of a cold encode (" +
          std::to_string(warm) + " vs " + std::to_string(cold) + " bytes)")
           .c_str());
}

// Validity survives both serialization paths. The sidecar is not a leaf, so it
// travels in its own per-column header record rather than through describe() --
// this covers the file path, the pinned in-memory path, and the two fast paths
// that write no payload bytes at all.
void test_validity_sidecar_roundtrip()
{
  auto stream = cudf::get_default_stream();
  auto mr     = rmm::mr::get_current_device_resource_ref();

  // Cross the first quarter of a padded mask allocation and end on a partial word.
  // Treating a typed CUDA mask's element count as bytes loses the trailing nulls.
  constexpr cudf::size_type num_rows = 4097;
  auto mixed                         = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows, cudf::mask_state::ALL_VALID, stream, mr);
  std::vector<std::int32_t> host(num_rows);
  for (int r = 0; r < num_rows; ++r)
    host[static_cast<std::size_t>(r)] = static_cast<std::int32_t>((r * 31 + 7) % 5000);
  if (cudaMemcpy(mixed->mutable_view().head<std::int32_t>(),
                 host.data(),
                 host.size() * sizeof(std::int32_t),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    throw std::runtime_error("validity_sidecar: cudaMemcpy failed");
  cudf::set_null_mask(mixed->mutable_view().null_mask(), 3, 4, /*valid=*/false, stream);
  cudf::set_null_mask(mixed->mutable_view().null_mask(), 70, 96, /*valid=*/false, stream);
  cudf::set_null_mask(
    mixed->mutable_view().null_mask(), num_rows - 1, num_rows, /*valid=*/false, stream);
  mixed->set_null_count(28);
  cudf::table_view mixed_tbl({mixed->view()});
  io_roundtrip("validity_mixed", mixed_tbl, "input -> delta -> differences\n");
  memory_roundtrip("validity_mixed_mem", mixed_tbl, "input -> delta -> differences\n");

  // Rebase a mask starting mid-word, then reattach it twice without consuming the sidecar.
  auto const input = mixed->view();
  cudf::column_view sliced(
    input.type(), num_rows - 3, input.head<void>(), input.null_mask(), input.null_count(), 3);
  simpatico::validity_sidecar sidecar;
  auto const stripped = simpatico::strip_validity(sliced, sidecar, stream, mr);
  expect(sidecar.mask.size() == cudf::bitmask_allocation_size_bytes(sliced.size()),
         "validity_sliced: sidecar size is in bytes");
  cudf::column expected(sliced, stream, mr);
  for (int iteration = 0; iteration < 2; ++iteration) {
    cudf::column restored(stripped, stream, mr);
    simpatico::attach_validity(restored, sidecar, stream, mr);
    expect(columns_equal(expected.view(), restored.view()),
           "validity_sliced: repeated reattachment preserves data and validity");
  }

  // All null: nothing is written to the payload, so this also checks that the
  // reader rebuilds the mask from the kind alone.
  auto all_null = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 64, cudf::mask_state::ALL_NULL, stream, mr);
  all_null->set_null_count(64);
  cudf::table_view an_tbl({all_null->view()});
  io_roundtrip("validity_all_null", an_tbl, "input -> delta -> differences\n");
  memory_roundtrip("validity_all_null_mem", an_tbl, "input -> delta -> differences\n");

  // Nullable STRING through str_split, where validity used to be a routed channel.
  std::vector<bool> valid = {true, false, true, true, false, true};
  auto strs = make_strings_table({"alpha", "", "gamma", "delta", "x", "zeta"}, valid, stream);
  io_roundtrip("validity_strings", strs->view(), "input -> str_split\n");
  memory_roundtrip("validity_strings_mem", strs->view(), "input -> str_split\n");
}

// A nullable column's mask must be attributed to its own column (a projection sizes
// columns from the per-buffer index), and a header whose validity record contradicts the
// column is rejected at parse time rather than trusted.
void test_validity_header_integrity()
{
  auto stream = cudf::get_default_stream();
  auto mr     = rmm::mr::get_current_device_resource_ref();

  auto plain = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 128, cudf::mask_state::UNALLOCATED, stream, mr);
  auto nullable = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 128, cudf::mask_state::ALL_VALID, stream, mr);
  cudf::set_null_mask(nullable->mutable_view().null_mask(), 3, 4, /*valid=*/false, stream);
  nullable->set_null_count(1);
  cudf::table_view tbl({plain->view(), nullable->view()});

  auto ct = simpatico::compress_with_plan(
    tbl, "input -> delta -> differences\n---\ninput -> delta -> differences\n", stream, mr);
  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
  auto const herr =
    simpatico::build_compressed_table_header(ct, header, buffers, payload_bytes, stream);
  expect(herr.empty(), "validity_header_integrity: header error");
  auto const mask_ptr = ct.columns[1].plan_tree->validity.mask.data();
  bool found          = false;
  for (auto const& b : buffers)
    if (b.device_ptr == mask_ptr) {
      found = true;
      expect(b.column_index == 1, "validity_header_integrity: mask attributed to wrong column");
    }
  expect(found, "validity_header_integrity: mask buffer not listed");

  // All-null column whose stored null_count disagrees with num_rows.
  auto an = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 64, cudf::mask_state::ALL_NULL, stream, mr);
  an->set_null_count(64);
  cudf::table_view an_tbl({an->view()});
  auto an_ct = simpatico::compress_with_plan(an_tbl, "input -> delta -> differences\n", stream, mr);
  header.clear();
  buffers.clear();
  expect(
    simpatico::build_compressed_table_header(an_ct, header, buffers, payload_bytes, stream).empty(),
    "validity_header_integrity: all-null header error");
  // num_rows (int64 64), kind (1 = all_null), null_count (int64 64).
  std::vector<std::uint8_t> const pat = {64, 0, 0, 0, 0, 0, 0, 0, 1, 64, 0, 0, 0, 0, 0, 0, 0};
  auto it = std::search(header.begin(), header.end(), pat.begin(), pat.end());
  expect(it != header.end(), "validity_header_integrity: validity record not located");
  *(it + 9)                         = 5;
  simpatico::payload_fetch_fn fetch = [](std::uint64_t, std::size_t, void*, ::cuda::stream_ref) {};
  std::string rerr;
  simpatico::read_compressed_table_from_memory(header, fetch, stream, mr, &rerr);
  expect(!rerr.empty(), "validity_header_integrity: corrupt null_count accepted");
}

}  // namespace

// DECIMAL128 through bitpack, over BOTH serialization seams.
//
// This is the only layer that can catch a meta channel whose cudf dtype is
// narrower than its real elements. describe() derives a channel's serialized
// length as size() * size_of(type), so a 16-byte chunk_min/chunk_divisors
// mislabelled as INT32 ships a quarter of itself and decode reads the rest as
// whatever follows. An in-memory roundtrip cannot see it: compress_with_plan ->
// decompress binds those columns by pointer and never consults the dtype.
//
// The values are small multiples of 100 rather than magnitudes above 2^64, so
// bitpack's `_gwide` flag stays clear and the folded-in GCD actually reduces --
// the 128-bit divisor path is otherwise skipped entirely.
void test_decimal128_bitpack_roundtrip()
{
  auto t = make_decimal128_table(1, 4096, 17);
  io_roundtrip("decimal128_bitpack", t->view(), "input -> bitpack_gcd\n");
  // The spill path stages through build_compressed_table_header, not the file
  // writer, so cover that seam too.
  memory_roundtrip("decimal128_bitpack_memory", t->view(), "input -> bitpack_gcd\n");
}

// An identity leaf keeps its column's type, so a decimal read back must be rebuilt
// as a fixed-width column; make_numeric_column rejects decimal and chrono types.
void test_decimal128_identity_roundtrip()
{
  auto t = make_decimal128_table(1, 4096, 23);
  io_roundtrip("decimal128_identity", t->view(), "input -> identity\n");
  memory_roundtrip("decimal128_identity_memory", t->view(), "input -> identity\n");
}

// The same column under the plan the spill path actually emits, which names the
// four original channels and leaves `chunk_divisors` to ride along as a trailing
// one. A channel that is written but not named is exactly where a width bug
// hides, so pin it explicitly rather than relying on the bare-op form above.
void test_decimal128_bitpack_named_channels()
{
  auto t = make_decimal128_table(1, 4096, 19);
  io_roundtrip("decimal128_bitpack_named",
               t->view(),
               "input -> bitpack_gcd -> chunk_min, chunk_count, chunk_bits, packed\n");
  memory_roundtrip("decimal128_bitpack_named_memory",
                   t->view(),
                   "input -> bitpack_gcd -> chunk_min, chunk_count, chunk_bits, packed\n");
}

// Trees with a Bitpack or an Rle are measured and then packed straight into place, Raw
// passthrough leaves included. Columns of several chunks with a partial last one round-trip,
// for every lane width.
void test_measured_encode_roundtrip()
{
  constexpr int rows = 10 * 1024 + 500;
  std::vector<std::unique_ptr<cudf::table>> tables;
  tables.push_back(make_int32_table(1, rows, 3));
  tables.push_back(make_int64_table(1, rows, 5));
  tables.push_back(make_decimal128_table(1, rows, 7));
  std::string const plans[] = {
    "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> bitpack_gcd -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> delta -> differences\n"
    "delta.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> delta -> differences\n"
    "delta.differences -> rle -> runs, values\n"
    "delta.differences.runs -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "delta.differences.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> rle -> runs, values\n"
    "rle.runs -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> for -> deltas, references\n"
    "for.deltas -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> zigzag -> zigzag\n"
    "zigzag.zigzag -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> rle -> runs, values\n",
    "input -> rle -> runs, values\n"
    "rle.runs -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> rle -> runs, values\n"
    "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "rle.runs -> ans\n",
    "input -> rle -> runs, values\n"
    "rle.runs -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
    "rle.values -> delta -> differences\n",
    "input -> rle -> runs, values\n"
    "rle.runs -> zigzag -> zigzag\n"
    "rle.values -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n",
    "input -> rle -> runs, values\n"
    "rle.runs -> zigzag -> zigzag\n"
    "rle.runs.zigzag -> ans\n"
    "rle.values -> for -> deltas, references\n",
  };
  for (auto const& table : tables) {
    for (auto const& plan : plans) {
      auto const label = "measured encode: " + plan;
      io_roundtrip(label.c_str(), table->view(), plan);
      memory_roundtrip(label.c_str(), table->view(), plan);
    }
  }
}

int main()
{
  if (cudaSetDevice(0) != cudaSuccess) {
    std::fprintf(stderr, "test_compressed_table_io: cudaSetDevice failed\n");
    return 1;
  }

  struct Case {
    char const* name;
    void (*fn)();
  };
  Case cases[] = {
    {"fused_delta_rle_bitpack", test_fused_delta_rle_bitpack},
    {"nested_metadata_rle_scale", test_nested_metadata_rle_scale},
    {"keep_bitpack_word_offsets", test_keep_bitpack_word_offsets},
    {"stored_bitpack_word_offsets", test_stored_bitpack_word_offsets_checked},
    {"stored_bitpack_chunk_wider_than_packed", test_stored_bitpack_chunk_wider_than_packed},
    {"for_bitpack", test_for_bitpack},
    {"for_only", test_for_only},
    {"zigzag", test_zigzag},
    {"alp_f32", test_alp_f32},
    {"bitextract_f32", test_bitextract_f32},
    {"bitjoin_f32", test_bitjoin_f32},
    {"alp_rd_f64", test_alp_rd_f64},
    {"alp_rd_routed", test_alp_rd_routed},
    {"dictionary", test_dictionary},
    {"dictionary_lowcard", test_dictionary_lowcard},
    {"dictionary_name_keys", test_dictionary_name_keys},
    {"dictionary_cached_keys_hits", test_dictionary_cached_keys_hits},
    {"dictionary_cached_keys_misses", test_dictionary_cached_keys_misses},
    {"dictionary_cached_keys_overflow", test_dictionary_cached_keys_overflow},
    {"dictionary_cached_keys_shapes", test_dictionary_cached_keys_shapes},
    {"dictionary32_column", test_dictionary32_column},
    {"dictionary_key_width_hint", test_dictionary_key_width_hint},
    {"multi_column", test_multi_column},
    {"selective_decompression", test_selective_decompression},
    {"memory_subset_read", test_memory_subset_read},
    {"column_names_survive", test_column_names_survive},
    {"zero_rows", test_zero_rows},
    {"error_not_found", test_error_not_found},
    {"error_unknown_edge_channel", test_error_unknown_edge_channel},
    {"error_garbage", test_error_garbage},
    {"error_bad_magic", test_error_bad_magic},
    {"error_bad_version", test_error_bad_version},
    {"nvcomp_payload_compatibility", test_nvcomp_payload_compatibility},
    {"nvcomp_corrupt_frame", test_nvcomp_corrupt_frame_fails_decode},
    {"dictionary_stored_sizes", test_dictionary_stored_sizes_checked},
    {"dictionary_stored_key_width", test_dictionary_stored_key_width_checked},
    {"nvcomp_reconstruction_metadata", test_nvcomp_reconstruction_metadata},
    {"identity_string_roundtrip", test_identity_string_roundtrip},
    {"str_split_plan_shapes", test_str_split_plan_shapes_roundtrip},
    {"str_split_onpair", test_str_split_onpair_roundtrip},
    {"onpair_strings_equality", test_onpair_strings_equality},
    {"onpair_decimal_scale", test_onpair_decimal_scale},
    {"terminal_outputs_unnamed", test_terminal_outputs_unnamed},
    {"onpair_corrupt_metadata", test_onpair_corrupt_metadata},
    {"oversized_leaf_before_allocation", test_oversized_leaf_rejected_before_allocation},
    {"onpair_reuse_after_random_bytes", test_onpair_reuse_after_random_bytes},
    {"onpair_strings_padded_chars", test_onpair_strings_padded_chars},
    {"validity_sidecar", test_validity_sidecar_roundtrip},
    {"validity_header_integrity", test_validity_header_integrity},
    {"decimal128_bitpack", test_decimal128_bitpack_roundtrip},
    {"decimal128_identity", test_decimal128_identity_roundtrip},
    {"decimal128_bitpack_named_channels", test_decimal128_bitpack_named_channels},
    {"measured_encode_roundtrip", test_measured_encode_roundtrip},
  };

  int failures = 0;
  for (auto const& c : cases) {
    try {
      c.fn();
      std::printf("  PASS  %s\n", c.name);
    } catch (std::exception const& e) {
      std::fprintf(stderr, "  FAIL  %s: %s\n", c.name, e.what());
      ++failures;
    }
  }

  if (failures == 0) {
    std::printf("test_compressed_table_io: PASS (%zu cases)\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
  }
  std::fprintf(stderr,
               "test_compressed_table_io: FAIL (%d/%zu cases failed)\n",
               failures,
               sizeof(cases) / sizeof(cases[0]));
  return 1;
}
