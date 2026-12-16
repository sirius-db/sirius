// Meld's decoders against NVRTC's, bit for bit, over every closed-form tree of up to two
// transforms in every element width. Also the encoding a Meld unit reads a column in.

#include "api/simpatico_codegen.hpp"
#include "codegen/bridge/meld_backend.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/jit/kernel_cache.hpp"
#include "codegen/plan/representation.hpp"
#include "gpu_encode.hpp"
#include "jit_decode.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

extern "C" int simpatico_first_mismatch(void const* a,
                                        void const* b,
                                        std::size_t rows,
                                        std::size_t row_bytes,
                                        void* first,
                                        void* stream_v);

namespace cc  = codegen;
namespace jit = codegen::jit;
using cc::OpKind;
using Tree = std::shared_ptr<jit::FusedTree>;

namespace {

void expect(bool cond, std::string const& msg)
{
  if (!cond) throw std::runtime_error(msg);
}

std::string tag(jit::FusedTree const& t)
{
  switch (t.op) {
    case OpKind::Bitpack: return "Bp";
    case OpKind::Raw: return "Raw";
    case OpKind::For: return "For(" + tag(*t.children.at("deltas")) + ")";
    case OpKind::Zigzag: return "Zigzag(" + tag(*t.children.at("zigzag")) + ")";
    default: return "?";
  }
}

// Zigzag is never a leaf: fused trees always give it a child.
std::vector<Tree> closed_form_trees(int transforms)
{
  std::vector<Tree> layer = {jit::FusedTree::make(OpKind::Bitpack),
                             jit::FusedTree::make(OpKind::Raw)};
  std::vector<Tree> all   = layer;
  for (int depth = 0; depth < transforms; ++depth) {
    std::vector<Tree> next;
    for (auto const& child : layer) {
      next.push_back(jit::FusedTree::make(OpKind::For, {{"deltas", child}}));
      next.push_back(jit::FusedTree::make(OpKind::Zigzag, {{"zigzag", child}}));
    }
    all.insert(all.end(), next.begin(), next.end());
    layer = std::move(next);
  }
  return all;
}

template <typename T>
T from_bits(std::uint64_t low, std::uint64_t high)
{
  if constexpr (sizeof(T) == 16) {
    return static_cast<T>((static_cast<unsigned __int128>(high) << 64) | low);
  } else {
    (void)high;
    return static_cast<T>(low);
  }
}

template <typename T>
std::vector<std::vector<T>> fixtures(std::int64_t n)
{
  std::vector<T> small(n), full(n), extremes(n);
  std::uint64_t state = 0x9e3779b97f4a7c15ull;
  auto next           = [&] {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  constexpr std::int32_t range = sizeof(T) == 1 ? 50 : sizeof(T) == 2 ? 500 : 50000;
  T lowest, highest;
  if constexpr (sizeof(T) == 16) {
    lowest  = from_bits<T>(0, std::uint64_t{1} << 63);
    highest = from_bits<T>(~std::uint64_t{0}, ~std::uint64_t{0} >> 1);
  } else {
    lowest  = std::numeric_limits<T>::min();
    highest = std::numeric_limits<T>::max();
  }
  for (std::int64_t i = 0; i < n; ++i) {
    std::int32_t const pos  = static_cast<std::int32_t>(i % cc::kChunkSize);
    small[i]                = static_cast<T>(-(range / 10) + pos % (range / 2));
    std::uint64_t const low = next();
    full[i]                 = from_bits<T>(low, next());
    extremes[i]             = (i & 1) ? lowest : highest;
  }
  return {small, full, extremes};
}

template <typename T>
std::string hex(T value)
{
  if constexpr (sizeof(T) == 16) {
    auto const bits = static_cast<unsigned __int128>(value);
    return std::format(
      "{:#018x}{:016x}", static_cast<std::uint64_t>(bits >> 64), static_cast<std::uint64_t>(bits));
  } else {
    return std::format("{:#0{}x}", static_cast<std::make_unsigned_t<T>>(value), 2 + 2 * sizeof(T));
  }
}

template <typename T>
std::vector<T> meld_decode_tree(jit::FusedTree const& tree,
                                char const* cxx,
                                std::int64_t n,
                                codegen_test::GpuEncoded& encoded)
{
  auto const decoder = simpatico::meld::plain_decode_kernel(tree, cxx);
  expect(decoder.has_value(), "Meld declined a closed-form tree");
  std::int32_t const num_chunks = cc::num_chunks_for(n);

  CUdeviceptr out   = encoded.alloc(static_cast<std::size_t>(n > 0 ? n : 1) * sizeof(T));
  std::int64_t rows = n;
  std::vector<CUdeviceptr> pointers;
  pointers.reserve(decoder->parameters.size());
  std::vector<void*> args;
  for (auto const& parameter : decoder->parameters) {
    switch (parameter.kind) {
      case simpatico::meld::Parameter::Kind::channel: {
        auto const key   = jit::buffer_key(parameter.node, parameter.field);
        auto const found = encoded.buffers.find(key);
        expect(found != encoded.buffers.end(), "no buffer '" + key + "' for Meld's decoder");
        pointers.push_back(reinterpret_cast<CUdeviceptr>(found->second.ptr));
        args.push_back(&pointers.back());
        break;
      }
      case simpatico::meld::Parameter::Kind::output: args.push_back(&out); break;
      case simpatico::meld::Parameter::Kind::row_count: args.push_back(&rows); break;
    }
  }
  unsigned const grid =
    static_cast<unsigned>((num_chunks + decoder->chunks_per_block - 1) / decoder->chunks_per_block);
  codegen_test::cu_check(cuLaunchKernel(decoder->kernel->func_for_current_device(),
                                        grid,
                                        1,
                                        1,
                                        static_cast<unsigned>(decoder->block_threads),
                                        1,
                                        1,
                                        static_cast<unsigned>(decoder->shared_bytes),
                                        nullptr,
                                        args.data(),
                                        nullptr),
                         "cuLaunchKernel(meld)");
  codegen_test::cu_check(cuCtxSynchronize(), "cuCtxSynchronize(meld)");
  std::vector<T> decoded(static_cast<std::size_t>(n));
  codegen_test::rt_check(cudaMemcpy(decoded.data(),
                                    reinterpret_cast<void const*>(out),
                                    decoded.size() * sizeof(T),
                                    cudaMemcpyDeviceToHost),
                         "memcpy meld D2H");
  return decoded;
}

template <typename T>
int sweep(char const* name, char const* cxx, int arch, std::vector<Tree> const& trees)
{
  int failures = 0, cases = 0;
  for (std::int64_t n : {std::int64_t{1}, std::int64_t{4321}}) {
    auto const data = fixtures<T>(n);
    for (std::size_t f = 0; f < data.size(); ++f) {
      for (auto const& tree : trees) {
        std::string const what = std::string(name) + "/" + tag(*tree) + " fixture " +
                                 std::to_string(f) + " n=" + std::to_string(n);
        ++cases;
        try {
          auto encoded = codegen_test::gpu_encode_tree<T>(*tree, cxx, data[f].data(), n, arch);
          auto const nvrtc =
            codegen_test::jit_decode_tree<T>(*tree, cxx, n, encoded.buffers, encoded, arch);
          auto const meld = meld_decode_tree<T>(*tree, cxx, n, encoded);
          if (std::memcmp(nvrtc.data(), meld.data(), meld.size() * sizeof(T)) != 0) {
            std::size_t row = 0;
            while (std::memcmp(&nvrtc[row], &meld[row], sizeof(T)) == 0)
              ++row;
            std::fprintf(stderr,
                         "FAIL [%s] Meld and NVRTC disagree from row %zu: nvrtc %s, meld %s\n",
                         what.c_str(),
                         row,
                         hex(nvrtc[row]).c_str(),
                         hex(meld[row]).c_str());
            ++failures;
          } else if (std::memcmp(meld.data(), data[f].data(), meld.size() * sizeof(T)) != 0) {
            std::fprintf(stderr, "FAIL [%s] both decode something else\n", what.c_str());
            ++failures;
          }
        } catch (std::exception const& e) {
          std::fprintf(stderr, "FAIL [%s] %s\n", what.c_str(), e.what());
          ++failures;
        }
      }
    }
  }
  std::printf("  [%-4s] %d/%d agree\n", name, cases - failures, cases);
  return failures;
}

void test_scheme_text()
{
  auto const tree =
    jit::FusedTree::make(OpKind::For, {{"deltas", jit::FusedTree::make(OpKind::Bitpack)}});
  auto const scheme = simpatico::meld::decode_scheme(*tree, "int64_t");
  expect(scheme.has_value(), "For(Bp) has no scheme");
  std::string const expected =
    "codec.scheme @fr_bp_int64_t : i64 chunk 1024 {\n"
    "^bb0(%arg0: !codec.strided<i64>):\n"
    "  %references, %deltas = codec.for %arg0 node 0 : !codec.strided<i64>\n"
    "  %chunk_min, %chunk_bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>\n"
    "  codec.channels %references, %chunk_min, %chunk_bits, %packed : !codec.per_chunk<i64>, "
    "!codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words\n"
    "}\n";
  expect(*scheme == expected, "unexpected scheme for For(Bp):\n" + *scheme);
}

void test_declines_other_codecs()
{
  auto const delta =
    jit::FusedTree::make(OpKind::Delta, {{"differences", jit::FusedTree::make(OpKind::Bitpack)}});
  expect(!simpatico::meld::decode_scheme(*delta, "int32_t"), "Delta(Bp) has a scheme");
  auto const rle = jit::FusedTree::make(
    OpKind::Zigzag,
    {{"zigzag",
      jit::FusedTree::make(OpKind::Rle,
                           {{"runs", jit::FusedTree::make(OpKind::Bitpack)},
                            {"values", jit::FusedTree::make(OpKind::Bitpack)}})}});
  expect(!simpatico::meld::decode_scheme(*rle, "int32_t"), "Zigzag(Rle) has a scheme");
  expect(!simpatico::meld::decode_scheme(*jit::FusedTree::make(OpKind::Zigzag), "int32_t"),
         "a childless Zigzag has a scheme");
  expect(!simpatico::meld::decode_scheme(*jit::FusedTree::make(OpKind::Bitpack), "float"),
         "a float column has a scheme");
  auto const gcd   = jit::FusedTree::make(OpKind::Bitpack);
  gcd->bitpack_gcd = true;
  expect(!simpatico::meld::decode_scheme(*gcd, "int32_t"), "a bitpack_gcd has a scheme");
  expect(!simpatico::meld::decode_scheme(*jit::FusedTree::make(OpKind::For, {{"deltas", gcd}}),
                                         "int64_t"),
         "For(bitpack_gcd) has a scheme");
}

// Rows past one grid's worth, so the kernel's grid-stride loop is exercised.
void test_first_mismatch()
{
  constexpr std::size_t kRows = 3'000'000;
  for (std::size_t const width : {1, 2, 4, 8, 16}) {
    auto const bytes = kRows * width;
    void *a = nullptr, *b = nullptr, *record = nullptr;
    codegen_test::rt_check(cudaMalloc(&a, bytes), "cudaMalloc(a)");
    codegen_test::rt_check(cudaMalloc(&b, bytes), "cudaMalloc(b)");
    codegen_test::rt_check(cudaMalloc(&record, 5 * sizeof(std::uint64_t)), "cudaMalloc(record)");
    codegen_test::rt_check(cudaMemset(a, 0, bytes), "cudaMemset(a)");
    codegen_test::rt_check(cudaMemset(b, 0, bytes), "cudaMemset(b)");
    // The first differing row, then that row of a and of b.
    auto record_of = [&](std::size_t rows) {
      codegen_test::rt_check(
        static_cast<cudaError_t>(simpatico_first_mismatch(a, b, rows, width, record, nullptr)),
        "simpatico_first_mismatch");
      std::array<std::uint64_t, 5> words{};
      codegen_test::rt_check(
        cudaMemcpy(words.data(), record, sizeof(words), cudaMemcpyDeviceToHost),
        "cudaMemcpy(record)");
      return words;
    };
    auto const label = std::to_string(width) + "-byte rows: ";
    expect(record_of(kRows)[0] == kRows, label + "equal columns differ");
    // In each row's last byte, the high word of a 16-byte row.
    for (std::size_t const row : {kRows - 1, std::size_t{1'700'000}}) {
      codegen_test::rt_check(
        cudaMemset(static_cast<unsigned char*>(b) + row * width + width - 1, 1, 1),
        "cudaMemset(b row)");
    }
    auto const last_byte = std::uint64_t{1} << (8 * ((width - 1) % 8));
    auto const found     = record_of(kRows);
    expect(found[0] == 1'700'000, label + "wrong first differing row");
    expect(found[1] == 0 && found[2] == 0, label + "wrong value of a at the differing row");
    expect(found[width == 16 ? 4 : 3] == last_byte && found[width == 16 ? 3 : 4] == 0,
           label + "wrong value of b at the differing row");
    codegen_test::rt_check(cudaMemset(b, 1, 1), "cudaMemset(b row 0)");
    expect(record_of(kRows)[0] == 0, label + "row 0 not found first");
    expect(record_of(0)[0] == 0, label + "empty columns differ");
    cudaFree(a);
    cudaFree(b);
    cudaFree(record);
  }
}

// `values` compressed by the one-column `plan`, NULL at every row `valid` holds false for.
template <typename T>
simpatico::compressed_table compress_values(std::vector<T> const& values,
                                            cudf::type_id type,
                                            std::string const& plan,
                                            std::vector<bool> const& valid = {})
{
  auto const stream = cudf::get_default_stream();
  auto const rows   = static_cast<cudf::size_type>(values.size());
  auto const mask   = valid.empty() ? cudf::mask_state::UNALLOCATED : cudf::mask_state::ALL_VALID;
  auto column       = cudf::is_fixed_point(cudf::data_type{type})
                        ? cudf::make_fixed_point_column(cudf::data_type{type, -2}, rows, mask, stream)
                        : cudf::make_numeric_column(cudf::data_type{type}, rows, mask, stream);
  codegen_test::rt_check(cudaMemcpy(column->mutable_view().head<void>(),
                                    values.data(),
                                    values.size() * sizeof(T),
                                    cudaMemcpyHostToDevice),
                         "memcpy values H2D");
  cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < valid.size(); ++row) {
    if (valid[row]) continue;
    auto const at = static_cast<cudf::size_type>(row);
    cudf::set_null_mask(column->mutable_view().null_mask(), at, at + 1, false, stream);
    ++nulls;
  }
  if (!valid.empty()) column->set_null_count(nulls);
  cudf::table_view const table({column->view()});
  return simpatico::compress_with_plan(
    table, plan, stream, rmm::mr::get_current_device_resource_ref());
}

// Meld's decoder of `encoding`'s scheme, which is `tree`'s, over its channels in their order.
template <typename T>
std::vector<T> meld_decode_encoding(simpatico::fused_column_encoding const& encoding,
                                    jit::FusedTree const& tree,
                                    char const* cxx)
{
  expect(simpatico::meld::decode_scheme(tree, cxx) == encoding.scheme,
         "unexpected scheme:\n" + encoding.scheme);
  auto const decoder = simpatico::meld::plain_decode_kernel(tree, cxx);
  expect(decoder.has_value(), "Meld declined the encoding's tree");
  auto const n = encoding.num_rows;
  void* out    = nullptr;
  codegen_test::rt_check(cudaMalloc(&out, static_cast<std::size_t>(n) * sizeof(T)), "cudaMalloc");
  std::unique_ptr<void, decltype(&cudaFree)> free_out(out, &cudaFree);
  auto output       = reinterpret_cast<CUdeviceptr>(out);
  std::int64_t rows = n;
  std::vector<CUdeviceptr> pointers;
  pointers.reserve(decoder->parameters.size());
  std::vector<void*> args;
  std::size_t next = 0;
  for (auto const& parameter : decoder->parameters) {
    switch (parameter.kind) {
      case simpatico::meld::Parameter::Kind::channel:
        expect(next < encoding.channels.size(), "the encoding has too few channels");
        pointers.push_back(reinterpret_cast<CUdeviceptr>(encoding.channels[next++].data));
        args.push_back(&pointers.back());
        break;
      case simpatico::meld::Parameter::Kind::output: args.push_back(&output); break;
      case simpatico::meld::Parameter::Kind::row_count: args.push_back(&rows); break;
    }
  }
  expect(next == encoding.channels.size(), "the encoding has too many channels");
  auto const chunks = cc::num_chunks_for(n);
  unsigned const grid =
    static_cast<unsigned>((chunks + decoder->chunks_per_block - 1) / decoder->chunks_per_block);
  codegen_test::rt_check(cudaDeviceSynchronize(), "synchronize the encoding");
  codegen_test::cu_check(cuLaunchKernel(decoder->kernel->func_for_current_device(),
                                        grid,
                                        1,
                                        1,
                                        static_cast<unsigned>(decoder->block_threads),
                                        1,
                                        1,
                                        static_cast<unsigned>(decoder->shared_bytes),
                                        nullptr,
                                        args.data(),
                                        nullptr),
                         "cuLaunchKernel(meld)");
  codegen_test::cu_check(cuCtxSynchronize(), "cuCtxSynchronize(meld)");
  std::vector<T> decoded(static_cast<std::size_t>(n));
  codegen_test::rt_check(
    cudaMemcpy(decoded.data(), out, decoded.size() * sizeof(T), cudaMemcpyDeviceToHost),
    "memcpy meld D2H");
  return decoded;
}

template <typename T>
void check_table_encoding(char const* what,
                          simpatico::compressed_table const& table,
                          std::vector<T> const& values,
                          cudf::type_id type,
                          Tree const& tree,
                          char const* cxx,
                          std::vector<bool> const& valid = {})
{
  auto const encoding =
    simpatico::fused_encoding_of(*table.columns[0].plan_tree, cudf::get_default_stream());
  expect(encoding.has_value(), std::string(what) + ": no encoding");
  // Compression stores a 32- or 64-bit decimal as its integer storage type.
  auto const stored = type == cudf::type_id::DECIMAL32   ? cudf::type_id::INT32
                      : type == cudf::type_id::DECIMAL64 ? cudf::type_id::INT64
                                                         : type;
  expect(encoding->type.id() == stored, std::string(what) + ": decodes to another type");
  expect(encoding->num_rows == static_cast<std::int64_t>(values.size()),
         std::string(what) + ": wrong row count");
  // Each bitpack's word offsets are the ones its rep keeps, not a copy.
  for (auto const& node : table.columns[0].plan_tree->nodes) {
    auto const* rep = dynamic_cast<simpatico::codegen_fused_representation const*>(node.rep.get());
    if (rep == nullptr || node.op != "bitpack") continue;
    expect(
      std::any_of(encoding->channels.begin(),
                  encoding->channels.end(),
                  [&](auto const& channel) { return channel.data == rep->word_offsets.data(); }),
      std::string(what) + ": a bitpack's word offsets are not its rep's");
  }
  auto const decoded = meld_decode_encoding<T>(*encoding, *tree, cxx);
  for (std::size_t row = 0; row < values.size(); ++row) {
    if (!valid.empty() && !valid[row]) continue;
    expect(std::memcmp(&decoded[row], &values[row], sizeof(T)) == 0,
           std::string(what) + ": row " + std::to_string(row) + " decodes to something else");
  }
  if (valid.empty()) {
    expect(encoding->validity.data == nullptr, std::string(what) + ": validity without NULLs");
    return;
  }
  std::int64_t nulls = 0;
  for (bool const row : valid)
    nulls += row ? 0 : 1;
  expect(encoding->validity.data != nullptr && encoding->null_count == nulls,
         std::string(what) + ": validity does not say which rows are NULL");
  std::vector<std::uint8_t> bits(encoding->validity.bytes);
  codegen_test::rt_check(
    cudaMemcpy(bits.data(), encoding->validity.data, bits.size(), cudaMemcpyDeviceToHost),
    "memcpy validity D2H");
  for (std::size_t row = 0; row < valid.size(); ++row) {
    expect(((bits[row / 8] >> (row % 8)) & 1) == (valid[row] ? 1 : 0),
           std::string(what) + ": validity of row " + std::to_string(row));
  }
}

template <typename T>
void check_encoding(char const* what,
                    std::vector<T> const& values,
                    cudf::type_id type,
                    std::string const& plan,
                    Tree const& tree,
                    char const* cxx,
                    std::vector<bool> const& valid = {})
{
  check_table_encoding(
    what, compress_values(values, type, plan, valid), values, type, tree, cxx, valid);
}

void test_fused_encoding()
{
  constexpr std::size_t n = 3000;
  std::vector<std::int32_t> ints(n);
  std::vector<std::int64_t> longs(n);
  std::vector<std::int16_t> shorts(n);
  std::vector<double> doubles(n);
  std::vector<bool> valid(n);
  for (std::size_t row = 0; row < n; ++row) {
    ints[row]    = static_cast<std::int32_t>(row % 977) - 300;
    longs[row]   = (std::int64_t{1} << 40) + static_cast<std::int64_t>(row * 7);
    shorts[row]  = static_cast<std::int16_t>((row % 64) - 32);
    doubles[row] = 0.25 * static_cast<double>(row % 513);
    valid[row]   = row % 5 != 3;
  }
  auto const bp   = [] { return jit::FusedTree::make(OpKind::Bitpack); };
  auto const raw  = [] { return jit::FusedTree::make(OpKind::Raw); };
  auto const for_ = [](Tree child) {
    return jit::FusedTree::make(OpKind::For, {{"deltas", child}});
  };
  auto const zz = [](Tree child) {
    return jit::FusedTree::make(OpKind::Zigzag, {{"zigzag", child}});
  };
  std::string const for_bitpack = "input -> for -> deltas, references\nfor.deltas -> bitpack\n";

  check_encoding("bitpack", ints, cudf::type_id::INT32, "input -> bitpack\n", bp(), "int32_t");
  check_encoding("for/bitpack", longs, cudf::type_id::INT64, for_bitpack, for_(bp()), "int64_t");
  check_encoding("zigzag/bitpack",
                 shorts,
                 cudf::type_id::INT16,
                 "input -> zigzag -> zigzag\nzigzag.zigzag -> bitpack\n",
                 zz(bp()),
                 "int16_t");
  check_encoding("for/raw",
                 ints,
                 cudf::type_id::INT32,
                 "input -> for -> deltas, references\n",
                 for_(raw()),
                 "int32_t");
  check_encoding(
    "double for/bitpack", doubles, cudf::type_id::FLOAT64, for_bitpack, for_(bp()), "int64_t");
  check_encoding(
    "nullable for/bitpack", ints, cudf::type_id::INT32, for_bitpack, for_(bp()), "int32_t", valid);
  check_encoding(
    "decimal32 bitpack", ints, cudf::type_id::DECIMAL32, "input -> bitpack\n", bp(), "int32_t");
  check_encoding(
    "decimal64 for/bitpack", longs, cudf::type_id::DECIMAL64, for_bitpack, for_(bp()), "int64_t");

  auto const declines = [&](char const* what, std::string const& plan) {
    auto const table = compress_values(ints, cudf::type_id::INT32, plan);
    expect(!simpatico::fused_encoding_of(*table.columns[0].plan_tree, cudf::get_default_stream()),
           std::string(what) + " has an encoding");
  };
  declines("delta", "input -> delta -> differences\ndelta.differences -> bitpack\n");
  declines("an entropy-coded packed channel",
           "input -> for -> deltas, references\n"
           "for.deltas -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
           "for.deltas.packed -> ans\n");
  declines("bitpack_gcd", "input -> bitpack_gcd\n");
  {
    auto table = compress_values(ints, cudf::type_id::INT32, "input -> bitpack\n");
    for (auto& node : table.columns[0].plan_tree->nodes) {
      if (auto* rep = dynamic_cast<simpatico::codegen_fused_representation*>(node.rep.get())) {
        rep->word_offsets = rmm::device_buffer{};
      }
    }
    expect(!simpatico::fused_encoding_of(*table.columns[0].plan_tree, cudf::get_default_stream()),
           "a bitpack without the word offsets it keeps has an encoding");
  }
  declines("for/bitpack_gcd", "input -> for -> deltas, references\nfor.deltas -> bitpack_gcd\n");
  // A plan read back no longer says a bitpack was a bitpack_gcd, so only the divisors it stored do.
  auto const read_back = [](simpatico::compressed_table& table) {
    for (auto& node : table.columns[0].plan_tree->nodes)
      node.attrs.bitpack_gcd = false;
  };
  {
    std::vector<std::int32_t> hundreds(n);
    for (std::size_t row = 0; row < n; ++row)
      hundreds[row] = static_cast<std::int32_t>(100 * (1 + row % 50));
    auto table = compress_values(hundreds, cudf::type_id::INT32, "input -> bitpack_gcd\n");
    read_back(table);
    expect(!simpatico::fused_encoding_of(*table.columns[0].plan_tree, cudf::get_default_stream()),
           "a bitpack read back with its divisors has an encoding");
  }
  {
    auto table = compress_values(ints, cudf::type_id::INT32, "input -> bitpack_gcd\n");
    read_back(table);
    check_table_encoding(
      "a bitpack read back without divisors", table, ints, cudf::type_id::INT32, bp(), "int32_t");
  }
  auto const gcd   = bp();
  gcd->bitpack_gcd = true;
  expect(simpatico::meld::plain_decode_kernel(*bp(), "int32_t").has_value(),
         "Meld declines a plain Bitpack");
  expect(!simpatico::meld::plain_decode_kernel(*gcd, "int32_t"),
         "Meld has a decoder for a bitpack_gcd");
  std::printf("  [encoding] OK\n");
}

}  // namespace

int main()
{
  try {
    test_scheme_text();
    test_declines_other_codecs();
    if (cudaSetDevice(0) != cudaSuccess) {
      std::fprintf(stderr, "test_meld_decode: cudaSetDevice failed\n");
      return 1;
    }
    test_first_mismatch();
    test_fused_encoding();
    if (std::getenv("SIMPATICO_JIT_CACHE_CLEAR")) jit::clear_jit_disk_cache();
    int const arch   = jit::arch_cc_for_current_device();
    auto const trees = closed_form_trees(/*transforms=*/2);
    int failures     = 0;
    failures += sweep<std::int8_t>("i8", "int8_t", arch, trees);
    failures += sweep<std::int16_t>("i16", "int16_t", arch, trees);
    failures += sweep<std::int32_t>("i32", "int32_t", arch, trees);
    failures += sweep<std::int64_t>("i64", "int64_t", arch, trees);
    failures += sweep<__int128>("i128", "__int128", arch, trees);
    std::printf("test_meld_decode: %s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "test_meld_decode: %s\n", e.what());
    return 1;
  }
}
