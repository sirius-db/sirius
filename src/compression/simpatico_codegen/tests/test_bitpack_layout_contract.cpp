// SPDX-License-Identifier: Apache-2.0
//
// Production-path contract for Bitpack's layout boundary:
//   encode kernel: strided OverAllocate scratch
//   persisted rep: dense Compact words + decode gather guard words
//   decode kernel: Compact words + synthesized bp_offsets

#include "api/compressed_table_io.hpp"
#include "api/simpatico_codegen.hpp"
#include "codegen/device_buffer.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/plan/leaf_desc.hpp"
#include "test_utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr std::int32_t kPartialRows = 17;
constexpr std::int32_t kNumRows = 3 * static_cast<std::int32_t>(codegen::kChunkSize) + kPartialRows;

std::unique_ptr<cudf::table> make_layout_fixture()
{
  std::vector<std::int32_t> host(static_cast<std::size_t>(kNumRows));
  for (std::int32_t i = 0; i < kNumRows; ++i) {
    auto const chunk = i / codegen::kChunkSize;
    auto const pos   = i % codegen::kChunkSize;
    switch (chunk) {
      case 0:
        // Zero-bit chunk: all residuals from chunk_min are zero.
        host[static_cast<std::size_t>(i)] = 40;
        break;
      case 1:
        // One-bit chunk, after its common divisor 20 is divided out.
        host[static_cast<std::size_t>(i)] = 100 + 20 * (pos & 1);
        break;
      case 2:
        // Ten-bit chunk.
        host[static_cast<std::size_t>(i)] = pos;
        break;
      default:
        // Partial final chunk with a 16-bit range. Its one non-zero residual, 65533, is
        // coprime to 10, so the divisor is 1 and it keeps exercising a wide bit width.
        host[static_cast<std::size_t>(i)] = pos == kPartialRows - 1 ? 65534 : 1;
        break;
    }
  }

  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, kNumRows, cudf::mask_state::UNALLOCATED);
  auto const rc = cudaMemcpy(col->mutable_view().head<std::int32_t>(),
                             host.data(),
                             host.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice);
  if (rc != cudaSuccess) throw std::runtime_error("fixture HtoD copy failed");

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> make_int64_width_fixture()
{
  constexpr std::int32_t num_rows = 65 * codegen::kChunkSize + kPartialRows;
  std::vector<std::int64_t> host(static_cast<std::size_t>(num_rows));
  for (std::int32_t chunk = 0; chunk < 66; ++chunk) {
    auto const bits  = std::min(chunk, 64);
    auto const count = chunk == 65 ? kPartialRows : codegen::kChunkSize;
    auto const mask  = bits == 64 ? UINT64_MAX : (std::uint64_t{1} << bits) - 1;
    auto const base  = std::bit_cast<std::uint64_t>(
      bits == 0 ? std::int64_t{-7} : std::numeric_limits<std::int64_t>::min());
    for (std::int32_t pos = 0; pos < count; ++pos) {
      // Put both extrema at chunk boundaries; vary the intervening packed reads.
      auto const residual = pos == 0 ? std::uint64_t{0}
                            : pos == count - 1
                              ? mask
                              : (static_cast<std::uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) & mask;
      host[static_cast<std::size_t>(chunk * codegen::kChunkSize + pos)] =
        std::bit_cast<std::int64_t>(base + residual);
    }
  }

  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, num_rows, cudf::mask_state::UNALLOCATED);
  auto const rc = cudaMemcpy(col->mutable_view().head<std::int64_t>(),
                             host.data(),
                             host.size() * sizeof(std::int64_t),
                             cudaMemcpyHostToDevice);
  if (rc != cudaSuccess) throw std::runtime_error("int64 fixture HtoD copy failed");

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  return std::make_unique<cudf::table>(std::move(cols));
}

simpatico::leaf_desc const& find_bitpack_leaf(
  std::vector<std::vector<simpatico::leaf_desc>> const& columns)
{
  expect(columns.size() == 1, "describe: expected one column");
  auto const it = std::find_if(columns[0].begin(), columns[0].end(), [](auto const& leaf) {
    return leaf.kind == simpatico::OpId::Bitpack;
  });
  expect(it != columns[0].end(), "describe: missing bitpack leaf");
  return *it;
}

simpatico::leaf_buffer_desc const& find_buffer(simpatico::leaf_desc const& leaf, char const* name)
{
  auto const it = std::find_if(leaf.buffers.begin(), leaf.buffers.end(), [&](auto const& buffer) {
    return buffer.name == name;
  });
  expect(it != leaf.buffers.end(), (std::string("missing bitpack buffer: ") + name).c_str());
  return *it;
}

template <typename T>
std::vector<T> copy_buffer(simpatico::leaf_buffer_desc const& buffer)
{
  expect(buffer.size_bytes == buffer.num_rows * sizeof(T), "buffer byte/row size mismatch");
  std::vector<T> host(static_cast<std::size_t>(buffer.num_rows));
  if (!host.empty()) {
    auto const rc =
      cudaMemcpy(host.data(), buffer.device_ptr, buffer.size_bytes, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) throw std::runtime_error("buffer DtoH copy failed");
  }
  return host;
}

void test_compact_persistence_and_decode()
{
  auto input        = make_layout_fixture();
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();

  auto compressed = simpatico::compress_with_plan(
    input->view(),
    "input -> bitpack_gcd -> chunk_min, chunk_count, chunk_bits, packed\n",
    stream,
    mr);

  auto const description  = compressed.describe(stream);
  auto const& leaf        = find_bitpack_leaf(description);
  auto const& counts_desc = find_buffer(leaf, "chunk_count");
  auto const& divs_desc   = find_buffer(leaf, "chunk_divisors");
  auto const& bits_desc   = find_buffer(leaf, "chunk_bits");
  auto const& packed_desc = find_buffer(leaf, "packed");

  auto const counts = copy_buffer<std::int32_t>(counts_desc);
  auto const bits   = copy_buffer<std::uint8_t>(bits_desc);
  expect(counts == std::vector<std::int32_t>({1024, 1024, 1024, kPartialRows}),
         "unexpected per-chunk counts");
  expect(bits == std::vector<std::uint8_t>({0, 1, 10, 16}), "unexpected per-chunk bit widths");
  // The folded-in common divisor of the residuals: chunk 1 alternates 100 and 120, so
  // its divisor is 20. Chunk 0 is constant and the others have residuals coprime to 10,
  // so their divisor is the no-op 1.
  auto const divisors = copy_buffer<std::int32_t>(divs_desc);
  expect(divisors == std::vector<std::int32_t>({1, 20, 1, 1}), "unexpected per-chunk divisors");

  std::uint64_t expected_words = 0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] == 0) {
      // Match NwordsFromChunk: empty structural chunks retain one readable
      // word even though normal top-level input cannot produce such a chunk.
      ++expected_words;
      continue;
    }
    auto const live_bits =
      static_cast<std::uint64_t>(counts[i]) * static_cast<std::uint64_t>(bits[i]);
    expected_words += (live_bits + 31) / 32;
  }
  // The persisted packed column is the dense Compact words plus the guard words that keep
  // the decode gather addressable: simpatico_bitunpack_one loads packed[word_in ..
  // word_in + 2] unconditionally, and its 128-bit counterpart reaches word_in + 4 (a
  // 128-bit value at an arbitrary bit offset spans ceil((128+31)/32) = 5 words), so the
  // buffer is sized for the wider of the two regardless of dtype. Anything wider than
  // this means the OverAllocate encode stride leaked into the persisted rep.
  constexpr std::uint64_t kDecodeGuardWords = 5;  // compact_bitpack_packed; covers that reach
  expect(expected_words == 361, "fixture no longer exercises the intended compact sizes");
  expect(packed_desc.num_rows == expected_words + kDecodeGuardWords,
         "persisted packed column is not compact words plus decode guard");
  expect(packed_desc.size_bytes == (expected_words + kDecodeGuardWords) * sizeof(std::uint32_t),
         "persisted packed byte size includes OverAllocate stride");

  // The guard words are part of the buffer's logical size, so serialization carries them
  // and a reader that allocates exactly size_bytes already covers the gather reach.
  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> payload_refs;
  std::uint64_t payload_bytes = 0;
  auto err                    = simpatico::build_compressed_table_header(
    compressed, header, payload_refs, payload_bytes, stream);
  expect(err.empty(), err.empty() ? "header build failed" : err.c_str());
  auto const packed_ref =
    std::find_if(payload_refs.begin(), payload_refs.end(), [&](auto const& ref) {
      return ref.device_ptr == packed_desc.device_ptr;
    });
  expect(packed_ref != payload_refs.end(), "serialized payload omitted packed buffer");
  expect(packed_ref->size_bytes == packed_desc.size_bytes,
         "serialized packed payload disagrees with the persisted column");
  auto expected_allocation = packed_ref->size_bytes;
  if constexpr (!std::is_same_v<simpatico::column_data_buffer, rmm::device_buffer>) {
    auto const alignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
    expected_allocation  = (expected_allocation + alignment - 1) / alignment * alignment;
  }
  expect(packed_ref->alloc_bytes == expected_allocation,
         "reconstructed packed allocation includes allocator alignment padding");
  // Each buffer starts at a multiple of payload_buffer_alignment, right after the one before.
  expect(std::all_of(
           payload_refs.begin(),
           payload_refs.end(),
           [](auto const& ref) { return ref.offset % simpatico::payload_buffer_alignment == 0; }),
         "a payload buffer does not start at the payload alignment");
  expect(payload_bytes == std::accumulate(payload_refs.begin(),
                                          payload_refs.end(),
                                          std::uint64_t{0},
                                          [](std::uint64_t total, auto const& ref) {
                                            return total + rmm::align_up(
                                                             ref.size_bytes,
                                                             simpatico::payload_buffer_alignment);
                                          }),
         "payload byte count is not the sum of aligned buffer sizes");

  std::vector<std::uint8_t> payload(static_cast<std::size_t>(payload_bytes));
  for (auto const& ref : payload_refs) {
    if (ref.size_bytes == 0) continue;
    auto const rc = cudaMemcpy(
      payload.data() + ref.offset, ref.device_ptr, ref.size_bytes, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) throw std::runtime_error("payload DtoH copy failed");
  }

  simpatico::payload_fetch_fn fetch =
    [&](std::uint64_t offset, std::size_t size, void* dst, ::cuda::stream_ref fetch_stream) {
      auto const rc = cudaMemcpyAsync(
        dst, payload.data() + offset, size, cudaMemcpyHostToDevice, fetch_stream.get());
      if (rc != cudaSuccess) throw std::runtime_error("payload HtoD fetch failed");
    };
  std::string read_error;
  auto restored =
    simpatico::read_compressed_table_from_memory(header, fetch, stream, mr, &read_error);
  expect(read_error.empty(), read_error.empty() ? "memory read failed" : read_error.c_str());
  expect(restored.num_columns() == 1, "memory read returned wrong column count");

  auto output = simpatico::decompress(restored, stream, mr);
  expect(output != nullptr, "compact decode returned null");
  expect(columns_equal(input->view().column(0), output->view().column(0)),
         "compact decode with synthesized bp_offsets changed data");
}

void test_int64_widths_and_tail()
{
  auto input        = make_int64_width_fixture();
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();

  auto compressed = simpatico::compress_with_plan(
    input->view(), "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n", stream, mr);

  auto const description = compressed.describe(stream);
  auto const& leaf       = find_bitpack_leaf(description);
  auto const counts      = copy_buffer<std::int32_t>(find_buffer(leaf, "chunk_count"));
  auto const bits        = copy_buffer<std::uint8_t>(find_buffer(leaf, "chunk_bits"));
  std::vector<std::int32_t> expected_counts(66, codegen::kChunkSize);
  expected_counts.back() = kPartialRows;
  std::vector<std::uint8_t> expected_bits(66);
  std::iota(expected_bits.begin(), expected_bits.end(), std::uint8_t{0});
  expected_bits.back() = 64;
  expect(counts == expected_counts, "unexpected int64 per-chunk counts");
  expect(bits == expected_bits, "unexpected int64 per-chunk bit widths");

  auto output = simpatico::decompress(compressed, stream, mr);
  expect(output != nullptr, "int64 decode returned null");
  expect(columns_equal(input->view().column(0), output->view().column(0)),
         "int64 decode changed data across bit widths or the tail");
}

}  // namespace

// Plain bitpack does not detect divisors: chunk 1's 100/120 packs at the 5 bits of its
// range, and the divisor channel is dropped.
void test_plain_bitpack_skips_divisor()
{
  auto input        = make_layout_fixture();
  auto const stream = cudf::get_default_stream();
  auto const mr     = rmm::mr::get_current_device_resource_ref();

  auto compressed = simpatico::compress_with_plan(
    input->view(), "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n", stream, mr);
  auto const description = compressed.describe(stream);
  auto const& leaf       = find_bitpack_leaf(description);
  auto const bits        = copy_buffer<std::uint8_t>(find_buffer(leaf, "chunk_bits"));
  expect(bits == std::vector<std::uint8_t>({0, 5, 10, 16}), "unexpected plain bit widths");
  expect(find_buffer(leaf, "chunk_divisors").num_rows == 0, "plain bitpack kept divisors");
}

int main()
{
  if (cudaSetDevice(0) != cudaSuccess) {
    std::fprintf(stderr, "test_bitpack_layout_contract: cudaSetDevice failed\n");
    return 1;
  }
  try {
    test_compact_persistence_and_decode();
    test_plain_bitpack_skips_divisor();
    test_int64_widths_and_tail();
    std::printf("test_bitpack_layout_contract: PASS\n");
    return 0;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "test_bitpack_layout_contract: FAIL: %s\n", e.what());
    return 1;
  }
}
