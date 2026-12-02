/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <api/compressed_table_io.hpp>
#include <api/simpatico_codegen.hpp>
#include <catch.hpp>
#include <codegen/plan/plan_interpreter.hpp>
#include <expression_evaluator/like_multiliteral.hpp>
#include <operators/onpair_representation.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

bool no_gpu()
{
  int n = 0;
  return cudaGetDeviceCount(&n) != cudaSuccess || n == 0;
}

std::unique_ptr<cudf::column> strings_column(std::vector<std::int32_t> const& offsets,
                                             std::vector<std::uint8_t> const& chars,
                                             rmm::cuda_stream_view stream)
{
  auto const n = static_cast<cudf::size_type>(offsets.size() - 1);
  rmm::device_buffer d_offsets(offsets.data(), offsets.size() * sizeof(std::int32_t), stream);
  auto offsets_col = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::INT32}, n + 1, std::move(d_offsets), rmm::device_buffer{}, 0);
  rmm::device_buffer d_chars(chars.data(), chars.size(), stream);
  return cudf::make_strings_column(n, std::move(offsets_col), std::move(d_chars), 0, {});
}

std::unique_ptr<simpatico::onpair_compressed_representation> encode_strings(
  cudf::column_view strings, rmm::cuda_stream_view stream)
{
  cudf::strings_column_view const view(strings);
  simpatico::onpair_encoder_config cfg;
  cfg.string_aligned     = true;
  cfg.reuse_dictionaries = false;
  auto const n_chars     = static_cast<std::size_t>(view.chars_size(stream));
  return simpatico::onpair_compressed_representation::encode(
    reinterpret_cast<std::uint8_t const*>(view.chars_begin(stream)),
    n_chars,
    cudf::data_type{cudf::type_id::UINT8},
    static_cast<cudf::size_type>(n_chars),
    cfg,
    stream,
    cudf::get_current_device_resource_ref(),
    view.offsets());
}

std::vector<std::uint8_t> to_host(cudf::column_view col, rmm::cuda_stream_view stream)
{
  std::vector<std::uint8_t> out(col.size());
  cudaMemcpyAsync(out.data(), col.data<std::uint8_t>(), out.size(), cudaMemcpyDeviceToHost, stream);
  stream.synchronize();
  return out;
}

std::unique_ptr<cudf::column> cudf_like(cudf::column_view strings,
                                        std::string const& pattern,
                                        rmm::cuda_stream_view stream)
{
  return cudf::strings::like(cudf::strings_column_view(strings), pattern, "", stream);
}

}  // namespace

TEST_CASE("onpair like matches cudf like from the codes", "[compression][onpair_like]")
{
  if (no_gpu()) { return; }
  rmm::cuda_stream stream;

  // Words over a small alphabet, so literals recur, overlap themselves and span tokens.
  std::mt19937 rng(7);
  std::vector<std::string> const words{
    "special", "requests", "pending", "ab", "aba", "abab", "a", "b", "the", "quickly", ""};
  std::vector<std::int32_t> offsets{0};
  std::vector<std::uint8_t> chars;
  for (int r = 0; r < 200000; ++r) {
    int const n = static_cast<int>(rng() % 6);
    for (int w = 0; w < n; ++w) {
      if (w) { chars.push_back(' '); }
      auto const& word = words[rng() % words.size()];
      chars.insert(chars.end(), word.begin(), word.end());
    }
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const strings = strings_column(offsets, chars, stream);
  auto const rep     = encode_strings(strings->view(), stream);
  REQUIRE(rep->string_aligned);
  auto const row_offsets = cudf::strings_column_view(strings->view()).offsets();

  for (std::string const pattern : {"%special%requests%",
                                    "%special%",
                                    "special%",
                                    "%requests",
                                    "special requests",
                                    "ab",
                                    "%abab%",
                                    "%aba%",
                                    "%ab%ab%",
                                    "a%b",
                                    "aba%aba",
                                    "%a",
                                    "a%",
                                    "%%the%%quickly%%",
                                    "%zz%",
                                    "the quickly%pending"}) {
    CAPTURE(pattern);
    auto const got =
      rep->like(row_offsets, pattern, false, stream, cudf::get_current_device_resource_ref());
    REQUIRE(got);
    auto const want = cudf_like(strings->view(), pattern, stream);
    auto const hits = to_host(want->view(), stream);
    REQUIRE(to_host(got->view(), stream) == hits);
    auto const negated =
      rep->like(row_offsets, pattern, true, stream, cudf::get_current_device_resource_ref());
    REQUIRE(negated);
    auto misses = to_host(negated->view(), stream);
    for (auto& m : misses)
      m ^= 1;
    REQUIRE(misses == hits);
  }
  for (std::string const pattern : {"a_b", "%", ""}) {
    CAPTURE(pattern);
    REQUIRE_FALSE(
      rep->like(row_offsets, pattern, false, stream, cudf::get_current_device_resource_ref()));
  }
}

namespace {

struct dump_column {
  std::vector<std::int32_t> offsets{0};
  std::vector<std::uint8_t> chars;
};

/// Reads a dump of u64 row count, u64 lengths, then the bytes.
dump_column read_dump(std::filesystem::path const& path)
{
  std::ifstream f(path, std::ios::binary);
  std::uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  std::vector<std::uint64_t> lens(n);
  f.read(reinterpret_cast<char*>(lens.data()), static_cast<std::streamsize>(n * 8));
  dump_column d;
  d.offsets.reserve(n + 1);
  std::uint64_t total = 0;
  for (auto l : lens) {
    total += l;
    d.offsets.push_back(static_cast<std::int32_t>(total));
  }
  d.chars.resize(total);
  f.read(reinterpret_cast<char*>(d.chars.data()), static_cast<std::streamsize>(total));
  return d;
}

double median_ms(std::function<std::unique_ptr<cudf::column>()> const& run,
                 rmm::cuda_stream_view stream)
{
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < 3; ++i)
    run();
  std::vector<double> ms;
  for (int i = 0; i < 15; ++i) {
    cudaEventRecord(a, stream.value());
    auto result = run();
    cudaEventRecord(b, stream.value());
    cudaEventSynchronize(b);
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    ms.push_back(t);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

}  // namespace

TEST_CASE("onpair like benchmark on string dumps", "[.onpair_like_bench]")
{
  if (no_gpu()) { return; }
  char const* dir_env             = std::getenv("SIRIUS_ONPAIR_LIKE_DUMPS");
  std::filesystem::path const dir = dir_env ? dir_env : "/tmp/strcmp/dump";
  struct bench_case {
    char const* column;
    std::vector<std::string> patterns;
  };
  std::vector<bench_case> const cases{
    {"o_comment", {"%special%requests%", "%special%", "%requests"}},
    {"p_name", {"%green%", "forest%"}},
    {"s_comment", {"%Customer%Complaints%"}},
    {"l_comment", {"%special%", "%furiously%"}},
  };
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  for (auto const& c : cases) {
    auto const path = dir / (std::string(c.column) + ".strings.bin");
    if (!std::filesystem::exists(path)) {
      std::printf("skip %s: no %s\n", c.column, path.c_str());
      continue;
    }
    auto const d           = read_dump(path);
    auto const strings     = strings_column(d.offsets, d.chars, stream);
    auto const rep         = encode_strings(strings->view(), stream);
    auto const row_offsets = cudf::strings_column_view(strings->view()).offsets();
    double const raw       = static_cast<double>(d.chars.size());
    double const packed    = static_cast<double>(rep->codes_buf.size() + rep->dict_buf.size() +
                                              rep->lens_nib_buf.size() + rep->sidecar_buf.size());
    std::printf("%s rows=%zu chars_MB=%.0f onpair_MB=%.0f ratio=%.2f bits=%u tokens=%zu\n",
                c.column,
                d.offsets.size() - 1,
                raw / 1e6,
                packed / 1e6,
                raw / packed,
                rep->code_bits,
                rep->dict_size);
    for (auto const& pattern : c.patterns) {
      auto const got  = rep->like(row_offsets, pattern, false, stream, mr);
      auto const want = cudf_like(strings->view(), pattern, stream);
      REQUIRE(got);
      auto const hits = to_host(want->view(), stream);
      REQUIRE(to_host(got->view(), stream) == hits);
      auto const n_hits = std::count(hits.begin(), hits.end(), std::uint8_t{1});

      auto report = [&](char const* name, double ms) {
        std::printf("  %-24s %-18s %8.3f ms %7.1f GB/s of chars\n",
                    pattern.c_str(),
                    name,
                    ms,
                    raw / ms / 1e6);
      };
      std::printf("  %-24s hits=%ld\n", pattern.c_str(), static_cast<long>(n_hits));
      report("cudf::like",
             median_ms([&] { return cudf_like(strings->view(), pattern, stream); }, stream));
      if (auto const ml = sirius::classify_like_multiliteral(pattern, "")) {
        report("sirius multiliteral",
               median_ms(
                 [&] {
                   return sirius::like_multiliteral(
                     cudf::strings_column_view(strings->view()), *ml, false, stream, mr);
                 },
                 stream));
      }
      auto const inner = pattern.substr(1, pattern.size() - 2);
      if (pattern.front() == '%' && pattern.back() == '%' && inner.find('%') == std::string::npos) {
        cudf::string_scalar const lit(inner, true, stream);
        report("cudf::contains",
               median_ms(
                 [&] {
                   return cudf::strings::contains(
                     cudf::strings_column_view(strings->view()), lit, stream);
                 },
                 stream));
      } else if (pattern.back() == '%' && pattern.find('%') == pattern.size() - 1) {
        cudf::string_scalar const lit(pattern.substr(0, pattern.size() - 1), true, stream);
        report("cudf::starts_with",
               median_ms(
                 [&] {
                   return cudf::strings::starts_with(
                     cudf::strings_column_view(strings->view()), lit, stream);
                 },
                 stream));
      } else if (pattern.front() == '%' && pattern.find('%', 1) == std::string::npos) {
        cudf::string_scalar const lit(pattern.substr(1), true, stream);
        report("cudf::ends_with",
               median_ms(
                 [&] {
                   return cudf::strings::ends_with(
                     cudf::strings_column_view(strings->view()), lit, stream);
                 },
                 stream));
      }
      report("onpair codes",
             median_ms([&] { return rep->like(row_offsets, pattern, false, stream, mr); }, stream));
    }
  }
}

// The pin path end to end on more than 2 GiB of chars: INT64 offsets, str_split's widened chars
// and their padding, and the predicated decode answering LIKE from the codes.
TEST_CASE("onpair_strings LIKE decode on large strings", "[.onpair_like_large]")
{
  if (no_gpu()) { return; }
  char const* dir_env             = std::getenv("SIRIUS_ONPAIR_LIKE_DUMPS");
  std::filesystem::path const dir = dir_env ? dir_env : "/tmp/strcmp/dump";
  auto const path                 = dir / "o_comment.strings.bin";
  if (!std::filesystem::exists(path)) { return; }
  auto const d = read_dump(path);
  // Repeat the dump past 2 GiB, then trim to a length that leaves widened-chars padding.
  std::vector<std::int64_t> offsets{0};
  std::vector<std::uint8_t> chars;
  std::size_t const target = (std::size_t{5} << 29) + 3;
  while (chars.size() < target) {
    for (std::size_t r = 0; r + 1 < d.offsets.size() && chars.size() < target; ++r) {
      chars.insert(chars.end(), d.chars.begin() + d.offsets[r], d.chars.begin() + d.offsets[r + 1]);
      offsets.push_back(static_cast<std::int64_t>(chars.size()));
    }
  }
  rmm::cuda_stream stream;
  auto mr      = cudf::get_current_device_resource_ref();
  auto const n = static_cast<cudf::size_type>(offsets.size() - 1);
  rmm::device_buffer d_offsets(offsets.data(), offsets.size() * sizeof(std::int64_t), stream);
  auto offsets_col = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::INT64}, n + 1, std::move(d_offsets), rmm::device_buffer{}, 0);
  rmm::device_buffer d_chars(chars.data(), chars.size(), stream);
  auto strings = cudf::make_strings_column(n, std::move(offsets_col), std::move(d_chars), 0, {});
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(strings));
  cudf::table const tbl(std::move(cols));

  std::string const plan =
    "input -> str_split -> offsets, chars\n"
    "str_split.chars -> onpair_strings\n"
    "str_split.offsets -> delta -> differences\n"
    "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
  auto const ct    = simpatico::compress_with_plan(tbl.view(), plan, stream, mr);
  auto const& tree = *ct.columns[0].plan_tree;
  REQUIRE(simpatico::probe_column(tree).can_answer_like);
  for (bool const negated : {false, true}) {
    for (std::string const pattern : {"%special%requests%", "%requests", "furiously%"}) {
      CAPTURE(pattern, negated);
      simpatico::decode_predicate pred;
      pred.like         = pattern;
      pred.like_negated = negated;
      std::string error;
      auto const got = simpatico::decompress_column(tree, stream, mr, &error, &pred);
      REQUIRE(got);
      auto want = cudf_like(tbl.view().column(0), pattern, stream);
      auto hits = to_host(want->view(), stream);
      if (negated) {
        for (auto& h : hits)
          h ^= 1;
      }
      auto const answer = to_host(got->view(), stream);
      std::size_t wrong = 0, first = answer.size();
      for (std::size_t i = 0; i < answer.size(); ++i) {
        if (answer[i] != hits[i]) {
          ++wrong;
          first = std::min(first, i);
        }
      }
      CAPTURE(wrong, first, answer.size());
      REQUIRE(wrong == 0);
    }
  }
}

// The pin plans' footprint and full-decode throughput per string column dump, for the
// columns a query projects rather than filters.
TEST_CASE("onpair_strings pin plan footprint and decode throughput", "[.onpair_decode_bench]")
{
  if (no_gpu()) { return; }
  char const* dir_env             = std::getenv("SIRIUS_ONPAIR_LIKE_DUMPS");
  std::filesystem::path const dir = dir_env ? dir_env : "/tmp/strcmp/dump";
  std::string const offsets_plan =
    "str_split.offsets -> delta -> differences\n"
    "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
  std::vector<std::pair<char const*, std::string>> const plans{
    {"onpair_strings",
     "input -> str_split -> offsets, chars\nstr_split.chars -> onpair_strings\n" + offsets_plan},
    {"raw_chars", "input -> str_split -> offsets, chars\n" + offsets_plan},
  };
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  for (char const* column :
       {"c_name", "c_address", "c_phone", "c_comment", "o_comment", "p_name", "s_comment"}) {
    auto const path = dir / (std::string(column) + ".strings.bin");
    if (!std::filesystem::exists(path)) { continue; }
    auto const d   = read_dump(path);
    auto strings   = strings_column(d.offsets, d.chars, stream);
    auto const raw = static_cast<double>(d.chars.size() + d.offsets.size() * 4);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::move(strings));
    cudf::table const tbl(std::move(cols));
    for (auto const& [name, plan] : plans) {
      auto const ct = simpatico::compress_with_plan(tbl.view(), plan, stream, mr);
      std::vector<std::uint8_t> header;
      std::vector<simpatico::payload_buffer_ref> buffers;
      std::uint64_t payload = 0;
      REQUIRE(
        simpatico::build_compressed_table_header(ct, header, buffers, payload, stream).empty());
      auto const& tree = *ct.columns[0].plan_tree;
      auto const ms    = median_ms(
        [&] {
          std::string error;
          return simpatico::decompress_column(tree, stream, mr, &error);
        },
        stream);
      std::printf("%-10s %-15s rows=%zu avg=%.1fB fraction=%.3f decode=%.3f ms %.0f GB/s\n",
                  column,
                  name,
                  d.offsets.size() - 1,
                  static_cast<double>(d.chars.size()) / static_cast<double>(d.offsets.size() - 1),
                  static_cast<double>(header.size() + payload) / raw,
                  ms,
                  raw / (ms * 1e6));
    }
  }
}
