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

/**
 * @file test_fused_scan_filter_delivery.cpp
 * @brief Verify filtered output prefixes and retention of columns needed by residual filters.
 *
 * Codec cases check delivered_prefix; engine cases drop trailing filter-only columns only when the
 * scan's whole filter was applied. Join-filter acceptance or refusal does not complete a partially
 * applied scan filter. Nullable selected values compact with their validity, and a join filter on
 * a nullable key decides a null row by the filter's own NULL policy.
 */

#include "api/simpatico_codegen.hpp"
#include "codegen/selection/decompression_pushdown_policy.hpp"
#include "codegen/selection/selection.hpp"
#include "codegen/util/stream_pool.hpp"
#include "scan/fused_scan_filter_test_utils.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <catch.hpp>
#include <compression/compressed_scan.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace sirius::test::fused_scan_filter;

namespace {

namespace sc = sirius::codegen;

constexpr char const* kEqualitySourcePlans =
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";

/// "n" is dictionary-encoded with bitpacked codes, which decodes on the compacted dict_codes route.
constexpr char const* kStringSourcePlans =
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";

/// The validity of "n" travels beside its encoded column (plan/validity.cpp), so the plan names no
/// null_mask channel; the filtered decode compacts it beside the values.
constexpr char const* kNullableStringSourcePlans =
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n"
  "---\n"
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";

bool every_row(cudf::size_type) { return true; }

bool null_in_nullable_source(cudf::size_type i) { return i % 7 == 0; }

simpatico::compressed_table compress_equality_source(::cuda::stream_ref stream)
{
  std::vector<std::int32_t> v(kRows);
  std::vector<std::int32_t> k(kRows);
  std::vector<std::string> s(kRows);
  for (cudf::size_type i = 0; i < kRows; ++i) {
    v[static_cast<std::size_t>(i)] = i % 100;
    k[static_cast<std::size_t>(i)] = i % 50;
    s[static_cast<std::size_t>(i)] = key_string(i);
  }
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(upload_column(v, stream));
  cols.push_back(upload_column(k, stream));
  cols.push_back(upload_strings(s, stream));
  stream.sync();
  cudf::table const table{std::move(cols)};
  return simpatico::compress_with_plan(
    table.view(), kEqualitySourcePlans, stream, cudf::get_current_device_resource_ref());
}

simpatico::compressed_table compress_string_source(bool nullable, ::cuda::stream_ref stream)
{
  std::vector<std::int32_t> v(kRows);
  std::vector<std::string> n(kRows);
  std::vector<std::int32_t> f(kRows);
  std::vector<bool> valid;
  if (nullable) { valid.resize(kRows); }
  for (cudf::size_type i = 0; i < kRows; ++i) {
    auto const row     = static_cast<std::size_t>(i);
    bool const is_null = nullable && null_in_nullable_source(i);
    v[row]             = i % 100;
    n[row]             = is_null ? std::string{} : key_string(i);
    f[row]             = i % kFilterModulus;
    if (nullable) { valid[row] = !is_null; }
  }
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(upload_column(v, stream));
  cols.push_back(upload_strings(n, stream, valid));
  cols.push_back(upload_column(f, stream));
  stream.sync();
  cudf::table const table{std::move(cols)};
  return simpatico::compress_with_plan(table.view(),
                                       nullable ? kNullableStringSourcePlans : kStringSourcePlans,
                                       stream,
                                       cudf::get_current_device_resource_ref());
}

/// The rows of a string source that @p keep selects, column by column ("n" is nullopt where null).
struct string_source_rows {
  std::vector<std::int32_t> v;
  std::vector<std::optional<std::string>> n;
  std::vector<std::int32_t> f;
};

string_source_rows string_rows_where(std::predicate<cudf::size_type> auto keep, bool nullable)
{
  string_source_rows rows;
  for (cudf::size_type i = 0; i < kRows; ++i) {
    if (keep(i)) {
      rows.v.push_back(i % 100);
      rows.n.push_back(nullable && null_in_nullable_source(i)
                         ? std::nullopt
                         : std::optional<std::string>{key_string(i)});
      rows.f.push_back(i % kFilterModulus);
    }
  }
  return rows;
}

/// The values of STRING column @p col, with nullopt for each null row.
std::vector<std::optional<std::string>> nullable_strings_to_host(cudf::column_view const& col,
                                                                 ::cuda::stream_ref stream)
{
  auto const values = strings_to_host(col, stream);
  std::vector<std::optional<std::string>> out(values.begin(), values.end());
  if (!col.nullable()) { return out; }
  std::vector<cudf::bitmask_type> words(
    static_cast<std::size_t>(cudf::num_bitmask_words(col.offset() + col.size())));
  REQUIRE(cudaMemcpyAsync(words.data(),
                          col.null_mask(),
                          words.size() * sizeof(cudf::bitmask_type),
                          cudaMemcpyDeviceToHost,
                          stream.get()) == cudaSuccess);
  stream.sync();
  for (cudf::size_type i = 0; i < col.size(); ++i) {
    if (!cudf::bit_is_set(words.data(), col.offset() + i)) {
      out[static_cast<std::size_t>(i)].reset();
    }
  }
  return out;
}

/// @p out holds exactly the first @p width columns of @p rows, values included.
void require_columns(cudf::table_view out,
                     source_rows const& rows,
                     std::size_t width,
                     ::cuda::stream_ref stream)
{
  REQUIRE(static_cast<std::size_t>(out.num_columns()) == width);
  CHECK(column_to_host(out.column(0), stream) == rows.v);
  CHECK(column_to_host(out.column(1), stream) == rows.k);
  if (width > kOutputWidth) { CHECK(column_to_host(out.column(2), stream) == rows.f); }
}

/// @p out holds exactly the first @p width columns of @p rows, values and nulls included.
void require_columns(cudf::table_view out,
                     string_source_rows const& rows,
                     std::size_t width,
                     ::cuda::stream_ref stream)
{
  REQUIRE(static_cast<std::size_t>(out.num_columns()) == width);
  CHECK(column_to_host(out.column(0), stream) == rows.v);
  CHECK(nullable_strings_to_host(out.column(1), stream) == rows.n);
  if (width > kOutputWidth) { CHECK(column_to_host(out.column(2), stream) == rows.f); }
}

/// A codec request whose only source is the range on "f", with every column on its bitpack route.
sc::scan_filter_request range_request(std::optional<std::size_t> delivered_prefix,
                                      sc::range_predicate range = {kFilterLo, kFilterHi})
{
  sc::scan_filter_request request;
  request.filters.push_back({2, range});
  request.routes = {
    sc::decode_route::bitpack_mask, sc::decode_route::bitpack_mask, sc::decode_route::bitpack_mask};
  request.delivered_prefix = delivered_prefix;
  return request;
}

/// A codec request whose only source is an equality on "s" over @p keys, delivering "v" and "k".
sc::scan_filter_request equality_request(std::vector<std::string> keys)
{
  sc::scan_filter_request request;
  request.bool8_filters.push_back({2, std::move(keys)});
  request.routes = {
    sc::decode_route::bitpack_mask, sc::decode_route::bitpack_mask, sc::decode_route::dict_codes};
  request.delivered_prefix = kOutputWidth;
  return request;
}

struct decode_environment {
  using tracking = cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope;

  static cucascade::memory::gpu_memory_space_config config(bool per_stream)
  {
    int device = -1;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    cucascade::memory::gpu_memory_space_config config;
    config.device_id              = device;
    config.memory_capacity        = 16U << 20;
    config.per_stream_reservation = per_stream;
    return config;
  }

  explicit decode_environment(::cuda::stream_ref stream, bool per_stream = false)
    : space{config(per_stream)},
      stream{stream},
      tracking_scope{per_stream ? tracking::PER_STREAM : tracking::PER_THREAD}
  {
    auto* allocator =
      space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    REQUIRE(allocator != nullptr);
    auto reservation = space.make_reservation(8U << 20);
    REQUIRE(reservation != nullptr);
    REQUIRE(allocator->attach_reservation_to_tracker(stream, std::move(reservation)));
  }

  ~decode_environment()
  {
    space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()
      ->reset_stream_reservation(stream);
  }

  cucascade::memory::memory_space space;
  ::cuda::stream_ref stream;
  tracking tracking_scope;
};

sirius::decompress_result decompress_with(decode_environment& environment,
                                          simpatico::compressed_table const& chunk,
                                          sirius::pushdown_request request,
                                          ::cuda::stream_ref stream)
{
  sirius::decompression_pushdown_scan const scan{std::move(request)};
  return sirius::decompress_chunk(chunk,
                                  kSelected,
                                  &scan,
                                  sirius::decode_visibility_mask{},
                                  environment.space,
                                  environment.tracking_scope,
                                  stream,
                                  environment.space.get_default_allocator());
}

/// Join filters per selected slot, as a scan attaches them to a batch.
using slot_probes = std::vector<std::vector<sirius::membership_probe>>;

/// A join filter backed by @p keys and ordered by @p selectivity_rank, which defaults to the rank a
/// snapshot gives an exact hash set.
sirius::membership_probe key_set_probe(
  std::shared_ptr<sirius::op::sirius_dynamic_in_list_filter> keys,
  std::uint8_t selectivity_rank = 1)
{
  auto const num_keys = static_cast<std::uint64_t>(keys->size());
  return {[keys = std::move(keys)](cudf::column_view const& column,
                                   std::uint32_t const* prior_mask_words,
                                   ::cuda::stream_ref s,
                                   ::cuda::mr::device_resource_ref mr) {
            return keys->compute_mask(column, prior_mask_words, /*device_id=*/0, s, mr);
          },
          selectivity_rank,
          num_keys};
}

/// A join filter that declines every batch, as one does when the slot's type is outside its key
/// family.
sirius::membership_probe declining_probe()
{
  return {[](cudf::column_view const&,
             std::uint32_t const*,
             ::cuda::stream_ref,
             ::cuda::mr::device_resource_ref) { return std::unique_ptr<cudf::column>{}; },
          /*selectivity_rank=*/1,
          /*num_keys=*/10};
}

/// @p probe as the only join filter, on @p slot.
slot_probes one_probe(std::size_t slot, sirius::membership_probe probe)
{
  slot_probes probes(kSelected.size());
  probes[slot].push_back(std::move(probe));
  return probes;
}

/// Decodes @p chunk under @p request with @p probes attached through
/// `decompression_pushdown_scan::with_membership_probes`, the way a scan refreshes a batch's join
/// filters.
sirius::decompress_result decompress_with_probes(
  decode_environment& environment,
  simpatico::compressed_table const& chunk,
  sirius::pushdown_request request,
  slot_probes probes,
  ::cuda::stream_ref stream,
  sirius::decode_visibility_mask const& keep_mask    = {},
  sirius::membership_measurement_request measurement = {})
{
  auto const scan = sirius::decompression_pushdown_scan{std::move(request)}.with_membership_probes(
    std::move(probes), /*generation=*/1, measurement);
  return sirius::decompress_chunk(chunk,
                                  kSelected,
                                  scan.get(),
                                  keep_mask,
                                  environment.space,
                                  environment.tracking_scope,
                                  stream,
                                  environment.space.get_default_allocator());
}

}  // namespace

//===----------------------------------------------------------------------===//
// Codec: simpatico::decompress_scan_filter
//===----------------------------------------------------------------------===//

TEST_CASE("an applied filtered decode delivers only its prefix", "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(
    ct, kSelected, range_request(kOutputWidth), result, pool, stream, mr);

  REQUIRE(result.applied);
  auto const expected = rows_where(in_filter_range);
  REQUIRE(result.survivor_count == static_cast<std::int64_t>(expected.v.size()));
  CHECK(result.routes.size() == kOutputWidth);
  require_columns(out->view(), expected, kOutputWidth, stream);
}

TEST_CASE("a filtered decode with no survivors delivers empty prefix columns",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  // "f" never exceeds 999, so this range keeps nothing.
  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(
    ct, kSelected, range_request(kOutputWidth, {2000, 3000}), result, pool, stream, mr);

  REQUIRE(result.applied);
  CHECK(result.survivor_count == 0);
  REQUIRE(static_cast<std::size_t>(out->num_columns()) == kOutputWidth);
  for (cudf::size_type c = 0; c < out->num_columns(); ++c) {
    CHECK(out->view().column(c).size() == 0);
    CHECK(out->view().column(c).type() == cudf::data_type{cudf::type_id::INT32});
  }
}

TEST_CASE("a disabled fused decode policy refuses compaction on the same worker",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));
  auto request = range_request(kOutputWidth);
  for (bool const enabled : {false, true, false}) {
    request.enable_fused_scan_filter = enabled;
    sc::scan_filter_result result;
    auto out = simpatico::decompress_scan_filter(ct, kSelected, request, result, pool, stream, mr);
    REQUIRE(result.applied == enabled);
    if (enabled) {
      REQUIRE(out != nullptr);
      require_columns(out->view(), rows_where(in_filter_range), kOutputWidth, stream);
    } else {
      REQUIRE(out != nullptr);
      REQUIRE(out->num_rows() == kRows);
      REQUIRE(static_cast<std::size_t>(out->num_columns()) == kSelected.size());
    }
  }
}

TEST_CASE("fused selectivity and index thresholds are supplied per decode request",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));
  auto request = range_request(kOutputWidth);
  // The range keeps about 6% of rows. Alternate policies on the same worker to detect caching.
  for (double const cap : {0.01, 0.10, 0.01}) {
    request.fused_scan.max_selectivity = cap;
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(ct, kSelected, request, result, pool, stream, mr);
    REQUIRE(result.applied == (cap > 0.05));
    if (result.applied) {
      require_columns(output->view(), rows_where(in_filter_range), kOutputWidth, stream);
    } else {
      REQUIRE(result.status == sc::scan_filter_status::declined_unselective);
      REQUIRE(output->num_rows() == kRows);
    }
  }
  request.fused_scan.max_selectivity = 0.35;
  for (double const index_cap : {0.01, 0.15, 0.01}) {
    request.fused_scan.index_walk_max_selectivity = index_cap;
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(ct, kSelected, request, result, pool, stream, mr);
    REQUIRE(result.applied);
    CHECK((result.row_indices.size() != 0) == (index_cap > 0.05));
    require_columns(output->view(), rows_where(in_filter_range), kOutputWidth, stream);
  }
  request.routes[0] = sc::decode_route::full;
  for (double const cap : {0.01, 0.10, 0.01}) {
    request.fused_scan.full_route_max_selectivity = cap;
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(ct, kSelected, request, result, pool, stream, mr);
    REQUIRE(result.applied == (cap > 0.05));
    if (result.applied) {
      require_columns(output->view(), rows_where(in_filter_range), kOutputWidth, stream);
    } else {
      REQUIRE(result.status == sc::scan_filter_status::declined_unselective);
      REQUIRE(output->num_rows() == kRows);
    }
  }
}

TEST_CASE("compaction forecasts use the request's selectivity and clamp at full width",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const chunk                = compress_range_source(stream);
  for (double const threshold : {0.20, 2.0}) {
    auto request                       = covered_request(kOutputWidth);
    request.fused_scan.max_selectivity = threshold;
    auto const scan                    = sirius::decompression_pushdown_scan{std::move(request)};
    auto const forecast                = scan.forecast_compaction(chunk, kSelected);
    REQUIRE(forecast.compacts);
    REQUIRE(forecast.survivors_bounded);
    REQUIRE(forecast.max_surviving_fraction == (threshold > 1.0 ? 1.0 : threshold));
  }
}

TEST_CASE("disabled fused scan policy survives request cloning and forecasting",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream  = cudf::get_default_stream();
  auto const chunk                 = compress_string_source(false, stream);
  auto request                     = covered_request(kOutputWidth);
  request.enable_fused_scan_filter = false;
  request.fused_scan               = {.diagnostics                = true,
                                      .max_selectivity            = 0.23,
                                      .full_route_max_selectivity = 0.07,
                                      .index_walk_max_selectivity = 0.09,
                                      .max_membership_sources     = 3};
  sirius::decompression_pushdown_scan scan(std::move(request));
  auto narrowed = scan.without_row_selection();
  REQUIRE(narrowed != nullptr);
  auto refreshed = narrowed->with_membership_probes({}, 1, {})->for_chunk(chunk, kSelected);
  REQUIRE(refreshed != nullptr);
  REQUIRE_FALSE(refreshed->request().enable_fused_scan_filter);
  auto const& policy = refreshed->request().fused_scan;
  CHECK(policy.diagnostics);
  CHECK(policy.max_selectivity == 0.23);
  CHECK(policy.full_route_max_selectivity == 0.07);
  CHECK(policy.index_walk_max_selectivity == 0.09);
  CHECK(policy.max_membership_sources == 3);
  REQUIRE_FALSE(refreshed->forecast_compaction(chunk, kSelected).compacts);
}

TEST_CASE("empty fused requests retain diagnostics through narrowing",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const chunk                = compress_range_source(stream);
  for (bool const diagnostics : {false, true}) {
    sirius::pushdown_request request;
    request.fused_scan.diagnostics     = diagnostics;
    request.fused_scan.max_selectivity = 0.21;
    sirius::decompression_pushdown_scan scan(std::move(request));
    auto const narrowed  = scan.without_row_selection();
    auto const projected = scan.for_chunk(chunk, kSelected);
    REQUIRE(static_cast<bool>(narrowed) == diagnostics);
    REQUIRE(static_cast<bool>(projected) == diagnostics);
    if (diagnostics) {
      auto const narrowed_chunk = narrowed->for_chunk(chunk, kSelected);
      REQUIRE(narrowed_chunk != nullptr);
      for (auto const& retained : {narrowed, projected, narrowed_chunk}) {
        REQUIRE(retained->request().empty());
        CHECK(retained->request().enable_fused_scan_filter);
        CHECK(retained->request().fused_scan.diagnostics);
        CHECK(retained->request().fused_scan.max_selectivity == 0.21);
      }
    }
  }
}

TEST_CASE("a filtered decode over a null-masked column compacts its validity with its values",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_string_source(/*nullable=*/true, stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  // The stored bitmask of "n" spans the whole chunk; whichever route decodes the values, the
  // survivors' bits are compacted beside them.
  auto const route = GENERATE(sc::decode_route::full, sc::decode_route::dict_codes);
  CAPTURE(static_cast<int>(route));
  auto request      = range_request(kOutputWidth);
  request.routes[1] = route;
  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(ct, kSelected, request, result, pool, stream, mr);

  REQUIRE(result.applied);
  auto const expected = string_rows_where(in_filter_range, /*nullable=*/true);
  REQUIRE(out->view().column(1).null_count() ==
          std::ranges::count_if(expected.n, [](auto const& n) { return !n.has_value(); }));
  require_columns(out->view(), expected, kOutputWidth, stream);
}

TEST_CASE("a delivered prefix outside [1, selected] refuses the filtered decode",
          "[fused_scan_filter][delivery]")
{
  // With the gate off every request is refused, which would pass this case for the wrong reason.
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  auto const prefix = GENERATE(std::size_t{0}, std::size_t{4});
  CAPTURE(prefix);
  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(
    ct, kSelected, range_request(prefix), result, pool, stream, mr);

  REQUIRE_FALSE(result.applied);
  CHECK(result.status == sc::scan_filter_status::refused);
  require_columns(out->view(), rows_where(every_row), kSelected.size(), stream);
}

TEST_CASE("an equality source past the delivered prefix is applied but not delivered",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_equality_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(
    ct, kSelected, equality_request({key_string(5)}), result, pool, stream, mr);

  REQUIRE(result.applied);
  auto const expected = rows_where([](cudf::size_type i) { return i % 50 == 5; });
  REQUIRE(result.survivor_count == static_cast<std::int64_t>(expected.v.size()));
  // The BOOL8 answer belongs to the dropped slot, so nothing delivered is BOOL8.
  require_columns(out->view(), expected, kOutputWidth, stream);
}

TEST_CASE("an applied decode builds no survivor map when only a dropped column would read it",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_equality_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  // Ten of the fifty keys keep 20% of the rows. Above the index-walk ceiling the delivered bitpack
  // columns walk the mask bits, which leaves the dropped BOOL8 answer as the map's only reader.
  REQUIRE(sc::fused_scan_policy{}.index_walk_max_selectivity < 0.2);
  std::vector<std::string> keys;
  for (cudf::size_type k = 0; k < 10; ++k) {
    keys.push_back(key_string(k));
  }
  sc::scan_filter_result result;
  auto out = simpatico::decompress_scan_filter(
    ct, kSelected, equality_request(std::move(keys)), result, pool, stream, mr);

  REQUIRE(result.applied);
  CHECK(result.row_indices.size() == 0);
  auto const expected = rows_where([](cudf::size_type i) { return i % 50 < 10; });
  REQUIRE(result.survivor_count == static_cast<std::int64_t>(expected.v.size()));
  require_columns(out->view(), expected, kOutputWidth, stream);
}

TEST_CASE("a delivered prefix covering every selected column changes nothing",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const ct                   = compress_range_source(stream);
  simpatico::stream_pool pool;
  REQUIRE(pool.init(4));

  sc::scan_filter_result unset_result;
  auto unset = simpatico::decompress_scan_filter(
    ct, kSelected, range_request(std::nullopt), unset_result, pool, stream, mr);
  sc::scan_filter_result full_result;
  auto full = simpatico::decompress_scan_filter(
    ct, kSelected, range_request(kSelected.size()), full_result, pool, stream, mr);

  REQUIRE(unset_result.applied);
  REQUIRE(full_result.applied);
  CHECK(full_result.survivor_count == unset_result.survivor_count);
  CHECK(full_result.routes == unset_result.routes);
  auto const expected = rows_where(in_filter_range);
  require_columns(unset->view(), expected, kSelected.size(), stream);
  require_columns(full->view(), expected, kSelected.size(), stream);
}

//===----------------------------------------------------------------------===//
// Engine: sirius::decompress_chunk
//===----------------------------------------------------------------------===//

TEST_CASE("a decode carrying the whole filter drops the trailing pure-filter column",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const per_stream           = GENERATE(false, true);
  CAPTURE(per_stream);
  decode_environment environment{stream, per_stream};
  auto const ct = compress_range_source(stream);

  auto const decoded = decompress_with(environment, ct, covered_request(kOutputWidth), stream);

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  CHECK(decoded.outcome.predicate_columns.empty());
  require_columns(decoded.table->view(), rows_where(in_filter_range), kOutputWidth, stream);
}

TEST_CASE("a decode with a join filter still drops the pure-filter column",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  // A join filter is not part of the scan's own filter, so the range alone decides coverage.
  auto const decoded = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              one_probe(0, key_set_probe(make_key_set(stream))),
                                              stream);

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  CHECK(decoded.outcome.predicate_columns.empty());
  // The join filter keeps v = i % 100 in its key set {0, 5, ..., 45}.
  auto const expected =
    rows_where([](cudf::size_type i) { return in_filter_range(i) && in_key_set(i % 100); });
  require_columns(decoded.table->view(), expected, kOutputWidth, stream);
}

TEST_CASE("a join filter past the delivered prefix is applied but not delivered",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  // The join filter tests the pure-filter column "f" while the selection is built; "f" is still
  // dropped from the delivered columns.
  auto const decoded = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              one_probe(2, key_set_probe(make_key_set(stream))),
                                              stream);

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  auto const expected = rows_where(
    [](cudf::size_type i) { return in_filter_range(i) && in_key_set(i % kFilterModulus); });
  require_columns(decoded.table->view(), expected, kOutputWidth, stream);
}

TEST_CASE("a join filter that declines leaves the range's survivors and the drop",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  auto const decoded = decompress_with_probes(
    environment, ct, covered_request(kOutputWidth), one_probe(0, declining_probe()), stream);

  // The declined join filter removed nothing, so every survivor is a row of the range.
  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  require_columns(decoded.table->view(), rows_where(in_filter_range), kOutputWidth, stream);
}

TEST_CASE("a decode whose only source is a join filter keeps every column",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  sirius::pushdown_request request;
  request.columns.resize(kSelected.size());
  request.output_prefix_width = kOutputWidth;
  SECTION("the request claims no coverage") { request.ranges_cover_whole_filter = false; }
  // Coverage needs a range the decode evaluates; a claim with none is not enough.
  SECTION("the request claims coverage with no range") { request.ranges_cover_whole_filter = true; }
  auto const decoded = decompress_with_probes(
    environment, ct, std::move(request), one_probe(0, key_set_probe(make_key_set(stream))), stream);

  CHECK_FALSE(decoded.outcome.row_filtered);
  CHECK_FALSE(decoded.outcome.filter_only_columns_dropped);
  auto const expected = rows_where([](cudf::size_type i) { return in_key_set(i % 100); });
  require_columns(decoded.table->view(), expected, kSelected.size(), stream);
}

TEST_CASE("a join filter does not complete a partly carried filter",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  auto const in_range_and_keys = [](cudf::size_type i) {
    return in_filter_range(i) && in_key_set(i % 100);
  };
  auto request = covered_request(kOutputWidth);
  SECTION("the ranges are not the scan's whole filter")
  {
    request.ranges_cover_whole_filter = false;
  }
  // A provably empty conjunct is dropped from the decode and left to the scan, which rejects
  // every row.
  SECTION("a conjunct is dropped") { request.columns[1].range = sirius::decode_range{5, 3}; }
  auto const decoded = decompress_with_probes(
    environment, ct, std::move(request), one_probe(0, key_set_probe(make_key_set(stream))), stream);

  CHECK_FALSE(decoded.outcome.row_filtered);
  CHECK_FALSE(decoded.outcome.filter_only_columns_dropped);
  require_columns(decoded.table->view(), rows_where(in_range_and_keys), kSelected.size(), stream);
}

TEST_CASE("a join filter beside a null-masked column applies and keeps the column's nulls",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_string_source(/*nullable=*/true, stream);

  auto const decoded = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              one_probe(0, key_set_probe(make_key_set(stream))),
                                              stream,
                                              {},
                                              {.measure = true, .complete = true});

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  CHECK(decoded.outcome.membership_keep.has_value());
  CHECK_FALSE(decoded.outcome.membership_skipped);
  require_columns(
    decoded.table->view(),
    string_rows_where([](cudf::size_type i) { return in_filter_range(i) && in_key_set(i % 100); },
                      /*nullable=*/true),
    kOutputWidth,
    stream);
}

namespace {

/// Like the range source, with "k" = i % 50 null on every seventh row.
simpatico::compressed_table compress_nullable_key_source(::cuda::stream_ref stream)
{
  auto table = make_source_table(
    stream, cudf::data_type{cudf::type_id::INT32}, std::optional<std::int32_t>{kFilterModulus});
  std::vector<cudf::bitmask_type> words(static_cast<std::size_t>(cudf::num_bitmask_words(kRows)),
                                        0);
  cudf::size_type nulls = 0;
  for (cudf::size_type i = 0; i < kRows; ++i) {
    if (null_in_nullable_source(i)) {
      ++nulls;
    } else {
      cudf::set_bit_unsafe(words.data(), i);
    }
  }
  auto mask = cudf::create_null_mask(kRows, cudf::mask_state::UNINITIALIZED, stream);
  REQUIRE(cudaMemcpyAsync(mask.data(),
                          words.data(),
                          words.size() * sizeof(cudf::bitmask_type),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  table->get_column(1).set_null_mask(std::move(mask), nulls);
  stream.sync();
  return simpatico::compress_with_plan(
    table->view(), kRangeSourcePlans, stream, cudf::get_current_device_resource_ref());
}

}  // namespace

TEST_CASE("a join filter on a nullable key applies its NULL policy while decoding",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_nullable_key_source(stream);
  REQUIRE(simpatico::column_null_count(ct, 1).value_or(0) > 0);

  // Ordinary equality drops a null key; a NULL-preserving key (IS NOT DISTINCT FROM) keeps it for
  // the join to decide. The value stored under a null is never probed.
  auto const preserve_nulls = GENERATE(false, true);
  CAPTURE(preserve_nulls);
  auto keys = make_key_set(stream);
  keys->set_preserve_nulls(preserve_nulls);
  auto const decoded = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              one_probe(1, key_set_probe(std::move(keys))),
                                              stream,
                                              {},
                                              {.measure = true, .complete = true});

  CHECK(decoded.outcome.row_filtered);
  CHECK_FALSE(decoded.outcome.membership_skipped);
  auto const keep = [&](cudf::size_type i) {
    if (!in_filter_range(i)) { return false; }
    return null_in_nullable_source(i) ? preserve_nulls : in_key_set(i % 50);
  };
  auto const expected = rows_where(keep);
  auto const out      = decoded.table->view();
  REQUIRE(out.num_columns() == static_cast<cudf::size_type>(kOutputWidth));
  CHECK(column_to_host(out.column(0), stream) == expected.v);
  REQUIRE(out.column(1).size() == static_cast<cudf::size_type>(expected.k.size()));
  std::vector<cudf::bitmask_type> words(
    static_cast<std::size_t>(cudf::num_bitmask_words(out.column(1).size())));
  if (out.column(1).nullable()) {
    REQUIRE(cudaMemcpy(words.data(),
                       out.column(1).null_mask(),
                       words.size() * sizeof(cudf::bitmask_type),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  auto const values              = column_to_host(out.column(1), stream);
  cudf::size_type expected_nulls = 0;
  std::size_t row                = 0;
  for (cudf::size_type i = 0; i < kRows; ++i) {
    if (!keep(i)) { continue; }
    bool const is_null = null_in_nullable_source(i);
    expected_nulls += is_null ? 1 : 0;
    bool const valid = !out.column(1).nullable() ||
                       cudf::bit_is_set(words.data(), static_cast<cudf::size_type>(row));
    CHECK(valid == !is_null);
    if (!is_null) { CHECK(values[row] == i % 50); }
    ++row;
  }
  CHECK(out.column(1).null_count() == expected_nulls);
  CHECK((expected_nulls > 0) == preserve_nulls);
}

TEST_CASE("a decode with a join filter and a visibility mask consumes both",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  // Keep every even row.
  static_assert(kRows % 32 == 0);
  sirius::decode_visibility_mask keep_even;
  keep_even.words     = std::make_shared<std::uint32_t[]>(kRows / 32, 0x55555555U);
  keep_even.row_count = kRows;
  auto const decoded  = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              one_probe(0, key_set_probe(make_key_set(stream))),
                                              stream,
                                              keep_even);

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.visibility_mask_applied);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  auto const expected = rows_where(
    [](cudf::size_type i) { return i % 2 == 0 && in_filter_range(i) && in_key_set(i % 100); });
  require_columns(decoded.table->view(), expected, kOutputWidth, stream);
}

TEST_CASE("membership source caps can change between decode requests",
          "[fused_scan_filter][delivery][optimization_settings]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);
  for (std::size_t const cap : {0, 1, 0}) {
    auto request                              = covered_request(kOutputWidth);
    request.fused_scan.max_membership_sources = cap;
    auto const decoded                        = decompress_with_probes(environment,
                                                ct,
                                                std::move(request),
                                                one_probe(0, key_set_probe(make_key_set(stream))),
                                                stream);
    REQUIRE(decoded.outcome.row_filtered);
    auto const expected = rows_where(
      [&](cudf::size_type i) { return in_filter_range(i) && (cap == 0 || in_key_set(i % 100)); });
    require_columns(decoded.table->view(), expected, kOutputWidth, stream);
  }
}

TEST_CASE("join filters past the decode's cap leave the drop in place",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  // Listed out of rank order: the decode sorts them strongest first and carries the first two.
  slot_probes probes(kSelected.size());
  probes[1].push_back(key_set_probe(make_key_set(stream, /*step=*/3), /*selectivity_rank=*/2));
  probes[0].push_back(key_set_probe(make_key_set(stream, /*step=*/5), /*selectivity_rank=*/0));
  probes[1].push_back(key_set_probe(make_key_set(stream, /*step=*/2), /*selectivity_rank=*/1));
  auto const decoded = decompress_with_probes(environment,
                                              ct,
                                              covered_request(kOutputWidth),
                                              std::move(probes),
                                              stream,
                                              {},
                                              {.measure = true, .complete = true});

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  CHECK_FALSE(decoded.outcome.membership_skipped);
  // The capped multiples-of-3 filter on "k" did not run.
  auto const expected = rows_where([](cudf::size_type i) {
    return in_filter_range(i) && in_key_set(i % 100) && in_key_set(i % 50, 2);
  });
  require_columns(decoded.table->view(), expected, kOutputWidth, stream);
  // Two of the three requested probes ran, so the measurement cannot describe the whole set.
  REQUIRE(decoded.outcome.membership_keep.has_value());
  CHECK(decoded.outcome.membership_keep->probes.size() == 2);
  CHECK(decoded.outcome.membership_keep->rows_after == expected.v.size());
  CHECK_FALSE(decoded.outcome.membership_keep->complete);
}

TEST_CASE("a measuring decode reports what its join filters kept",
          "[fused_scan_filter][delivery][membership_measurement]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);
  sirius::membership_measurement_request const measure{.measure = true, .complete = true};
  auto const count_rows = [](auto predicate) { return rows_where(predicate).v.size(); };
  using probe_keep      = sirius::pushdown_outcome::membership_keep_observation::probe_keep;
  auto const tagged     = [](sirius::membership_probe probe, std::size_t tag) {
    probe.tag = tag;
    return probe;
  };
  auto const require_probe =
    [](probe_keep const& probe, std::size_t tag, std::size_t rows_before, std::size_t rows_after) {
      CHECK(probe.tag == tag);
      CHECK(probe.rows_before == rows_before);
      CHECK(probe.rows_after == rows_after);
    };
  // "v" = i % 100 in the multiples of 5 below 50, and "k" = i % 50 even.
  auto const in_v_keys      = [](cudf::size_type i) { return in_key_set(i % 100); };
  auto const in_k_keys      = [](cudf::size_type i) { return in_key_set(i % 50, 2); };
  auto const v_and_k_probes = [&] {
    slot_probes probes(kSelected.size());
    probes[0].push_back(tagged(key_set_probe(make_key_set(stream)), 7));
    probes[1].push_back(tagged(key_set_probe(make_key_set(stream, /*step=*/2)), 9));
    return probes;
  };

  SECTION("a join filter that is the only source is evaluated on every row")
  {
    sirius::pushdown_request request;
    request.columns.resize(kSelected.size());
    auto const decoded =
      decompress_with_probes(environment,
                             ct,
                             std::move(request),
                             one_probe(0, tagged(key_set_probe(make_key_set(stream)), 3)),
                             stream,
                             {},
                             measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const& keep = *decoded.outcome.membership_keep;
    CHECK(keep.generation == 1);
    CHECK(keep.rows_before == static_cast<std::size_t>(kRows));
    CHECK(keep.rows_after == count_rows(in_v_keys));
    CHECK(keep.complete);
    REQUIRE(keep.probes.size() == 1);
    require_probe(keep.probes[0], 3, kRows, count_rows(in_v_keys));
    CHECK_FALSE(decoded.outcome.membership_skipped);
  }
  SECTION("concurrent join filters each report what they kept of the earlier ones' survivors")
  {
    sirius::pushdown_request request;
    request.fused_scan.max_membership_sources = 2;
    request.columns.resize(kSelected.size());
    auto const decoded = decompress_with_probes(
      environment, ct, std::move(request), v_and_k_probes(), stream, {}, measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const& keep = *decoded.outcome.membership_keep;
    auto const both  = count_rows([&](cudf::size_type i) { return in_v_keys(i) && in_k_keys(i); });
    CHECK(keep.rows_before == static_cast<std::size_t>(kRows));
    CHECK(keep.rows_after == both);
    // The set with fewer keys runs first.
    REQUIRE(keep.probes.size() == 2);
    require_probe(keep.probes[0], 7, kRows, count_rows(in_v_keys));
    require_probe(keep.probes[1], 9, count_rows(in_v_keys), both);
  }
  SECTION("a join filter after a range is evaluated on the range's survivors")
  {
    auto const decoded = decompress_with_probes(environment,
                                                ct,
                                                covered_request(kOutputWidth),
                                                one_probe(0, key_set_probe(make_key_set(stream))),
                                                stream,
                                                {},
                                                measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const kept =
      count_rows([&](cudf::size_type i) { return in_filter_range(i) && in_v_keys(i); });
    CHECK(decoded.outcome.membership_keep->rows_before == count_rows(in_filter_range));
    CHECK(decoded.outcome.membership_keep->rows_after == kept);
    CHECK(decoded.outcome.membership_keep->complete);
    REQUIRE(decoded.outcome.membership_keep->probes.size() == 1);
    require_probe(decoded.outcome.membership_keep->probes[0], 0, count_rows(in_filter_range), kept);
  }
  SECTION("cascaded join filters each report what they kept of the earlier sources' survivors")
  {
    auto const decoded = decompress_with_probes(
      environment, ct, covered_request(kOutputWidth), v_and_k_probes(), stream, {}, measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const& keep  = *decoded.outcome.membership_keep;
    auto const ranged = count_rows(in_filter_range);
    auto const first =
      count_rows([&](cudf::size_type i) { return in_filter_range(i) && in_v_keys(i); });
    auto const both = count_rows(
      [&](cudf::size_type i) { return in_filter_range(i) && in_v_keys(i) && in_k_keys(i); });
    CHECK(keep.rows_before == ranged);
    CHECK(keep.rows_after == both);
    REQUIRE(keep.probes.size() == 2);
    require_probe(keep.probes[0], 7, ranged, first);
    require_probe(keep.probes[1], 9, first, both);
  }
  SECTION("a join filter after a visibility mask is evaluated on the visible rows")
  {
    // Keep every even row.
    static_assert(kRows % 32 == 0);
    sirius::decode_visibility_mask keep_even;
    keep_even.words     = std::make_shared<std::uint32_t[]>(kRows / 32, 0x55555555U);
    keep_even.row_count = kRows;
    sirius::pushdown_request request;
    request.columns.resize(kSelected.size());
    auto const decoded = decompress_with_probes(environment,
                                                ct,
                                                std::move(request),
                                                one_probe(0, key_set_probe(make_key_set(stream))),
                                                stream,
                                                keep_even,
                                                measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const visible = count_rows([](cudf::size_type i) { return i % 2 == 0; });
    auto const kept    = count_rows([&](cudf::size_type i) { return i % 2 == 0 && in_v_keys(i); });
    CHECK(decoded.outcome.membership_keep->rows_before == visible);
    CHECK(decoded.outcome.membership_keep->rows_after == kept);
    REQUIRE(decoded.outcome.membership_keep->probes.size() == 1);
    require_probe(decoded.outcome.membership_keep->probes[0], 0, visible, kept);
  }
  SECTION("a join filter after an equality is evaluated on the equality's survivors")
  {
    auto const equality_ct = compress_equality_source(stream);
    sirius::pushdown_request request;
    request.columns.resize(kSelected.size());
    request.columns[2].equals_any = {key_string(5), key_string(10), key_string(15)};
    auto const in_equality        = [](cudf::size_type i) {
      auto const s = i % 50;
      return s == 5 || s == 10 || s == 15;
    };
    auto const decoded = decompress_with_probes(environment,
                                                equality_ct,
                                                std::move(request),
                                                one_probe(0, key_set_probe(make_key_set(stream))),
                                                stream,
                                                {},
                                                measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    auto const matching = count_rows(in_equality);
    auto const kept = count_rows([&](cudf::size_type i) { return in_equality(i) && in_v_keys(i); });
    CHECK(decoded.outcome.membership_keep->rows_before == matching);
    CHECK(decoded.outcome.membership_keep->rows_after == kept);
    REQUIRE(decoded.outcome.membership_keep->probes.size() == 1);
    require_probe(decoded.outcome.membership_keep->probes[0], 0, matching, kept);
  }
  SECTION("a declined join filter makes the measurement incomplete")
  {
    slot_probes probes(kSelected.size());
    probes[0].push_back(key_set_probe(make_key_set(stream)));
    probes[1].push_back(declining_probe());
    auto const decoded = decompress_with_probes(
      environment, ct, covered_request(kOutputWidth), std::move(probes), stream, {}, measure);
    REQUIRE(decoded.outcome.membership_keep.has_value());
    CHECK(decoded.outcome.membership_keep->rows_after ==
          count_rows([&](cudf::size_type i) { return in_filter_range(i) && in_v_keys(i); }));
    CHECK_FALSE(decoded.outcome.membership_keep->complete);
    CHECK(decoded.outcome.membership_keep->probes.size() == 1);
  }
  SECTION("a decode whose every join filter declined measures nothing")
  {
    auto const decoded = decompress_with_probes(environment,
                                                ct,
                                                covered_request(kOutputWidth),
                                                one_probe(0, declining_probe()),
                                                stream,
                                                {},
                                                measure);
    CHECK_FALSE(decoded.outcome.membership_keep.has_value());
    CHECK(decoded.outcome.membership_skipped);
  }
  SECTION("a decode that was not asked measures nothing")
  {
    auto const decoded = decompress_with_probes(environment,
                                                ct,
                                                covered_request(kOutputWidth),
                                                one_probe(0, key_set_probe(make_key_set(stream))),
                                                stream);
    CHECK_FALSE(decoded.outcome.membership_keep.has_value());
    CHECK_FALSE(decoded.outcome.membership_skipped);
  }
}

TEST_CASE("a decode carrying part of the filter keeps every column",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  auto request                      = covered_request(kOutputWidth);
  request.ranges_cover_whole_filter = false;
  auto const decoded                = decompress_with(environment, ct, std::move(request), stream);

  CHECK_FALSE(decoded.outcome.row_filtered);
  CHECK_FALSE(decoded.outcome.filter_only_columns_dropped);
  require_columns(decoded.table->view(), rows_where(in_filter_range), kSelected.size(), stream);
}

TEST_CASE("a decode without an output prefix keeps every column", "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_range_source(stream);

  auto const decoded = decompress_with(environment, ct, covered_request(std::nullopt), stream);

  CHECK(decoded.outcome.row_filtered);
  CHECK_FALSE(decoded.outcome.filter_only_columns_dropped);
  require_columns(decoded.table->view(), rows_where(in_filter_range), kSelected.size(), stream);
}

TEST_CASE("chunks with and without nulls deliver the same filtered prefix",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const mr       = environment.space.get_default_allocator();
  auto const clean    = compress_string_source(/*nullable=*/false, stream);
  auto const nullable = compress_string_source(/*nullable=*/true, stream);
  sirius::decompression_pushdown_scan const scan{covered_request(kOutputWidth)};

  auto const dropped = sirius::decompress_chunk(clean,
                                                kSelected,
                                                &scan,
                                                sirius::decode_visibility_mask{},
                                                environment.space,
                                                environment.tracking_scope,
                                                stream,
                                                mr);
  CHECK(dropped.outcome.row_filtered);
  CHECK(dropped.outcome.filter_only_columns_dropped);
  require_columns(dropped.table->view(),
                  string_rows_where(in_filter_range, /*nullable=*/false),
                  kOutputWidth,
                  stream);

  // The same request over a chunk whose "n" is null-masked filters the same rows and carries the
  // nulls of the rows it keeps.
  auto const kept = sirius::decompress_chunk(nullable,
                                             kSelected,
                                             &scan,
                                             sirius::decode_visibility_mask{},
                                             environment.space,
                                             environment.tracking_scope,
                                             stream,
                                             mr);
  CHECK(kept.outcome.row_filtered);
  CHECK(kept.outcome.filter_only_columns_dropped);
  require_columns(kept.table->view(),
                  string_rows_where(in_filter_range, /*nullable=*/true),
                  kOutputWidth,
                  stream);
}

TEST_CASE("an equality-only pure-filter column past the prefix is dropped with its answer",
          "[fused_scan_filter][delivery]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  decode_environment environment{stream};
  auto const ct = compress_equality_source(stream);

  // The range sits on output column "v"; "s" is read only by its equality.
  sirius::pushdown_request request;
  request.columns.resize(kSelected.size());
  request.columns[0].range          = sirius::decode_range{0, 49};
  request.columns[2].equals_any     = {key_string(5)};
  request.ranges_cover_whole_filter = true;
  request.output_prefix_width       = kOutputWidth;
  auto const decoded                = decompress_with(environment, ct, std::move(request), stream);

  CHECK(decoded.outcome.row_filtered);
  CHECK(decoded.outcome.filter_only_columns_dropped);
  CHECK(decoded.outcome.predicate_columns.empty());
  CHECK(decoded.outcome.predicates_enforced);
  auto const expected = rows_where([](cudf::size_type i) { return i % 100 <= 49 && i % 50 == 5; });
  require_columns(decoded.table->view(), expected, kOutputWidth, stream);
}
