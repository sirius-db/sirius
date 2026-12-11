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
 * @file test_dynamic_filter_probe.cpp
 * @brief Single-GPU probe-kernel semantics of the membership dynamic filters (IN-list,
 *        small IN-list, Bloom): heterogeneous integer probe carriers (no materialized cast),
 *        the optional prior keep-mask (dead rows skip the lookup), sentinel conservation, the
 *        refusal of non-integer probe types against integer sets, INT8/INT16 and unsigned keys,
 *        carrier-typed build sets, cross-carrier mask identity, nulls on both sides (null build
 *        keys are dropped, null probe rows are definite non-members, the mask is never nullable),
 *        DATE / TIMESTAMP keys (native and narrow-carrier DATE probes, same-unit-only timestamps,
 *        zone map as a containment oracle), fixed-point keys (DECIMAL32/64/128 at one scale,
 *        checked against the zone map that already lowers those types), and STRING keys probed
 *        through 64-bit XXHash_64 fingerprints (pinned against a host reference of the same hash).
 */

#include "cudf/column_data_buffer.hpp"
#include "operator/dynamic_filter_accumulation_test_utils.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/hashing.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <catch.hpp>
#include <helper/numeric_carrier_rule.hpp>
#include <helper/numeric_narrowing.hpp>
#include <op/dynamic_filter/dynamic_filter_key_domain.hpp>
#include <op/dynamic_filter/dynamic_filter_mask_ops.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using sirius::op::classify_membership_key;
using sirius::op::membership_build_fits_rep;
using sirius::op::membership_key_domain;
using sirius::op::membership_key_family;
using sirius::op::membership_key_rep;
using sirius::op::membership_key_supported;
using sirius::op::membership_probe_compatible;
using sirius::op::sirius_dynamic_bloom_filter;
using sirius::op::sirius_dynamic_in_list_filter;
using sirius::op::sirius_dynamic_small_in_list_filter;
using sirius::op::sirius_dynamic_zone_map_filter;

namespace {

constexpr int kDevice = 0;  // build == probe device: the source replica answers directly

template <typename T>
std::unique_ptr<cudf::column> make_values(std::vector<T> const& values,
                                          cudf::data_type type,
                                          ::cuda::stream_ref stream)
{
  auto col       = cudf::make_numeric_column(type,
                                       static_cast<cudf::size_type>(values.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       cudf::get_current_device_resource_ref());
  auto const err = cudaMemcpyAsync(col->mutable_view().data<T>(),
                                   values.data(),
                                   values.size() * sizeof(T),
                                   cudaMemcpyHostToDevice,
                                   stream.get());
  REQUIRE(err == cudaSuccess);
  stream.sync();  // callers pass temporaries; these tests do not benchmark ingestion
  return col;
}

std::unique_ptr<cudf::column> make_int32(std::vector<std::int32_t> const& v,
                                         ::cuda::stream_ref stream)
{
  return make_values(v, cudf::data_type{cudf::type_id::INT32}, stream);
}

std::unique_ptr<cudf::column> make_int64(std::vector<std::int64_t> const& v,
                                         ::cuda::stream_ref stream)
{
  return make_values(v, cudf::data_type{cudf::type_id::INT64}, stream);
}

std::vector<std::uint8_t> mask_to_host(cudf::column_view const& mask, ::cuda::stream_ref stream)
{
  REQUIRE(mask.type().id() == cudf::type_id::BOOL8);
  std::vector<std::uint8_t> host(static_cast<std::size_t>(mask.size()));
  auto const err = cudaMemcpyAsync(host.data(),
                                   mask.data<bool>(),
                                   host.size() * sizeof(bool),
                                   cudaMemcpyDeviceToHost,
                                   stream.get());
  REQUIRE(err == cudaSuccess);
  stream.sync();
  return host;
}

/// Upload a packed 1-bit/row keep-mask (bit row%32 of word row/32, 1 = keep) built from @p keep.
rmm::device_buffer upload_prior_mask(std::vector<bool> const& keep, ::cuda::stream_ref stream)
{
  std::vector<std::uint32_t> words((keep.size() + 31) / 32, 0U);
  for (std::size_t row = 0; row < keep.size(); ++row) {
    if (keep[row]) { words[row / 32] |= (1U << (row % 32)); }
  }
  rmm::device_buffer out{words.data(), words.size() * sizeof(std::uint32_t), stream};
  stream.sync();
  return out;
}

/// Attach a validity mask to @p col: row i is valid iff valid[i]. cudf's bitmask has the same
/// packed word layout as the prior keep-mask, but its buffer must be padded to
/// bitmask_allocation_size_bytes, so the words are copied into a mask-sized allocation.
void attach_validity(cudf::column& col, std::vector<bool> const& valid, ::cuda::stream_ref stream)
{
  REQUIRE(valid.size() == static_cast<std::size_t>(col.size()));
  auto const null_count =
    static_cast<cudf::size_type>(std::count(valid.begin(), valid.end(), false));
  auto const words = upload_prior_mask(valid, stream);
  auto mask        = cudf::create_null_mask(col.size(), cudf::mask_state::UNINITIALIZED, stream);
  // create_null_mask allocates bytes for the rows, while typed buffer sizes count words.
  REQUIRE(cudf::bitmask_allocation_size_bytes(col.size()) >= words.size());
  REQUIRE(cudaMemcpyAsync(
            mask.data(), words.data(), words.size(), cudaMemcpyDeviceToDevice, stream.get()) ==
          cudaSuccess);
  stream.sync();
  col.set_null_mask(std::move(mask), null_count);
}

}  // namespace

//===----------------------------------------------------------------------===//
// Heterogeneous probe carriers (the killed probe-key cast)
//===----------------------------------------------------------------------===//

TEST_CASE("IN-list over INT64 keys probes an INT32 carrier without a cast",
          "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto keys = make_int64({10, 20, 30, 40}, stream);
  sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
  REQUIRE(filter.has_persistent_set());

  auto probe = make_int32({10, 15, 20, -3, 40}, stream);
  auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
  REQUIRE(mask != nullptr);
  auto const host = mask_to_host(mask->view(), stream);
  CHECK(host == std::vector<std::uint8_t>{1, 0, 1, 0, 1});
}

TEST_CASE("IN-list over INT32 keys drops out-of-range INT64 probe values",
          "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto keys = make_int32({1, 2, 3}, stream);
  sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};

  auto probe = make_int64({1, 5'000'000'000LL, 3, -5'000'000'000LL}, stream);
  auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
  REQUIRE(mask != nullptr);
  auto const host = mask_to_host(mask->view(), stream);
  CHECK(host == std::vector<std::uint8_t>{1, 0, 1, 0});
}

TEST_CASE("IN-list sentinel semantics under heterogeneous probes", "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  SECTION("an INT64 probe equal to the INT32 set's empty sentinel is kept conservatively")
  {
    auto keys = make_int32({7}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto probe = make_int64(
      {static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()), 7, 8}, stream);
    auto mask = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 1, 0});  // sentinel keep stays conservative
  }

  SECTION("an INT32 probe against an INT64 set is exact: no widened value hits the sentinel")
  {
    auto keys = make_int64({7}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto probe = make_int32({std::numeric_limits<std::int32_t>::min(), 7}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{0, 1});  // INT32_MIN widened != INT64 sentinel
  }

  SECTION("the homogeneous sentinel keep is unchanged")
  {
    auto keys = make_int64({5}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto probe = make_int64({std::numeric_limits<std::int64_t>::min(), 5, 6}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 1, 0});
  }
}

TEST_CASE("small IN-list probes heterogeneous integer carriers", "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  SECTION("INT64 needles, INT32 probe")
  {
    auto keys = make_int64({7, 1'000'000'000'000LL}, stream);
    sirius_dynamic_small_in_list_filter filter{keys->view(), stream, mr};
    auto probe = make_int32({7, -7, 0}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 0, 0});
  }

  SECTION("INT32 needles, INT64 probe with out-of-range values")
  {
    auto keys = make_int32({5, 6}, stream);
    sirius_dynamic_small_in_list_filter filter{keys->view(), stream, mr};
    auto probe = make_int64({5, 6'000'000'000LL, 6}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 0, 1});
  }
}

TEST_CASE("Bloom filter has no false negatives across probe carriers", "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  SECTION("INT64 build keys, INT32 probe")
  {
    auto keys = make_int64({100, 200, 300, 9'000'000'000LL}, stream);
    sirius_dynamic_bloom_filter filter{keys->view(), stream, mr};
    auto probe = make_int32({100, 200, 300}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 1, 1});  // every inserted key must test positive
  }

  SECTION("INT32 build keys, INT64 probe")
  {
    auto keys = make_int32({100, 200, 300}, stream);
    sirius_dynamic_bloom_filter filter{keys->view(), stream, mr};
    auto probe = make_int64({100, 300}, stream);
    auto mask  = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host == std::vector<std::uint8_t>{1, 1});
  }
}

TEST_CASE("Bloom filters of the same capacity merge into one holding both key sets",
          "[dynamic_filter][probe]")
{
  // Distributed execution: each worker builds from its share of the keys, and every worker ORs all.
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  std::vector<std::int64_t> mine(1000);
  std::vector<std::int64_t> theirs(1000);
  for (std::size_t i = 0; i < mine.size(); ++i) {
    mine[i]   = static_cast<std::int64_t>(i) * 2;      // even keys
    theirs[i] = static_cast<std::int64_t>(i) * 2 + 1;  // odd keys
  }
  auto const mine_keys   = make_int64(mine, stream);
  auto const theirs_keys = make_int64(theirs, stream);
  // Sized for 4096 keys whatever each one holds, so their storage lines up.
  sirius_dynamic_bloom_filter merged{mine_keys->view(), 4096, stream, mr};
  sirius_dynamic_bloom_filter other{theirs_keys->view(), 4096, stream, mr};
  REQUIRE(merged.storage_bytes() == other.storage_bytes());

  merged.merge_from(other.storage(), other.storage_bytes(), stream);
  auto both = mine;
  both.insert(both.end(), theirs.begin(), theirs.end());
  auto const probe = make_int64(both, stream);
  auto const mask  = merged.compute_mask(probe->view(), kDevice, stream, mr);
  REQUIRE(mask != nullptr);
  auto const host = mask_to_host(mask->view(), stream);
  CHECK(std::all_of(host.begin(), host.end(), [](std::uint8_t keep) { return keep == 1; }));

  // Unmerged, the odd keys are mostly absent: the merge is what added them.
  auto const before = sirius_dynamic_bloom_filter{mine_keys->view(), 4096, stream, mr}.compute_mask(
    theirs_keys->view(), kDevice, stream, mr);
  REQUIRE(before != nullptr);
  auto const absent   = mask_to_host(before->view(), stream);
  auto const positive = std::count(absent.begin(), absent.end(), std::uint8_t{1});
  CHECK(positive < 100);

  sirius_dynamic_bloom_filter smaller{theirs_keys->view(), 64, stream, mr};
  CHECK_THROWS_AS(merged.merge_from(smaller.storage(), smaller.storage_bytes(), stream),
                  std::invalid_argument);
}

TEST_CASE("a Bloom filter folded to a smaller size keeps its keys and its selectivity estimate",
          "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  std::vector<std::int64_t> keys(1000);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = static_cast<std::int64_t>(i) * 2;
  }
  auto const key_column = make_int64(keys, stream);
  // 4096 keys are 256 blocks; a quarter of that still gives the 1000 keys 16 bits each.
  sirius_dynamic_bloom_filter filter{key_column->view(), 4096, stream, mr};
  filter.set_estimated_selectivity(0.25);
  auto const folded = filter.folded_to(filter.storage_bytes() / 4, stream, mr);
  REQUIRE(folded != nullptr);
  CHECK(folded->storage_bytes() == filter.storage_bytes() / 4);
  CHECK(folded->estimated_selectivity() == filter.estimated_selectivity());

  auto const present = folded->compute_mask(key_column->view(), kDevice, stream, mr);
  REQUIRE(present != nullptr);
  auto const kept = mask_to_host(present->view(), stream);
  CHECK(std::all_of(kept.begin(), kept.end(), [](std::uint8_t keep) { return keep == 1; }));

  // Keys the filter does not hold stay mostly absent: the fold did not fill it.
  std::vector<std::int64_t> missing(1000);
  for (std::size_t i = 0; i < missing.size(); ++i) {
    missing[i] = 1'000'001 + static_cast<std::int64_t>(i) * 2;
  }
  auto const missing_column = make_int64(missing, stream);
  auto const absent         = folded->compute_mask(missing_column->view(), kDevice, stream, mr);
  REQUIRE(absent != nullptr);
  auto const passed = mask_to_host(absent->view(), stream);
  CHECK(std::count(passed.begin(), passed.end(), std::uint8_t{1}) < 100);

  // The size is not a whole multiple of three quarters of it.
  CHECK_THROWS_AS(filter.folded_to(filter.storage_bytes() / 4 * 3, stream, mr),
                  std::invalid_argument);
}

TEST_CASE("a Bloom filter built from no keys takes another size, then another filter's keys",
          "[dynamic_filter][probe]")
{
  // Distributed execution: a worker with an empty build takes the size the others merge at.
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  std::vector<std::int64_t> keys(1000);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = static_cast<std::int64_t>(i) * 2;
  }
  auto const key_column = make_int64(keys, stream);
  auto const no_keys    = make_int64({}, stream);
  sirius_dynamic_bloom_filter const theirs{key_column->view(), 4096, stream, mr};
  sirius_dynamic_bloom_filter const mine{no_keys->view(), 64, stream, mr};
  CHECK(theirs.built_from_keys());
  CHECK_FALSE(mine.built_from_keys());
  REQUIRE(mine.storage_bytes() < theirs.storage_bytes());

  auto const merged = mine.empty_of(theirs.storage_bytes(), stream, mr);
  REQUIRE(merged != nullptr);
  CHECK(merged->storage_bytes() == theirs.storage_bytes());
  CHECK_FALSE(merged->built_from_keys());
  merged->merge_from(theirs.storage(), theirs.storage_bytes(), stream);
  auto const present = merged->compute_mask(key_column->view(), kDevice, stream, mr);
  REQUIRE(present != nullptr);
  auto const kept = mask_to_host(present->view(), stream);
  CHECK(std::all_of(kept.begin(), kept.end(), [](std::uint8_t keep) { return keep == 1; }));

  // A filter is a whole number of blocks.
  CHECK_THROWS_AS(mine.empty_of(theirs.storage_bytes() + 4, stream, mr), std::invalid_argument);
}

TEST_CASE("Bloom filters of one requested capacity line up whatever their local key counts",
          "[dynamic_filter][probe]")
{
  // One worker's share of the build can be far smaller than another's.
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  constexpr std::size_t capacity  = 4096;
  auto const capacity_bytes       = sirius_dynamic_bloom_filter::estimated_bytes(capacity);
  // Else a filter sized for its local key count would pass as well.
  REQUIRE(sirius_dynamic_bloom_filter::estimated_bytes(1000) != capacity_bytes);
  REQUIRE(sirius_dynamic_bloom_filter::estimated_bytes(10) != capacity_bytes);

  std::vector<std::int64_t> many(1000);
  for (std::size_t i = 0; i < many.size(); ++i) {
    many[i] = static_cast<std::int64_t>(i) * 2;
  }
  std::vector<std::int64_t> const few{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
  auto const many_keys = make_int64(many, stream);
  auto const few_keys  = make_int64(few, stream);
  sirius_dynamic_bloom_filter merged{many_keys->view(), capacity, stream, mr};
  sirius_dynamic_bloom_filter other{few_keys->view(), capacity, stream, mr};
  REQUIRE(merged.storage_bytes() == capacity_bytes);
  REQUIRE(other.storage_bytes() == capacity_bytes);

  merged.merge_from(other.storage(), other.storage_bytes(), stream);
  auto both = many;
  both.insert(both.end(), few.begin(), few.end());
  auto const present      = make_int64(both, stream);
  auto const present_mask = merged.compute_mask(present->view(), kDevice, stream, mr);
  REQUIRE(present_mask != nullptr);
  auto const kept = mask_to_host(present_mask->view(), stream);
  CHECK(std::all_of(kept.begin(), kept.end(), [](std::uint8_t keep) { return keep == 1; }));

  // Keys neither filter holds are mostly absent.
  std::vector<std::int64_t> missing(1000);
  for (std::size_t i = 0; i < missing.size(); ++i) {
    missing[i] = 1'000'001 + static_cast<std::int64_t>(i) * 2;
  }
  auto const absent      = make_int64(missing, stream);
  auto const absent_mask = merged.compute_mask(absent->view(), kDevice, stream, mr);
  REQUIRE(absent_mask != nullptr);
  auto const false_positives = mask_to_host(absent_mask->view(), stream);
  CHECK(std::count(false_positives.begin(), false_positives.end(), std::uint8_t{1}) < 50);
}

// A decimal probe against an *integer* set is a semantic mismatch even though its unscaled
// storage is an int64: the family boundary, not the width, decides. Decimal sets accept decimal
// probes below ("Decimal keys").
TEST_CASE("integer-keyed membership filters refuse non-integer probe carriers",
          "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const n                    = cudf::size_type{4};

  auto keys = make_int64({1, 2, 3}, stream);
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};

  auto const decimal = cudf::make_fixed_point_column(
    cudf::data_type{cudf::type_id::DECIMAL64, -2}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  auto const date = cudf::make_timestamp_column(
    cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  auto const fp = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT64}, n, cudf::mask_state::UNALLOCATED, stream, mr);

  // An unsigned carrier is a semantic mismatch for a signed set too: the planner's casts make a
  // signed<->unsigned key pair unreachable, so it declines rather than reinterpreting bits.
  auto const unsigned_probe = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::UINT32}, n, cudf::mask_state::UNALLOCATED, stream, mr);

  for (auto const* probe : {&decimal, &date, &fp, &unsigned_probe}) {
    CHECK(in_list.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(small_list.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(bloom.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
  }
}

//===----------------------------------------------------------------------===//
// Prior keep-mask (mask-aware probing)
//===----------------------------------------------------------------------===//

TEST_CASE("prior keep-mask gates the membership probes", "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // > 32 rows so the packed-word indexing crosses word boundaries. Membership = even values;
  // prior mask keeps rows divisible by 3.
  constexpr std::size_t n = 70;
  std::vector<std::int64_t> key_values;
  std::vector<std::int32_t> probe_values(n);
  std::vector<bool> keep(n);
  std::vector<std::uint8_t> expected_unmasked(n);
  std::vector<std::uint8_t> expected_masked(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (i % 2 == 0) { key_values.push_back(static_cast<std::int64_t>(i)); }
    probe_values[i]      = static_cast<std::int32_t>(i);
    keep[i]              = (i % 3 == 0);
    expected_unmasked[i] = (i % 2 == 0) ? 1 : 0;
    expected_masked[i]   = (i % 2 == 0 && i % 3 == 0) ? 1 : 0;
  }
  auto keys               = make_int64(key_values, stream);
  auto probe              = make_int32(probe_values, stream);
  auto prior              = upload_prior_mask(keep, stream);
  auto const* prior_words = static_cast<std::uint32_t const*>(prior.data());

  auto all_dead = upload_prior_mask(std::vector<bool>(n, false), stream);
  auto all_live = upload_prior_mask(std::vector<bool>(n, true), stream);

  SECTION("IN-list")
  {
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};

    auto masked = filter.compute_mask(probe->view(), prior_words, kDevice, stream, mr);
    REQUIRE(masked != nullptr);
    CHECK(mask_to_host(masked->view(), stream) == expected_masked);

    auto dead = filter.compute_mask(
      probe->view(), static_cast<std::uint32_t const*>(all_dead.data()), kDevice, stream, mr);
    REQUIRE(dead != nullptr);
    CHECK(mask_to_host(dead->view(), stream) == std::vector<std::uint8_t>(n, 0));

    auto live = filter.compute_mask(
      probe->view(), static_cast<std::uint32_t const*>(all_live.data()), kDevice, stream, mr);
    REQUIRE(live != nullptr);
    CHECK(mask_to_host(live->view(), stream) == expected_unmasked);

    auto unmasked = filter.compute_mask(probe->view(), nullptr, kDevice, stream, mr);
    REQUIRE(unmasked != nullptr);
    CHECK(mask_to_host(unmasked->view(), stream) == expected_unmasked);
  }

  SECTION("small IN-list")
  {
    // Needles capped at k_max_keys: membership = {0, 6, 12} over the same probe.
    auto small_keys = make_int64({0, 6, 12}, stream);
    sirius_dynamic_small_in_list_filter filter{small_keys->view(), stream, mr};
    std::vector<std::uint8_t> expected(n, 0);
    for (auto const v : {0, 6, 12}) {
      expected[static_cast<std::size_t>(v)] = keep[static_cast<std::size_t>(v)] ? 1 : 0;
    }

    auto masked = filter.compute_mask(probe->view(), prior_words, kDevice, stream, mr);
    REQUIRE(masked != nullptr);
    CHECK(mask_to_host(masked->view(), stream) == expected);

    auto dead = filter.compute_mask(
      probe->view(), static_cast<std::uint32_t const*>(all_dead.data()), kDevice, stream, mr);
    REQUIRE(dead != nullptr);
    CHECK(mask_to_host(dead->view(), stream) == std::vector<std::uint8_t>(n, 0));
  }

  SECTION("Bloom")
  {
    sirius_dynamic_bloom_filter filter{keys->view(), stream, mr};

    auto masked = filter.compute_mask(probe->view(), prior_words, kDevice, stream, mr);
    REQUIRE(masked != nullptr);
    auto const host = mask_to_host(masked->view(), stream);
    for (std::size_t i = 0; i < n; ++i) {
      if (!keep[i]) {
        CHECK(host[i] == 0);  // dead rows never pass, whatever the filter says
      } else if (i % 2 == 0) {
        CHECK(host[i] == 1);  // live in-set rows must pass (no false negatives)
      }
    }

    auto dead = filter.compute_mask(
      probe->view(), static_cast<std::uint32_t const*>(all_dead.data()), kDevice, stream, mr);
    REQUIRE(dead != nullptr);
    CHECK(mask_to_host(dead->view(), stream) == std::vector<std::uint8_t>(n, 0));
  }
}

// For ordinary equality, a null probe key can never match a build key, so the probe writes
// `false` for it in-kernel and the
// mask carries no null mask of its own -- the filtered decode requires a non-nullable BOOL8.
TEST_CASE("prior-masked probe writes null probe rows as false and returns a non-nullable mask",
          "[dynamic_filter][probe]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto keys = make_int64({1, 2, 3, 4}, stream);
  sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};

  auto probe = make_int32({1, 2, 9, 4}, stream);
  attach_validity(*probe, {true, false, true, true}, stream);  // row 1 (value 2, in set) is null

  auto prior = upload_prior_mask({true, true, true, false}, stream);
  auto mask  = filter.compute_mask(
    probe->view(), static_cast<std::uint32_t const*>(prior.data()), kDevice, stream, mr);
  REQUIRE(mask != nullptr);
  CHECK_FALSE(mask->nullable());
  CHECK(mask->null_count() == 0);
  CHECK(mask_to_host(mask->view(), stream) == std::vector<std::uint8_t>{1, 0, 0, 0});
}

//===----------------------------------------------------------------------===//
// Key reps, carriers, and cross-carrier mask identity
//===----------------------------------------------------------------------===//

namespace {

template <typename T>
std::unique_ptr<cudf::column> make_typed(std::vector<std::int64_t> const& values,
                                         ::cuda::stream_ref stream)
{
  std::vector<T> typed;
  typed.reserve(values.size());
  for (auto const v : values) {
    typed.push_back(static_cast<T>(v));
  }
  return make_values(typed, cudf::data_type{cudf::type_to_id<T>()}, stream);
}

template <typename T>
std::unique_ptr<cudf::column> make_unsigned(std::vector<std::uint64_t> const& values,
                                            ::cuda::stream_ref stream)
{
  std::vector<T> typed;
  typed.reserve(values.size());
  for (auto const v : values) {
    typed.push_back(static_cast<T>(v));
  }
  return make_values(typed, cudf::data_type{cudf::type_to_id<T>()}, stream);
}

/// Calls fn(T{}) for each signed integer carrier.
template <class Fn>
void for_each_signed_carrier(Fn&& fn)
{
  fn(std::int8_t{});
  fn(std::int16_t{});
  fn(std::int32_t{});
  fn(std::int64_t{});
}

/// Calls fn(T{}) for each unsigned integer carrier.
template <class Fn>
void for_each_unsigned_carrier(Fn&& fn)
{
  fn(std::uint8_t{});
  fn(std::uint16_t{});
  fn(std::uint32_t{});
  fn(std::uint64_t{});
}

std::vector<std::uint8_t> and_with(std::vector<std::uint8_t> mask, std::vector<bool> const& keep)
{
  for (std::size_t i = 0; i < mask.size(); ++i) {
    mask[i] = (mask[i] != 0 && keep[i]) ? 1 : 0;
  }
  return mask;
}

template <class Filter>
std::vector<std::uint8_t> probe_mask(Filter const& filter,
                                     cudf::column_view const& probe,
                                     std::uint32_t const* prior_words,
                                     ::cuda::stream_ref stream)
{
  auto mask = filter.compute_mask(
    probe, prior_words, kDevice, stream, cudf::get_current_device_resource_ref());
  REQUIRE(mask != nullptr);
  REQUIRE(mask->null_count() == 0);
  return mask_to_host(mask->view(), stream);
}

}  // namespace

TEST_CASE("membership key domain classifies integer types onto four reps",
          "[dynamic_filter][key_domain]")
{
  using id          = cudf::type_id;
  auto const expect = [](id t, membership_key_rep rep, membership_key_family family) {
    auto const domain = classify_membership_key(cudf::data_type{t});
    REQUIRE(domain.has_value());
    CHECK(domain->rep == rep);
    CHECK(domain->family == family);
    CHECK(domain->native == cudf::data_type{t});
    CHECK(membership_key_supported(cudf::data_type{t}));
  };
  expect(id::INT8, membership_key_rep::i32, membership_key_family::signed_int);
  expect(id::INT16, membership_key_rep::i32, membership_key_family::signed_int);
  expect(id::INT32, membership_key_rep::i32, membership_key_family::signed_int);
  expect(id::INT64, membership_key_rep::i64, membership_key_family::signed_int);
  expect(id::UINT8, membership_key_rep::u32, membership_key_family::unsigned_int);
  expect(id::UINT16, membership_key_rep::u32, membership_key_family::unsigned_int);
  expect(id::UINT32, membership_key_rep::u32, membership_key_family::unsigned_int);
  expect(id::UINT64, membership_key_rep::u64, membership_key_family::unsigned_int);
  // Temporal keys ride their integer storage: int32 epoch days, int64 ticks.
  expect(id::TIMESTAMP_DAYS, membership_key_rep::i32, membership_key_family::date_days);
  for (auto const t : {id::TIMESTAMP_SECONDS,
                       id::TIMESTAMP_MILLISECONDS,
                       id::TIMESTAMP_MICROSECONDS,
                       id::TIMESTAMP_NANOSECONDS}) {
    expect(t, membership_key_rep::i64, membership_key_family::timestamp);
  }
  // Strings ride the u64 rep as fingerprints.
  expect(id::STRING, membership_key_rep::u64, membership_key_family::string_hash);

  for (auto const t : {id::EMPTY,
                       id::BOOL8,
                       id::FLOAT32,
                       id::FLOAT64,
                       id::DURATION_DAYS,
                       id::DURATION_SECONDS,
                       id::DURATION_MICROSECONDS,
                       id::DICTIONARY32,
                       id::LIST,
                       id::STRUCT}) {
    CHECK_FALSE(classify_membership_key(cudf::data_type{t}).has_value());
    CHECK_FALSE(membership_key_supported(cudf::data_type{t}));
  }

  // The host mirror of the probe dispatch: same-signedness integer carriers only, and a
  // materialized STRING column only for the string family.
  auto const signed_domain   = *classify_membership_key(cudf::data_type{id::INT64});
  auto const unsigned_domain = *classify_membership_key(cudf::data_type{id::UINT32});
  auto const string_domain   = *classify_membership_key(cudf::data_type{id::STRING});
  for (auto const t : {id::INT8, id::INT16, id::INT32, id::INT64}) {
    CHECK(membership_probe_compatible(signed_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(unsigned_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(string_domain, cudf::data_type{t}));
  }
  for (auto const t : {id::UINT8, id::UINT16, id::UINT32, id::UINT64}) {
    CHECK(membership_probe_compatible(unsigned_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(signed_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(string_domain, cudf::data_type{t}));
  }
  for (auto const t : {id::FLOAT64,
                       id::TIMESTAMP_DAYS,
                       id::TIMESTAMP_MICROSECONDS,
                       id::DECIMAL64,
                       id::STRING,
                       id::BOOL8}) {
    CHECK_FALSE(membership_probe_compatible(signed_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(unsigned_domain, cudf::data_type{t}));
  }
  CHECK(membership_probe_compatible(string_domain, cudf::data_type{id::STRING}));
  // The u64 rep is shared with UINT64 keys, but the families never cross: a UINT64 probe is not
  // a fingerprint and a dictionary-encoded carrier is not a string the kernel can hash.
  for (auto const t : {id::UINT64, id::DICTIONARY32, id::INT64, id::FLOAT64}) {
    CHECK_FALSE(membership_probe_compatible(string_domain, cudf::data_type{t}));
  }

  // A DATE key takes its native type or the storage carriers a pinned chunk narrows it to; a
  // sub-day timestamp key takes exactly its own unit. Neither takes the other, INT64, or the
  // unsigned carriers.
  auto const date_domain = *classify_membership_key(cudf::data_type{id::TIMESTAMP_DAYS});
  auto const us_domain   = *classify_membership_key(cudf::data_type{id::TIMESTAMP_MICROSECONDS});
  for (auto const t : {id::TIMESTAMP_DAYS, id::INT8, id::INT16, id::INT32}) {
    CHECK(membership_probe_compatible(date_domain, cudf::data_type{t}));
    CHECK_FALSE(membership_probe_compatible(us_domain, cudf::data_type{t}));
  }
  for (auto const t : {id::INT64,
                       id::UINT8,
                       id::UINT32,
                       id::TIMESTAMP_SECONDS,
                       id::TIMESTAMP_MILLISECONDS,
                       id::TIMESTAMP_MICROSECONDS,
                       id::TIMESTAMP_NANOSECONDS,
                       id::DURATION_DAYS,
                       id::FLOAT64,
                       id::STRING}) {
    CHECK_FALSE(membership_probe_compatible(date_domain, cudf::data_type{t}));
  }
  CHECK(membership_probe_compatible(us_domain, cudf::data_type{id::TIMESTAMP_MICROSECONDS}));
  for (auto const t : {id::INT64,
                       id::UINT64,
                       id::TIMESTAMP_SECONDS,
                       id::TIMESTAMP_MILLISECONDS,
                       id::TIMESTAMP_NANOSECONDS,
                       id::DURATION_MICROSECONDS,
                       id::FLOAT64}) {
    CHECK_FALSE(membership_probe_compatible(us_domain, cudf::data_type{t}));
  }

  // The device reads every temporal type through its integer storage (the shared rule in
  // helper/numeric_carrier_rule.hpp; the narrowing helper applies it to DATE only).
  CHECK(sirius::integer_storage_type(cudf::data_type{id::TIMESTAMP_DAYS}) ==
        cudf::data_type{id::INT32});
  for (auto const t : {id::TIMESTAMP_SECONDS,
                       id::TIMESTAMP_MILLISECONDS,
                       id::TIMESTAMP_MICROSECONDS,
                       id::TIMESTAMP_NANOSECONDS}) {
    CHECK(sirius::integer_storage_type(cudf::data_type{t}) == cudf::data_type{id::INT64});
    CHECK(sirius::narrowing_rep_type(cudf::data_type{t}) == cudf::data_type{t});
  }
  CHECK(sirius::integer_storage_type(cudf::data_type{id::INT16}) == cudf::data_type{id::INT16});
  CHECK(sirius::narrowing_rep_type(cudf::data_type{id::TIMESTAMP_DAYS}) ==
        sirius::integer_storage_type(cudf::data_type{id::TIMESTAMP_DAYS}));

  // The publisher's carrier rule: a carrier in the recorded type's family builds at the carrier,
  // one outside it (a DATE stored as INT16) is restored first.
  CHECK(sirius::op::membership_same_family(cudf::data_type{id::INT64}, cudf::data_type{id::INT16}));
  CHECK(
    sirius::op::membership_same_family(cudf::data_type{id::UINT64}, cudf::data_type{id::UINT8}));
  CHECK_FALSE(sirius::op::membership_same_family(cudf::data_type{id::TIMESTAMP_DAYS},
                                                 cudf::data_type{id::INT16}));
  CHECK_FALSE(
    sirius::op::membership_same_family(cudf::data_type{id::INT64}, cudf::data_type{id::UINT16}));
  CHECK_FALSE(
    sirius::op::membership_same_family(cudf::data_type{id::INT64}, cudf::data_type{id::FLOAT64}));

  // The three filters' type gates are the same predicate.
  for (auto const t : {id::INT8,
                       id::INT64,
                       id::UINT16,
                       id::UINT64,
                       id::TIMESTAMP_DAYS,
                       id::TIMESTAMP_NANOSECONDS,
                       id::FLOAT64,
                       id::STRING}) {
    CHECK(sirius_dynamic_bloom_filter::supports(cudf::data_type{t}) ==
          membership_key_supported(cudf::data_type{t}));
  }
}

TEST_CASE("membership key domain classifies decimal types by width and keeps their scale",
          "[dynamic_filter][key_domain]")
{
  using id            = cudf::type_id;
  auto const dec      = [](id t, std::int32_t scale) { return cudf::data_type{t, scale}; };
  auto const classify = [&](id t, std::int32_t scale, membership_key_rep rep) {
    auto const domain = classify_membership_key(dec(t, scale));
    REQUIRE(domain.has_value());
    CHECK(domain->rep == rep);
    CHECK(domain->family == membership_key_family::decimal);
    CHECK(domain->native == dec(t, scale));
    CHECK(domain->scale == scale);
    CHECK(membership_key_supported(dec(t, scale)));
    CHECK(sirius_dynamic_bloom_filter::supports(dec(t, scale)));
    return *domain;
  };
  classify(id::DECIMAL32, -2, membership_key_rep::i32);
  auto const dec64 = classify(id::DECIMAL64, -2, membership_key_rep::i64);
  // DECIMAL128 has no 16-byte rep; it classifies onto int64 provisionally (see fits_rep below).
  classify(id::DECIMAL128, -3, membership_key_rep::i64);
  classify(id::DECIMAL64, 0, membership_key_rep::i64);

  // Probe compatibility: any fixed-point width at the key's scale; nothing else.
  for (auto const t : {id::DECIMAL32, id::DECIMAL64, id::DECIMAL128}) {
    CHECK(membership_probe_compatible(dec64, dec(t, -2)));
    CHECK_FALSE(membership_probe_compatible(dec64, dec(t, -3)));
    CHECK_FALSE(membership_probe_compatible(dec64, dec(t, 0)));
  }
  for (auto const t : {id::INT32, id::INT64, id::UINT64, id::FLOAT64, id::TIMESTAMP_DAYS}) {
    CHECK_FALSE(membership_probe_compatible(dec64, cudf::data_type{t}));
  }
  auto const int64_domain = *classify_membership_key(cudf::data_type{id::INT64});
  CHECK_FALSE(membership_probe_compatible(int64_domain, dec(id::DECIMAL64, 0)));

  // Set slots are the rep: a DECIMAL128 key costs int64 slots, a DECIMAL32 key int32 slots.
  auto const bytes_of = [](cudf::data_type t) {
    return sirius_dynamic_in_list_filter::estimated_set_bytes(1000, t);
  };
  CHECK(bytes_of(dec(id::DECIMAL32, -2)) == bytes_of(cudf::data_type{id::INT32}));
  CHECK(bytes_of(dec(id::DECIMAL64, -2)) == bytes_of(cudf::data_type{id::INT64}));
  CHECK(bytes_of(dec(id::DECIMAL128, -2)) == bytes_of(cudf::data_type{id::INT64}));
}

TEST_CASE("hash IN-list set bytes are sized at the key rep, not the build carrier",
          "[dynamic_filter][key_domain]")
{
  using id            = cudf::type_id;
  auto const bytes_of = [](id t) {
    return sirius_dynamic_in_list_filter::estimated_set_bytes(1000, cudf::data_type{t});
  };
  CHECK(bytes_of(id::INT8) == bytes_of(id::INT32));
  CHECK(bytes_of(id::INT16) == bytes_of(id::INT32));
  CHECK(bytes_of(id::UINT8) == bytes_of(id::INT32));
  CHECK(bytes_of(id::UINT32) == bytes_of(id::INT32));
  CHECK(bytes_of(id::UINT64) == bytes_of(id::INT64));
  CHECK(bytes_of(id::INT64) == 2 * bytes_of(id::INT32));
  CHECK(bytes_of(id::TIMESTAMP_DAYS) == bytes_of(id::INT32));
  CHECK(bytes_of(id::TIMESTAMP_MICROSECONDS) == bytes_of(id::INT64));
  CHECK(bytes_of(id::STRING) == bytes_of(id::INT64));  // 8-byte fingerprints, not string bytes
}

// The three filters must answer identically whatever carrier the probe arrives at, with or
// without a prior keep-mask, for both signed reps. IN-lists are exact against a host oracle; Bloom
// is compared against its own widest-carrier answer, which must also contain every inserted key.
TEST_CASE("membership masks are identical across probe carriers and prior masks",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Every value fits INT8 so each carrier sees the same logical probe.
  std::vector<std::int64_t> const key_values{1, 2, 3, 50, 100, 127, -128, -7};
  std::vector<std::int64_t> probe_values;
  std::vector<std::uint8_t> expected;
  std::vector<bool> keep;
  for (std::int64_t v = -128; v <= 127; ++v) {  // 256 rows: crosses prior-mask word boundaries
    probe_values.push_back(v);
    expected.push_back(std::find(key_values.begin(), key_values.end(), v) != key_values.end() ? 1
                                                                                              : 0);
    keep.push_back((v % 3) == 0);
  }
  auto prior                 = upload_prior_mask(keep, stream);
  auto const* prior_words    = static_cast<std::uint32_t const*>(prior.data());
  auto const expected_masked = and_with(expected, keep);

  auto const run = [&](auto key_tag) {
    using key_type  = decltype(key_tag);
    auto const keys = make_typed<key_type>(key_values, stream);
    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    CHECK(in_list.domain().native == keys->type());

    // Reference: the native (widest) carrier with no prior.
    auto const native          = make_typed<std::int64_t>(probe_values, stream);
    auto const bloom_reference = probe_mask(bloom, native->view(), nullptr, stream);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != 0) { REQUIRE(bloom_reference[i] == 1); }  // no false negatives
    }
    auto const bloom_reference_masked = and_with(bloom_reference, keep);

    for_each_signed_carrier([&](auto carrier_tag) {
      using carrier_type = decltype(carrier_tag);
      auto const probe   = make_typed<carrier_type>(probe_values, stream);
      INFO("key=" << static_cast<int>(keys->type().id())
                  << " carrier=" << static_cast<int>(probe->type().id()));
      CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(in_list, probe->view(), prior_words, stream) == expected_masked);
      CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(small_list, probe->view(), prior_words, stream) == expected_masked);
      CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == bloom_reference);
      CHECK(probe_mask(bloom, probe->view(), prior_words, stream) == bloom_reference_masked);
    });
  };
  run(std::int32_t{});
  run(std::int64_t{});
}

TEST_CASE("INT8 and INT16 build keys publish carrier-typed 32-bit sets",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Probe values: two hits, an INT8-range miss, and values only a wider carrier can hold (an
  // INT16 value, an INT32 value, and one beyond INT32 that must range-check to non-member).
  std::vector<std::int64_t> const probe_values{7, -5, 100, 0, 300, 70'000, 5'000'000'000LL};

  auto const run = [&](auto key_tag, std::vector<std::int64_t> key_values) {
    using key_type  = decltype(key_tag);
    auto const keys = make_typed<key_type>(key_values, stream);
    REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_bloom_filter::supports(keys->type()));

    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
      CHECK(domain->rep == membership_key_rep::i32);
      CHECK(domain->family == membership_key_family::signed_int);
      CHECK(domain->native == keys->type());
    }
    CHECK(in_list.has_persistent_set());

    for_each_signed_carrier([&](auto carrier_tag) {
      using carrier_type = decltype(carrier_tag);
      std::vector<std::int64_t> values;
      std::vector<std::uint8_t> expected;
      for (auto const v : probe_values) {
        if (v < std::numeric_limits<carrier_type>::min() ||
            v > std::numeric_limits<carrier_type>::max()) {
          continue;
        }
        values.push_back(v);
        expected.push_back(
          std::find(key_values.begin(), key_values.end(), v) != key_values.end() ? 1 : 0);
      }
      auto const probe = make_typed<carrier_type>(values, stream);
      INFO("key=" << static_cast<int>(keys->type().id())
                  << " carrier=" << static_cast<int>(probe->type().id()));
      CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
      auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != 0) { CHECK(bloom_mask[i] == 1); }
      }
      // Anything beyond INT32 can never be a member of a 32-bit set.
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] > std::numeric_limits<std::int32_t>::max()) { CHECK(bloom_mask[i] == 0); }
      }
    });
  };
  run(std::int8_t{}, {7, -5, 100});
  run(std::int16_t{}, {7, -5, 300});
}

TEST_CASE("unsigned keys probe every unsigned carrier and decline signed ones",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  std::vector<std::uint64_t> const probe_values{
    0, 1, 200, 255, 60'000, 3'000'000'000ULL, 5'000'000'000ULL};

  auto const run = [&](
                     auto key_tag, std::vector<std::uint64_t> key_values, membership_key_rep rep) {
    using key_type  = decltype(key_tag);
    auto const keys = make_unsigned<key_type>(key_values, stream);
    REQUIRE(membership_key_supported(keys->type()));

    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
      CHECK(domain->rep == rep);
      CHECK(domain->family == membership_key_family::unsigned_int);
    }

    for_each_unsigned_carrier([&](auto carrier_tag) {
      using carrier_type = decltype(carrier_tag);
      std::vector<std::uint64_t> values;
      std::vector<std::uint8_t> expected;
      for (auto const v : probe_values) {
        if (v > std::numeric_limits<carrier_type>::max()) { continue; }
        values.push_back(v);
        expected.push_back(
          std::find(key_values.begin(), key_values.end(), v) != key_values.end() ? 1 : 0);
      }
      auto const probe = make_unsigned<carrier_type>(values, stream);
      INFO("key=" << static_cast<int>(keys->type().id())
                  << " carrier=" << static_cast<int>(probe->type().id()));
      CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
      auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != 0) { CHECK(bloom_mask[i] == 1); }
      }
    });

    // Signed carriers are a semantic mismatch, not a width one.
    auto const signed_probe = make_typed<std::int32_t>({0, 1, 200}, stream);
    CHECK(in_list.compute_mask(signed_probe->view(), kDevice, stream, mr) == nullptr);
    CHECK(small_list.compute_mask(signed_probe->view(), kDevice, stream, mr) == nullptr);
    CHECK(bloom.compute_mask(signed_probe->view(), kDevice, stream, mr) == nullptr);
  };
  run(std::uint8_t{}, {1, 200, 255}, membership_key_rep::u32);
  run(std::uint16_t{}, {1, 200, 60'000}, membership_key_rep::u32);
  run(std::uint32_t{}, {0, 200, 3'000'000'000ULL}, membership_key_rep::u32);
  run(std::uint64_t{}, {0, 200, 5'000'000'000ULL}, membership_key_rep::u64);
}

TEST_CASE("unsigned hash IN-list reserves the maximum as its sentinel, so 0 is exact",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  constexpr auto u32_max          = std::numeric_limits<std::uint32_t>::max();
  constexpr auto u64_max          = std::numeric_limits<std::uint64_t>::max();

  SECTION("u32 set: 0 is a real key that can be absent; UINT32_MAX is kept conservatively")
  {
    auto const keys = make_unsigned<std::uint32_t>({5}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto const probe = make_unsigned<std::uint32_t>({0, 5, u32_max}, stream);
    CHECK(probe_mask(filter, probe->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 1, 1});

    // A UINT64 probe equal to the u32 sentinel narrows onto it and is kept; one past the u32
    // range is a definite non-member.
    auto const wide =
      make_unsigned<std::uint64_t>({0, u32_max, std::uint64_t{u32_max} + 1}, stream);
    CHECK(probe_mask(filter, wide->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 1, 0});
  }

  SECTION("u64 set: UINT64_MAX is kept conservatively, 0 is exact")
  {
    auto const keys = make_unsigned<std::uint64_t>({5}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto const probe = make_unsigned<std::uint64_t>({0, 5, u64_max}, stream);
    CHECK(probe_mask(filter, probe->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 1, 1});
    // A UINT32 probe widened into a u64 set never lands on the sentinel.
    auto const narrow = make_unsigned<std::uint32_t>({u32_max, 5}, stream);
    CHECK(probe_mask(filter, narrow->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 1});
  }

  SECTION("a build key equal to the unsigned sentinel is still kept on probe")
  {
    auto const keys = make_unsigned<std::uint32_t>({u32_max, 3}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto const probe = make_unsigned<std::uint32_t>({u32_max, 3, 4}, stream);
    CHECK(probe_mask(filter, probe->view(), nullptr, stream) == std::vector<std::uint8_t>{1, 1, 0});
  }
}

//===----------------------------------------------------------------------===//
// Nulls on both sides
//===----------------------------------------------------------------------===//

namespace {

/// Host oracle for an exact membership probe under null_equality::UNEQUAL: a row is kept iff it is
/// valid, survives the prior, and equals a *valid* build key.
std::vector<std::uint8_t> oracle_mask(std::vector<std::int64_t> const& key_values,
                                      std::vector<bool> const& key_valid,
                                      std::vector<std::int64_t> const& probe_values,
                                      std::vector<bool> const& probe_valid,
                                      std::vector<bool> const* keep)
{
  std::vector<std::uint8_t> out(probe_values.size(), 0);
  for (std::size_t i = 0; i < probe_values.size(); ++i) {
    if (!probe_valid[i] || (keep != nullptr && !(*keep)[i])) { continue; }
    for (std::size_t k = 0; k < key_values.size(); ++k) {
      if (key_valid[k] && key_values[k] == probe_values[i]) {
        out[i] = 1;
        break;
      }
    }
  }
  return out;
}

}  // namespace

// Null build keys are compacted out exactly (the value sitting under a null build slot must not
// match), null probe rows are definite non-members, and the mask is non-nullable, for all three
// filters, both signed reps, every signed probe carrier, with and without a prior keep-mask.
TEST_CASE("membership filters drop null build keys and null probe rows exactly",
          "[dynamic_filter][probe][nulls]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // 12 build slots, 3 of them null. The nulled slots hold 60, 70, 80 -- values that also appear in
  // the probe -- so a filter that inserted them would be caught. 9 valid keys keeps the small
  // IN-list within its gate on valid rows while the 12-slot column exceeds k_max_keys - 1.
  std::vector<std::int64_t> const key_values{1, 2, 3, 60, 5, 70, 7, 8, 80, 10, 11, 12};
  std::vector<bool> const key_valid{
    true, true, true, false, true, false, true, true, false, true, true, true};
  std::vector<std::int64_t> const clean_keys{1, 2, 3, 5, 7, 8, 10, 11, 12};

  // 256 probe rows over [-128, 127]: every valid key and every nulled build value appears; rows
  // i % 7 == 0 are null (including rows holding matching keys), and the prior keeps i % 3 == 0.
  std::vector<std::int64_t> probe_values;
  std::vector<bool> probe_valid;
  std::vector<bool> keep;
  for (std::int64_t v = -128; v <= 127; ++v) {
    probe_values.push_back(v);
    auto const i = probe_values.size() - 1;
    probe_valid.push_back(i % 7 != 0);
    keep.push_back(i % 3 == 0);
  }
  auto prior              = upload_prior_mask(keep, stream);
  auto const* prior_words = static_cast<std::uint32_t const*>(prior.data());

  auto const expected = oracle_mask(key_values, key_valid, probe_values, probe_valid, nullptr);
  auto const expected_masked = oracle_mask(key_values, key_valid, probe_values, probe_valid, &keep);
  REQUIRE(std::count(expected.begin(), expected.end(), 1) > 0);
  // The nulled build values 60/70/80 sit at valid probe rows and must be reported as non-members.
  for (auto const v : {60, 70, 80}) {
    auto const row = static_cast<std::size_t>(v + 128);
    REQUIRE(probe_valid[row]);
    REQUIRE(expected[row] == 0);
  }

  auto const run = [&](auto key_tag) {
    using key_type = decltype(key_tag);
    auto keys      = make_typed<key_type>(key_values, stream);
    attach_validity(*keys, key_valid, stream);
    REQUIRE(keys->null_count() == 3);
    auto const clean = make_typed<key_type>(clean_keys, stream);

    REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));  // 9 valid keys
    REQUIRE(sirius_dynamic_bloom_filter::supports(keys->type()));

    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom_clean{clean->view(), stream, mr};
    CHECK(in_list.size() == clean_keys.size());
    CHECK(small_list.size() == clean_keys.size());
    CHECK(in_list.has_persistent_set());

    for_each_signed_carrier([&](auto carrier_tag) {
      using carrier_type = decltype(carrier_tag);
      auto probe         = make_typed<carrier_type>(probe_values, stream);
      attach_validity(*probe, probe_valid, stream);
      INFO("key=" << static_cast<int>(keys->type().id())
                  << " carrier=" << static_cast<int>(probe->type().id()));

      // probe_mask REQUIREs null_count() == 0; also pin that no mask buffer is attached at all.
      auto raw = in_list.compute_mask(probe->view(), kDevice, stream, mr);
      REQUIRE(raw != nullptr);
      CHECK_FALSE(raw->nullable());

      CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(in_list, probe->view(), prior_words, stream) == expected_masked);
      CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(small_list, probe->view(), prior_words, stream) == expected_masked);

      // Bloom: no false negatives, null probe rows are false, and the nullable build is
      // bit-identical to the clean one (compaction is exact, the hash policy deterministic).
      auto const bloom_mask       = probe_mask(bloom, probe->view(), nullptr, stream);
      auto const bloom_clean_mask = probe_mask(bloom_clean, probe->view(), nullptr, stream);
      CHECK(bloom_mask == bloom_clean_mask);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != 0) { REQUIRE(bloom_mask[i] == 1); }
        if (!probe_valid[i]) { REQUIRE(bloom_mask[i] == 0); }
      }
      CHECK(probe_mask(bloom, probe->view(), prior_words, stream) == and_with(bloom_mask, keep));
    });
  };
  run(std::int32_t{});
  run(std::int64_t{});
}

// A column_view's null mask is not offset-adjusted; a sliced probe must read validity at
// offset + row, not at row.
TEST_CASE("membership probes read a sliced nullable probe's validity at the right offset",
          "[dynamic_filter][probe][nulls]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto keys = make_int64({1, 2, 3, 4, 5, 6, 7, 8}, stream);
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};

  // 40 rows so the slice starts inside the second bitmask word; all values are members, and
  // exactly the rows 35..37 are null. Slicing [34, 40) must yield {1, 0, 0, 0, 1, 1}.
  std::vector<std::int64_t> values(40, 3);
  std::vector<bool> valid(40, true);
  valid[35] = valid[36] = valid[37] = false;
  auto probe                        = make_int64(values, stream);
  attach_validity(*probe, valid, stream);
  auto const sliced = cudf::slice(probe->view(), {34, 40}, stream).front();
  REQUIRE(sliced.offset() == 34);
  REQUIRE(sliced.null_count() == 3);

  std::vector<std::uint8_t> const expected{1, 0, 0, 0, 1, 1};
  CHECK(probe_mask(in_list, sliced, nullptr, stream) == expected);
  CHECK(probe_mask(small_list, sliced, nullptr, stream) == expected);
  CHECK(probe_mask(bloom, sliced, nullptr, stream) == expected);
}

// An all-null probe is entirely non-member; an all-null build column has no valid key, so the
// small IN-list declines it while the hash IN-list and Bloom build empty structures that keep
// nothing.
TEST_CASE("membership filters handle all-null probes and all-null builds",
          "[dynamic_filter][probe][nulls]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  SECTION("all-null probe")
  {
    auto keys = make_int32({1, 2, 3}, stream);
    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    auto probe = make_int32({1, 2, 3, 4}, stream);
    attach_validity(*probe, {false, false, false, false}, stream);
    std::vector<std::uint8_t> const expected{0, 0, 0, 0};
    CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
    CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
    CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == expected);
  }

  SECTION("all-null build")
  {
    auto keys = make_int32({1, 2, 3}, stream);
    attach_validity(*keys, {false, false, false}, stream);
    CHECK_FALSE(sirius_dynamic_small_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    CHECK(in_list.size() == 0);
    auto probe = make_int32({1, 2, 3, 4}, stream);
    std::vector<std::uint8_t> const expected{0, 0, 0, 0};
    CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
    CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == expected);
  }
}

//===----------------------------------------------------------------------===//
// DATE / TIMESTAMP keys
//===----------------------------------------------------------------------===//

namespace {

/// Upload @p values as a temporal column of @p type whose storage element is T (int32_t for
/// TIMESTAMP_DAYS, int64_t for the other units).
template <typename T>
std::unique_ptr<cudf::column> make_temporal(std::vector<T> const& values,
                                            cudf::data_type type,
                                            ::cuda::stream_ref stream)
{
  auto col       = cudf::make_timestamp_column(type,
                                         static_cast<cudf::size_type>(values.size()),
                                         cudf::mask_state::UNALLOCATED,
                                         stream,
                                         cudf::get_current_device_resource_ref());
  auto const err = cudaMemcpyAsync(col->mutable_view().head<T>(),
                                   values.data(),
                                   values.size() * sizeof(T),
                                   cudaMemcpyHostToDevice,
                                   stream.get());
  REQUIRE(err == cudaSuccess);
  stream.sync();
  return col;
}

std::unique_ptr<cudf::column> make_days(std::vector<std::int32_t> const& days,
                                        ::cuda::stream_ref stream)
{
  return make_temporal(days, cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, stream);
}

std::unique_ptr<cudf::column> make_micros(std::vector<std::int64_t> const& ticks,
                                          ::cuda::stream_ref stream)
{
  return make_temporal(ticks, cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, stream);
}

std::unique_ptr<cudf::scalar> make_day_scalar(std::int32_t day, ::cuda::stream_ref stream)
{
  return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_D>>(
    cudf::timestamp_D{cudf::duration_D{day}}, true, stream);
}

/// Lowers a zone map over the probe column and evaluates it, yielding the BOOL8 keep mask.
std::vector<std::uint8_t> zone_map_mask(sirius_dynamic_zone_map_filter const& zone_map,
                                        cudf::column_view const& probe,
                                        ::cuda::stream_ref stream)
{
  cudf::table_view const input{{probe}};
  cudf::ast::tree tree;
  auto const& col_ref = tree.emplace<cudf::ast::column_reference>(0);
  auto const& root    = zone_map.to_ast(tree, col_ref, kDevice);
  auto mask = cudf::compute_column(input, root, stream, cudf::get_current_device_resource_ref());
  return mask_to_host(mask->view(), stream);
}

template <class Filter>
std::unique_ptr<cudf::column> raw_mask(Filter const& filter,
                                       cudf::column_view const& probe,
                                       ::cuda::stream_ref stream)
{
  return filter.compute_mask(
    probe, nullptr, kDevice, stream, cudf::get_current_device_resource_ref());
}

}  // namespace

// A DATE key set (TIMESTAMP_DAYS, int32 epoch days) is probed by the native column the
// post-decode cascade emits and by the INT8/INT16 carriers a pinned chunk stores a DATE in (plus
// INT32, the storage width itself). All three filters must answer the host oracle identically on
// every carrier, with and without a prior keep-mask; the zone map over the same keys must contain
// every membership hit.
TEST_CASE("DATE keys probe native TIMESTAMP_DAYS and narrow-carrier columns identically",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Epoch days around 2000-01-01 (10957) plus a pre-epoch date and the epoch itself; all fit
  // INT16, so INT16/INT32/TIMESTAMP_DAYS see the same logical probe and INT8 sees the subset
  // that fits it.
  std::vector<std::int64_t> const key_values{10957, 10958, 11000, 0, -100, 127, -128};
  std::vector<std::int64_t> probe_values;
  for (std::int64_t v = -130; v <= 130; ++v) {  // 261 rows: crosses prior-mask word boundaries
    probe_values.push_back(v);
  }
  for (std::int64_t const v : {10956, 10957, 10958, 10959, 11000, 20000, -20000}) {
    probe_values.push_back(v);
  }
  auto const is_key = [&](std::int64_t v) {
    return std::find(key_values.begin(), key_values.end(), v) != key_values.end();
  };

  std::vector<std::int32_t> key_days(key_values.begin(), key_values.end());
  auto const keys = make_days(key_days, stream);
  REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
  REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));
  REQUIRE(sirius_dynamic_bloom_filter::supports(keys->type()));

  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
    CHECK(domain->rep == membership_key_rep::i32);
    CHECK(domain->family == membership_key_family::date_days);
    CHECK(domain->native == keys->type());
  }
  REQUIRE(in_list.has_persistent_set());

  // Zone map over the same build keys, as the publisher would emit beside the membership filter.
  std::vector<sirius::op::zone_map_entry> zones;
  zones.push_back({make_day_scalar(-128, stream), make_day_scalar(11000, stream)});
  sirius_dynamic_zone_map_filter const zone_map{std::move(zones)};

  // Reference: the native TIMESTAMP_DAYS probe with no prior, checked against the host oracle,
  // then each Bloom answer is compared against the native Bloom answer.
  std::vector<std::int32_t> native_days(probe_values.begin(), probe_values.end());
  auto const native = make_days(native_days, stream);
  std::vector<std::uint8_t> expected;
  std::vector<bool> keep;
  for (std::size_t i = 0; i < probe_values.size(); ++i) {
    expected.push_back(is_key(probe_values[i]) ? 1 : 0);
    keep.push_back((i % 3) == 0);
  }
  auto prior                 = upload_prior_mask(keep, stream);
  auto const* prior_words    = static_cast<std::uint32_t const*>(prior.data());
  auto const expected_masked = and_with(expected, keep);

  CHECK(probe_mask(in_list, native->view(), nullptr, stream) == expected);
  CHECK(probe_mask(in_list, native->view(), prior_words, stream) == expected_masked);
  CHECK(probe_mask(small_list, native->view(), nullptr, stream) == expected);
  CHECK(probe_mask(small_list, native->view(), prior_words, stream) == expected_masked);
  auto const bloom_reference = probe_mask(bloom, native->view(), nullptr, stream);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != 0) { REQUIRE(bloom_reference[i] == 1); }  // no false negatives
  }
  CHECK(probe_mask(bloom, native->view(), prior_words, stream) == and_with(bloom_reference, keep));

  // Zone map as oracle: every exact hit lies inside [min, max], and the bounds themselves hit
  // both representations.
  auto const zone_hits = zone_map_mask(zone_map, native->view(), stream);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    INFO("day=" << probe_values[i]);
    if (expected[i] != 0) { CHECK(zone_hits[i] == 1); }
    if (zone_hits[i] == 0) { CHECK(bloom_reference[i] == 0); }
    if (probe_values[i] == -128 || probe_values[i] == 11000) {
      CHECK(zone_hits[i] == 1);
      CHECK(expected[i] == 1);
    }
  }

  // The DATE storage carriers: each sees the subset of the probe that fits it.
  auto const run_carrier = [&](auto carrier_tag) {
    using carrier_type = decltype(carrier_tag);
    std::vector<std::int64_t> values;
    std::vector<std::uint8_t> carrier_expected;
    std::vector<std::uint8_t> carrier_bloom_reference;
    std::vector<bool> carrier_keep;
    for (std::size_t i = 0; i < probe_values.size(); ++i) {
      auto const v = probe_values[i];
      if (v < std::numeric_limits<carrier_type>::min() ||
          v > std::numeric_limits<carrier_type>::max()) {
        continue;
      }
      values.push_back(v);
      carrier_expected.push_back(expected[i]);
      carrier_bloom_reference.push_back(bloom_reference[i]);
      carrier_keep.push_back(keep[i]);
    }
    auto carrier_prior              = upload_prior_mask(carrier_keep, stream);
    auto const* carrier_prior_words = static_cast<std::uint32_t const*>(carrier_prior.data());
    auto const probe                = make_typed<carrier_type>(values, stream);
    INFO("carrier=" << static_cast<int>(probe->type().id()));
    CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == carrier_expected);
    CHECK(probe_mask(in_list, probe->view(), carrier_prior_words, stream) ==
          and_with(carrier_expected, carrier_keep));
    CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == carrier_expected);
    CHECK(probe_mask(small_list, probe->view(), carrier_prior_words, stream) ==
          and_with(carrier_expected, carrier_keep));
    CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == carrier_bloom_reference);
    CHECK(probe_mask(bloom, probe->view(), carrier_prior_words, stream) ==
          and_with(carrier_bloom_reference, carrier_keep));
  };
  run_carrier(std::int8_t{});
  run_carrier(std::int16_t{});
  run_carrier(std::int32_t{});

  // INT64 is not a DATE carrier, and a sub-day timestamp is another unit: both decline.
  auto const wide  = make_typed<std::int64_t>(probe_values, stream);
  auto const micro = make_micros(probe_values, stream);
  for (auto const* probe : {&wide, &micro}) {
    CHECK(raw_mask(in_list, (*probe)->view(), stream) == nullptr);
    CHECK(raw_mask(small_list, (*probe)->view(), stream) == nullptr);
    CHECK(raw_mask(bloom, (*probe)->view(), stream) == nullptr);
  }
}

TEST_CASE("DATE probes write null rows as false and keep the sentinel conservative",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto const keys = make_days({10957, 10958}, stream);
  sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};

  // Row 1 is null: a definite non-member written as `false`, and the mask stays non-nullable, as
  // for integer probes.
  auto probe     = make_days({10957, 10958, 5, 10958}, stream);
  auto null_mask = cudf::create_null_mask(4, cudf::mask_state::ALL_VALID, stream, mr);
  cudf::set_null_mask(reinterpret_cast<cudf::bitmask_type*>(null_mask.data()), 1, 2, false, stream);
  probe->set_null_mask(std::move(null_mask), 1);
  auto mask = filter.compute_mask(probe->view(), kDevice, stream, mr);
  REQUIRE(mask != nullptr);
  CHECK_FALSE(mask->nullable());
  CHECK(mask->null_count() == 0);
  auto const host = mask_to_host(mask->view(), stream);
  CHECK(host == std::vector<std::uint8_t>{1, 0, 0, 1});

  // The int32 rep's empty sentinel (INT32_MIN epoch days) cannot be stored, so a probe equal to
  // it is kept conservatively, exactly as for an INT32 set.
  auto const sentinel = make_days({std::numeric_limits<std::int32_t>::min(), 10957, 6}, stream);
  CHECK(probe_mask(filter, sentinel->view(), nullptr, stream) ==
        std::vector<std::uint8_t>{1, 1, 0});
}

// Sub-day timestamps sit on int64 ticks. The set is built at that rep and probed by the same
// unit only: another unit (or a bare INT64, or a DATE) is a semantic mismatch even though the
// bytes are the same width, and the planner's casts make such a pair unreachable anyway.
TEST_CASE("TIMESTAMP keys probe their own unit and decline every other type",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // 2000-01-01T00:00:00 in microseconds plus offsets, a pre-epoch tick, and a value beyond
  // int32 either way.
  constexpr std::int64_t y2k = 946'684'800'000'000LL;
  std::vector<std::int64_t> const key_values{y2k, y2k + 1, y2k + 3'600'000'000LL, -1, 0, 7};
  std::vector<std::int64_t> probe_values;
  for (std::int64_t v = -40; v <= 40; ++v) {  // 81 rows: crosses a prior-mask word boundary
    probe_values.push_back(v);
  }
  for (std::int64_t const v :
       std::vector<std::int64_t>{y2k - 1, y2k, y2k + 1, y2k + 2, y2k + 3'600'000'000LL}) {
    probe_values.push_back(v);
  }
  std::vector<std::uint8_t> expected;
  std::vector<bool> keep;
  for (std::size_t i = 0; i < probe_values.size(); ++i) {
    expected.push_back(
      std::find(key_values.begin(), key_values.end(), probe_values[i]) != key_values.end() ? 1 : 0);
    keep.push_back((i % 2) == 0);
  }
  auto prior                 = upload_prior_mask(keep, stream);
  auto const* prior_words    = static_cast<std::uint32_t const*>(prior.data());
  auto const expected_masked = and_with(expected, keep);

  auto const keys = make_micros(key_values, stream);
  REQUIRE(membership_key_supported(keys->type()));
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
    CHECK(domain->rep == membership_key_rep::i64);
    CHECK(domain->family == membership_key_family::timestamp);
    CHECK(domain->native == keys->type());
  }

  auto const probe = make_micros(probe_values, stream);
  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
  CHECK(probe_mask(in_list, probe->view(), prior_words, stream) == expected_masked);
  CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
  CHECK(probe_mask(small_list, probe->view(), prior_words, stream) == expected_masked);
  auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != 0) { CHECK(bloom_mask[i] == 1); }
  }
  CHECK(probe_mask(bloom, probe->view(), prior_words, stream) == and_with(bloom_mask, keep));

  // Mixed units and bare integers decline; the same ticks in another unit mean other instants.
  auto const millis =
    make_temporal(probe_values, cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, stream);
  auto const nanos =
    make_temporal(probe_values, cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, stream);
  auto const plain = make_typed<std::int64_t>(probe_values, stream);
  auto const days  = make_days({0, 7}, stream);
  for (auto const* other : {&millis, &nanos, &plain, &days}) {
    INFO("probe type=" << static_cast<int>((*other)->type().id()));
    CHECK(raw_mask(in_list, (*other)->view(), stream) == nullptr);
    CHECK(raw_mask(small_list, (*other)->view(), stream) == nullptr);
    CHECK(raw_mask(bloom, (*other)->view(), stream) == nullptr);
  }
}

//===----------------------------------------------------------------------===//
// Decimal keys
//===----------------------------------------------------------------------===//

namespace {

constexpr std::int32_t kScale = -2;  // DECIMAL(p, 2) in cudf's negative-scale convention

template <typename Rep>
constexpr cudf::type_id decimal_id_for()
{
  if constexpr (std::is_same_v<Rep, std::int32_t>) {
    return cudf::type_id::DECIMAL32;
  } else if constexpr (std::is_same_v<Rep, std::int64_t>) {
    return cudf::type_id::DECIMAL64;
  } else {
    static_assert(std::is_same_v<Rep, __int128_t>);
    return cudf::type_id::DECIMAL128;
  }
}

/// Fixed-point column at @p scale whose unscaled storage holds @p values narrowed to Rep.
template <typename Rep>
std::unique_ptr<cudf::column> make_decimal(std::vector<__int128_t> const& values,
                                           ::cuda::stream_ref stream,
                                           std::int32_t scale = kScale)
{
  std::vector<Rep> typed;
  typed.reserve(values.size());
  for (auto const v : values) {
    typed.push_back(static_cast<Rep>(v));
  }
  auto col       = cudf::make_fixed_point_column(cudf::data_type{decimal_id_for<Rep>(), scale},
                                           static_cast<cudf::size_type>(typed.size()),
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           cudf::get_current_device_resource_ref());
  auto const err = cudaMemcpyAsync(col->mutable_view().data<Rep>(),
                                   typed.data(),
                                   typed.size() * sizeof(Rep),
                                   cudaMemcpyHostToDevice,
                                   stream.get());
  REQUIRE(err == cudaSuccess);
  stream.sync();
  return col;
}

/// Calls fn(Rep{}) for each fixed-point storage width.
template <class Fn>
void for_each_decimal_carrier(Fn&& fn)
{
  fn(std::int32_t{});
  fn(std::int64_t{});
  fn(__int128_t{});
}

/// Host oracle for an exact IN-list: 1 where the probe value is one of the keys.
std::vector<std::uint8_t> expected_hits(std::vector<__int128_t> const& probe_values,
                                        std::vector<__int128_t> const& key_values)
{
  std::vector<std::uint8_t> out;
  out.reserve(probe_values.size());
  for (auto const v : probe_values) {
    out.push_back(std::find(key_values.begin(), key_values.end(), v) != key_values.end() ? 1 : 0);
  }
  return out;
}

/// Zone map over the build keys exactly as the publisher builds it (min/max reduce, inclusive),
/// lowered to AST and evaluated on @p probe (same type as the keys; cudf AST compares like types).
std::vector<std::uint8_t> zone_map_mask(cudf::column_view const& keys,
                                        cudf::column_view const& probe,
                                        ::cuda::stream_ref stream)
{
  auto const mr = cudf::get_current_device_resource_ref();
  auto min_s    = cudf::reduce(
    keys, *cudf::make_min_aggregation<cudf::reduce_aggregation>(), keys.type(), stream, mr);
  auto max_s = cudf::reduce(
    keys, *cudf::make_max_aggregation<cudf::reduce_aggregation>(), keys.type(), stream, mr);
  REQUIRE(min_s->is_valid(stream));
  REQUIRE(max_s->is_valid(stream));
  std::vector<sirius::op::zone_map_entry> zones;
  zones.push_back({std::move(min_s), std::move(max_s)});
  sirius_dynamic_zone_map_filter const zone_map{std::move(zones), true, true};

  cudf::ast::tree tree;
  auto const& col_ref = tree.emplace<cudf::ast::column_reference>(0);
  auto const& root    = zone_map.to_ast(tree, col_ref, kDevice);
  std::vector<cudf::column_view> columns{probe};
  auto mask = cudf::compute_column(cudf::table_view{columns}, root, stream, mr);
  REQUIRE(mask->null_count() == 0);
  return mask_to_host(mask->view(), stream);
}

}  // namespace

// Fixed-point keys compare by their unscaled storage, so DECIMAL32/64/128 build keys behave like
// INT32/INT64 keys: every same-scale fixed-point probe carrier answers identically, with and
// without a prior keep-mask, against a host oracle. The zone map the publisher already emits for
// decimal keys is the independent check: an exact hit must lie inside [min, max].
TEST_CASE("decimal keys probe every same-scale fixed-point carrier identically",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Every unscaled value fits int32 so each carrier sees the same logical probe.
  std::vector<__int128_t> const key_values{150, 2500, -99, 0, 1, 12345678, -2147483648LL, 77};
  std::vector<__int128_t> probe_values;
  std::vector<bool> keep;
  for (__int128_t v = -130; v <= 130; ++v) {  // 261 rows: crosses prior-mask word boundaries
    probe_values.push_back(v);
    keep.push_back((v % 3) == 0);
  }
  for (__int128_t const v :
       std::vector<__int128_t>{150, 2500, 12345678, -2147483648LL, 2147483647LL}) {
    probe_values.push_back(v);
    keep.push_back(true);
  }
  auto const expected        = expected_hits(probe_values, key_values);
  auto prior                 = upload_prior_mask(keep, stream);
  auto const* prior_words    = static_cast<std::uint32_t const*>(prior.data());
  auto const expected_masked = and_with(expected, keep);

  auto const run = [&](auto key_tag, membership_key_rep rep) {
    using key_type  = decltype(key_tag);
    auto const keys = make_decimal<key_type>(key_values, stream);
    REQUIRE(membership_key_supported(keys->type()));
    REQUIRE(membership_build_fits_rep(keys->view(), stream, mr));
    REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));

    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
      CHECK(domain->rep == rep);
      CHECK(domain->family == membership_key_family::decimal);
      CHECK(domain->native == keys->type());
      CHECK(domain->scale == kScale);
    }
    CHECK(in_list.has_persistent_set());

    // Reference: the widest carrier with no prior.
    auto const native          = make_decimal<__int128_t>(probe_values, stream);
    auto const bloom_reference = probe_mask(bloom, native->view(), nullptr, stream);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != 0) { REQUIRE(bloom_reference[i] == 1); }  // no false negatives
    }
    auto const bloom_reference_masked = and_with(bloom_reference, keep);

    for_each_decimal_carrier([&](auto carrier_tag) {
      using carrier_type = decltype(carrier_tag);
      auto const probe   = make_decimal<carrier_type>(probe_values, stream);
      INFO("key=" << static_cast<int>(keys->type().id())
                  << " carrier=" << static_cast<int>(probe->type().id()));
      CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(in_list, probe->view(), prior_words, stream) == expected_masked);
      CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
      CHECK(probe_mask(small_list, probe->view(), prior_words, stream) == expected_masked);
      CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == bloom_reference);
      CHECK(probe_mask(bloom, probe->view(), prior_words, stream) == bloom_reference_masked);
    });

    // Zone-map oracle at the key's own type: every exact hit is inside the published range, and
    // the range itself matches the host min/max of the keys.
    auto const same_type_probe = make_decimal<key_type>(probe_values, stream);
    auto const zone            = zone_map_mask(keys->view(), same_type_probe->view(), stream);
    auto const [lo, hi]        = std::minmax_element(key_values.begin(), key_values.end());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != 0) { CHECK(zone[i] == 1); }
      CHECK(zone[i] == ((probe_values[i] >= *lo && probe_values[i] <= *hi) ? 1 : 0));
    }
  };
  run(std::int32_t{}, membership_key_rep::i32);
  run(std::int64_t{}, membership_key_rep::i64);
  run(__int128_t{}, membership_key_rep::i64);
}

TEST_CASE("wide decimal probes range-check into a narrower decimal set",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  constexpr __int128_t two_pow_70 = static_cast<__int128_t>(1) << 70;
  constexpr auto int64_max        = std::numeric_limits<std::int64_t>::max();
  constexpr auto int32_max        = std::numeric_limits<std::int32_t>::max();

  auto const check_all = [&](cudf::column_view const& keys,
                             cudf::column_view const& probe,
                             std::vector<std::uint8_t> const& expected) {
    sirius_dynamic_in_list_filter in_list{keys, stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys, stream, mr};
    sirius_dynamic_bloom_filter bloom{keys, stream, mr};
    CHECK(probe_mask(in_list, probe, nullptr, stream) == expected);
    CHECK(probe_mask(small_list, probe, nullptr, stream) == expected);
    // A value outside the rep is a definite non-member for Bloom too; hits must pass.
    auto const bloom_mask = probe_mask(bloom, probe, nullptr, stream);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != 0) { CHECK(bloom_mask[i] == 1); }
    }
    return bloom_mask;
  };

  SECTION("DECIMAL32 set, DECIMAL64 and DECIMAL128 probes")
  {
    auto const keys = make_decimal<std::int32_t>({5, 6, -7}, stream);
    auto const wide = make_decimal<std::int64_t>(
      {5, static_cast<__int128_t>(int32_max) + 1, 6, -7, 6'000'000'000LL}, stream);
    auto const bloom = check_all(keys->view(), wide->view(), {1, 0, 1, 1, 0});
    CHECK(bloom[1] == 0);
    CHECK(bloom[4] == 0);
    auto const wider       = make_decimal<__int128_t>({5, two_pow_70, -two_pow_70, 6}, stream);
    auto const bloom_wider = check_all(keys->view(), wider->view(), {1, 0, 0, 1});
    CHECK(bloom_wider[1] == 0);
    CHECK(bloom_wider[2] == 0);
  }

  SECTION("DECIMAL64 set, DECIMAL128 probe beyond int64")
  {
    auto const keys  = make_decimal<std::int64_t>({7, int64_max}, stream);
    auto const probe = make_decimal<__int128_t>(
      {7, static_cast<__int128_t>(int64_max) + 1, int64_max, two_pow_70}, stream);
    auto const bloom = check_all(keys->view(), probe->view(), {1, 0, 1, 0});
    CHECK(bloom[1] == 0);
    CHECK(bloom[3] == 0);
  }

  SECTION("a DECIMAL128 probe equal to the int64 set's sentinel is kept conservatively")
  {
    auto const keys = make_decimal<std::int64_t>({7}, stream);
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    auto const probe = make_decimal<__int128_t>(
      {std::numeric_limits<std::int64_t>::min(), 7, 8, two_pow_70}, stream);
    CHECK(probe_mask(filter, probe->view(), nullptr, stream) ==
          std::vector<std::uint8_t>{1, 1, 0, 0});
  }
}

TEST_CASE("decimal sets decline probes at another scale or of another family",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto const keys = make_decimal<std::int64_t>({100, 200, 300}, stream);
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};

  // Same values, other scales: the unscaled storage is not comparable (a rescale is a planner
  // cast that never reaches a filter).
  auto const rescaled_64  = make_decimal<std::int64_t>({100, 200, 300}, stream, /*scale=*/-3);
  auto const rescaled_32  = make_decimal<std::int32_t>({100, 200, 300}, stream, /*scale=*/0);
  auto const rescaled_128 = make_decimal<__int128_t>({100, 200, 300}, stream, /*scale=*/-1);
  // Same bits at an integer type: a different family.
  auto const as_int64 = make_int64({100, 200, 300}, stream);
  auto const as_int32 = make_int32({100, 200, 300}, stream);
  for (auto const* probe : {&rescaled_64, &rescaled_32, &rescaled_128, &as_int64, &as_int32}) {
    INFO("probe type=" << static_cast<int>((*probe)->type().id())
                       << " scale=" << (*probe)->type().scale());
    CHECK_FALSE(membership_probe_compatible(in_list.domain(), (*probe)->type()));
    CHECK(in_list.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(small_list.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(bloom.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
  }

  // The same scale at any width is accepted.
  auto const same_scale = make_decimal<std::int32_t>({100, 150, 300}, stream);
  CHECK(probe_mask(in_list, same_scale->view(), nullptr, stream) ==
        std::vector<std::uint8_t>{1, 0, 1});
}

// DECIMAL128 sits on the int64 rep, so the build column's unscaled values must fit int64. cuco's
// static_set cannot hold 16-byte keys, so an unfitting build is refused by every filter rather
// than truncated; the publisher checks the same predicate once and declines membership for the
// key.
TEST_CASE("DECIMAL128 keys build an int64 set when their values fit and are refused otherwise",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  constexpr auto int64_max        = std::numeric_limits<std::int64_t>::max();
  constexpr auto int64_min        = std::numeric_limits<std::int64_t>::min();
  constexpr __int128_t two_pow_64 = static_cast<__int128_t>(1) << 64;

  SECTION("values spanning int64 fit and probe exactly across carriers")
  {
    // int64_min + 1 rather than int64_min: the minimum is the hash set's reserved sentinel.
    auto const keys =
      make_decimal<__int128_t>({int64_max, static_cast<__int128_t>(int64_min) + 1, 42}, stream);
    REQUIRE(membership_build_fits_rep(keys->view(), stream, mr));
    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
      CHECK(domain->rep == membership_key_rep::i64);
      CHECK(domain->native.id() == cudf::type_id::DECIMAL128);
    }

    auto const wide = make_decimal<__int128_t>(
      {int64_max, 42, 43, static_cast<__int128_t>(int64_max) + 1, two_pow_64}, stream);
    std::vector<std::uint8_t> const expected_wide{1, 1, 0, 0, 0};
    CHECK(probe_mask(in_list, wide->view(), nullptr, stream) == expected_wide);
    CHECK(probe_mask(small_list, wide->view(), nullptr, stream) == expected_wide);
    auto const bloom_wide = probe_mask(bloom, wide->view(), nullptr, stream);
    CHECK(bloom_wide[0] == 1);
    CHECK(bloom_wide[1] == 1);
    CHECK(bloom_wide[3] == 0);
    CHECK(bloom_wide[4] == 0);

    auto const narrow64 = make_decimal<std::int64_t>({int64_max, 42, 43}, stream);
    CHECK(probe_mask(in_list, narrow64->view(), nullptr, stream) ==
          std::vector<std::uint8_t>{1, 1, 0});
    CHECK(probe_mask(small_list, narrow64->view(), nullptr, stream) ==
          std::vector<std::uint8_t>{1, 1, 0});
    auto const narrow32 = make_decimal<std::int32_t>({42, 43}, stream);
    CHECK(probe_mask(in_list, narrow32->view(), nullptr, stream) ==
          std::vector<std::uint8_t>{1, 0});
    CHECK(probe_mask(bloom, narrow32->view(), nullptr, stream)[0] == 1);
  }

  SECTION("a value beyond int64 in either direction refuses every filter")
  {
    for (auto const overflow : {two_pow_64, -two_pow_64, static_cast<__int128_t>(int64_max) + 1}) {
      auto const keys = make_decimal<__int128_t>({1, overflow, 3}, stream);
      CHECK(membership_key_supported(keys->type()));  // the type is admissible ...
      CHECK_FALSE(membership_build_fits_rep(keys->view(), stream, mr));  // ... this build is not
      CHECK_THROWS_AS((sirius_dynamic_in_list_filter{keys->view(), stream, mr}),
                      std::invalid_argument);
      CHECK_THROWS_AS((sirius_dynamic_small_in_list_filter{keys->view(), stream, mr}),
                      std::invalid_argument);
      CHECK_THROWS_AS((sirius_dynamic_bloom_filter{keys->view(), stream, mr}),
                      std::invalid_argument);
    }
  }

  SECTION("nulls are ignored by the range check and compacted by every filter")
  {
    auto keys      = make_decimal<__int128_t>({5, 0, 7}, stream);
    auto null_mask = cudf::create_null_mask(3, cudf::mask_state::ALL_VALID, stream, mr);
    cudf::set_null_mask(
      reinterpret_cast<cudf::bitmask_type*>(null_mask.data()), 1, 2, false, stream);
    keys->set_null_mask(std::move(null_mask), 1);
    REQUIRE(membership_build_fits_rep(keys->view(), stream, mr));
    // Every filter drops the null slot before inserting; the IN-lists store the two valid keys.
    REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
    REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));
    sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
    sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
    sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
    CHECK(in_list.size() == 2);
    CHECK(small_list.size() == 2);
    auto const probe = make_decimal<std::int64_t>({5, 0, 7}, stream);
    std::vector<std::uint8_t> const expected{1, 0, 1};
    CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
    CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
    auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
    CHECK(bloom_mask[0] == 1);
    CHECK(bloom_mask[2] == 1);
  }

  SECTION("a non-decimal supported type always fits; an unsupported type never does")
  {
    auto const ints = make_int64({1, std::numeric_limits<std::int64_t>::max()}, stream);
    CHECK(membership_build_fits_rep(ints->view(), stream, mr));
    auto const fp = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::FLOAT64}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    CHECK_FALSE(membership_build_fits_rep(fp->view(), stream, mr));
  }
}

//===----------------------------------------------------------------------===//
// STRING keys: 64-bit fingerprints
//===----------------------------------------------------------------------===//

namespace {

// Reference XXH64 (the canonical algorithm, seed as given) over a byte string. Independent of
// both cudf's column API and the in-kernel hasher, so a drift in either side's seed or byte view
// shows up here rather than as silently dropped join matches.
std::uint64_t xxh64_reference(std::string const& input, std::uint64_t seed)
{
  constexpr std::uint64_t p1 = 0x9E3779B185EBCA87ULL;
  constexpr std::uint64_t p2 = 0xC2B2AE3D27D4EB4FULL;
  constexpr std::uint64_t p3 = 0x165667B19E3779F9ULL;
  constexpr std::uint64_t p4 = 0x85EBCA77C2B2AE63ULL;
  constexpr std::uint64_t p5 = 0x27D4EB2F165667C5ULL;
  auto const rotl            = [](std::uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
  auto const round           = [&](std::uint64_t acc, std::uint64_t in) {
    acc += in * p2;
    acc = rotl(acc, 31);
    return acc * p1;
  };
  auto const merge = [&](std::uint64_t acc, std::uint64_t v) {
    acc ^= round(0, v);
    return acc * p1 + p4;
  };
  auto const* p         = reinterpret_cast<unsigned char const*>(input.data());
  auto const* const end = p + input.size();
  auto const read64     = [](unsigned char const* q) {
    std::uint64_t v = 0;
    std::memcpy(&v, q, sizeof v);
    return v;
  };
  auto const read32 = [](unsigned char const* q) {
    std::uint32_t v = 0;
    std::memcpy(&v, q, sizeof v);
    return v;
  };

  std::uint64_t h = 0;
  if (input.size() >= 32) {
    std::uint64_t v1 = seed + p1 + p2;
    std::uint64_t v2 = seed + p2;
    std::uint64_t v3 = seed;
    std::uint64_t v4 = seed - p1;
    do {
      v1 = round(v1, read64(p));
      v2 = round(v2, read64(p + 8));
      v3 = round(v3, read64(p + 16));
      v4 = round(v4, read64(p + 24));
      p += 32;
    } while (p <= end - 32);
    h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
    h = merge(h, v1);
    h = merge(h, v2);
    h = merge(h, v3);
    h = merge(h, v4);
  } else {
    h = seed + p5;
  }
  h += static_cast<std::uint64_t>(input.size());
  while (p + 8 <= end) {
    h ^= round(0, read64(p));
    h = rotl(h, 27) * p1 + p4;
    p += 8;
  }
  if (p + 4 <= end) {
    h ^= static_cast<std::uint64_t>(read32(p)) * p1;
    h = rotl(h, 23) * p2 + p3;
    p += 4;
  }
  while (p < end) {
    h ^= static_cast<std::uint64_t>(*p) * p5;
    h = rotl(h, 11) * p1;
    ++p;
  }
  h ^= h >> 33;
  h *= p2;
  h ^= h >> 29;
  h *= p3;
  h ^= h >> 32;
  return h;
}

// Upload a STRING column; a nullopt entry is a null row (its offsets span zero bytes).
std::unique_ptr<cudf::column> make_strings(std::vector<std::optional<std::string>> const& values,
                                           ::cuda::stream_ref stream)
{
  auto const mr = cudf::get_current_device_resource_ref();
  auto const n  = static_cast<cudf::size_type>(values.size());
  std::vector<cudf::size_type> offsets(static_cast<std::size_t>(n) + 1, 0);
  std::string chars;
  cudf::size_type null_count = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (values[i].has_value()) {
      chars += *values[i];
    } else {
      ++null_count;
    }
    offsets[i + 1] = static_cast<cudf::size_type>(chars.size());
  }
  auto offsets_col = make_values(offsets, cudf::data_type{cudf::type_id::INT32}, stream);
  auto chars_buf   = sirius::copy_column_data_buffer(chars.data(), chars.size(), stream, mr);
  auto null_mask   = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
  if (null_count > 0) {
    null_mask = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!values[i].has_value()) {
        cudf::set_null_mask(reinterpret_cast<cudf::bitmask_type*>(null_mask.data()),
                            static_cast<cudf::size_type>(i),
                            static_cast<cudf::size_type>(i) + 1,
                            false,
                            stream);
      }
    }
  }
  stream.sync();
  return cudf::make_strings_column(n,
                                   std::move(offsets_col),
                                   sirius::strings_data_buffer(std::move(chars_buf)),
                                   null_count,
                                   std::move(null_mask));
}

// Same, from plain strings (a distinct name keeps brace-list calls unambiguous).
std::unique_ptr<cudf::column> make_strings_from(std::vector<std::string> const& values,
                                                ::cuda::stream_ref stream)
{
  std::vector<std::optional<std::string>> wrapped(values.begin(), values.end());
  return make_strings(wrapped, stream);
}

std::vector<std::uint64_t> device_fingerprints(cudf::column_view const& strings,
                                               ::cuda::stream_ref stream)
{
  auto const hashed = cudf::hashing::xxhash_64(cudf::table_view{{strings}},
                                               cudf::DEFAULT_HASH_SEED,
                                               stream,
                                               cudf::get_current_device_resource_ref());
  REQUIRE(hashed->type().id() == cudf::type_id::UINT64);
  std::vector<std::uint64_t> host(static_cast<std::size_t>(hashed->size()));
  REQUIRE(cudaMemcpyAsync(host.data(),
                          hashed->view().data<std::uint64_t>(),
                          host.size() * sizeof(std::uint64_t),
                          cudaMemcpyDeviceToHost,
                          stream.get()) == cudaSuccess);
  stream.sync();
  return host;
}

// Strings chosen to cover every XXH64 tail path: empty, < 4, 4..7, 8..31 bytes, exactly 32, a
// multiple of 32 plus each tail, multi-byte UTF-8, embedded NUL, and a 1 KiB string.
std::vector<std::string> const kStringCorpus = {
  "",
  "a",
  "abc",
  "abcd",
  "abcdefg",
  "abcdefgh",
  "AAAAAAAAAAAAAAAA",                                                              // 16
  "0123456789abcdef0123456789abcde",                                               // 31
  "0123456789abcdef0123456789abcdef",                                              // 32
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0",             // 65
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01234",         // 69
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789ab",  // 76
  std::string("nul\0inside", 10),
  "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80",  // e-acute, euro sign, emoji
  "AAAAAAAAAAAAAAAB",                      // 16, differs from the 16 A's in the last byte
  std::string(1024, 'z'),
  std::string(1023, 'z') + "y",
};

}  // namespace

TEST_CASE("string fingerprints: cudf::hashing::xxhash_64 matches the XXH64 reference",
          "[dynamic_filter][probe][key_domain][string]")
{
  // The build side hashes with the column API; the probe side hashes in-kernel with
  // string_fingerprint_hasher. Both must equal canonical XXH64(seed = cudf::DEFAULT_HASH_SEED) over
  // the raw UTF-8 bytes, which is the contract the membership tests below rely on.
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const column               = make_strings_from(kStringCorpus, stream);
  auto const device               = device_fingerprints(column->view(), stream);
  REQUIRE(device.size() == kStringCorpus.size());
  for (std::size_t i = 0; i < kStringCorpus.size(); ++i) {
    INFO("corpus[" << i << "] length=" << kStringCorpus[i].size());
    CHECK(device[i] == xxh64_reference(kStringCorpus[i], cudf::DEFAULT_HASH_SEED));
  }
  // Distinct corpus strings have distinct fingerprints (a sanity floor for the oracle below).
  auto sorted = device;
  std::sort(sorted.begin(), sorted.end());
  CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
}

TEST_CASE("string keys probe STRING columns through in-kernel fingerprints",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Build keys: every other corpus entry (includes the empty string and the 1 KiB string). The
  // probe is the whole corpus plus near-misses of build keys, repeated to cross a prior-mask word
  // boundary.
  std::vector<std::string> key_values;
  for (std::size_t i = 0; i < kStringCorpus.size(); i += 2) {
    key_values.push_back(kStringCorpus[i]);
  }
  std::vector<std::string> probe_values;
  for (int rep = 0; rep < 3; ++rep) {
    for (auto const& s : kStringCorpus) {
      probe_values.push_back(s);
      probe_values.push_back(s + "x");  // near-miss: same prefix, one more byte
    }
  }
  REQUIRE(probe_values.size() > 64);

  // Host oracle on fingerprints (what the filter can see), which for this corpus equals exact
  // string membership because the fingerprints are pairwise distinct.
  std::vector<std::uint64_t> key_prints;
  for (auto const& k : key_values) {
    key_prints.push_back(xxh64_reference(k, cudf::DEFAULT_HASH_SEED));
  }
  std::vector<std::uint8_t> expected;
  std::vector<bool> keep;
  for (std::size_t i = 0; i < probe_values.size(); ++i) {
    auto const print = xxh64_reference(probe_values[i], cudf::DEFAULT_HASH_SEED);
    bool const hit   = std::find(key_prints.begin(), key_prints.end(), print) != key_prints.end();
    bool const exact =
      std::find(key_values.begin(), key_values.end(), probe_values[i]) != key_values.end();
    REQUIRE(hit == exact);
    expected.push_back(hit ? 1 : 0);
    keep.push_back(i % 3 == 0);
  }
  auto prior                 = upload_prior_mask(keep, stream);
  auto const* prior_words    = static_cast<std::uint32_t const*>(prior.data());
  auto const expected_masked = and_with(expected, keep);

  auto const keys  = make_strings_from(key_values, stream);
  auto const probe = make_strings_from(probe_values, stream);
  REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
  REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));
  REQUIRE(sirius_dynamic_bloom_filter::supports(keys->type()));

  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  for (auto const* domain : {&in_list.domain(), &small_list.domain(), &bloom.domain()}) {
    CHECK(domain->rep == membership_key_rep::u64);
    CHECK(domain->family == membership_key_family::string_hash);
    CHECK(domain->native.id() == cudf::type_id::STRING);
  }
  REQUIRE(in_list.has_persistent_set());

  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
  CHECK(probe_mask(in_list, probe->view(), prior_words, stream) == expected_masked);
  CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
  CHECK(probe_mask(small_list, probe->view(), prior_words, stream) == expected_masked);

  auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != 0) { CHECK(bloom_mask[i] == 1); }  // no false negatives
  }
  CHECK(probe_mask(bloom, probe->view(), prior_words, stream) == and_with(bloom_mask, keep));
}

TEST_CASE("string keys: a hash IN-list past the small-list cap builds a fingerprint set",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // 1000 keys "k<i>" for even i; probe every i plus one empty string and one long string.
  std::vector<std::string> key_values;
  for (int i = 0; i < 2000; i += 2) {
    key_values.push_back("k" + std::to_string(i));
  }
  std::vector<std::string> probe_values;
  std::vector<std::uint8_t> expected;
  for (int i = 0; i < 2000; ++i) {
    probe_values.push_back("k" + std::to_string(i));
    expected.push_back(i % 2 == 0 ? 1 : 0);
  }
  probe_values.emplace_back("");
  expected.push_back(0);
  probe_values.emplace_back(std::string(300, 'k'));
  expected.push_back(0);

  auto const keys = make_strings_from(key_values, stream);
  REQUIRE_FALSE(sirius_dynamic_small_in_list_filter::supports(keys->view()));  // above the cap
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  REQUIRE(in_list.size() == key_values.size());

  auto const probe = make_strings_from(probe_values, stream);
  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
  auto const bloom_mask  = probe_mask(bloom, probe->view(), nullptr, stream);
  std::size_t bloom_hits = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != 0) { REQUIRE(bloom_mask[i] == 1); }
    bloom_hits += bloom_mask[i];
  }
  // 16 bits/key: the false-positive rate is far below 50%, so misses must mostly fail.
  CHECK(bloom_hits < 1000 + 500);
}

TEST_CASE("string keys: null probe strings are non-members and the mask stays non-nullable",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto const keys = make_strings({"apple", "", "cherry"}, stream);
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};

  std::vector<std::optional<std::string>> const probe_values{
    "apple", std::nullopt, "", "banana", std::nullopt, "cherry"};
  auto const probe = make_strings(probe_values, stream);
  REQUIRE(probe->null_count() == 2);

  auto const check = [&](auto const& filter, bool exact) {
    auto mask = filter.compute_mask(probe->view(), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    CHECK_FALSE(mask->nullable());  // null rows are written as false, as for integer probes
    CHECK(mask->null_count() == 0);
    auto const host = mask_to_host(mask->view(), stream);
    CHECK(host[0] == 1);
    CHECK(host[1] == 0);  // null row: definite non-member
    CHECK(host[2] == 1);  // the empty string is a real key
    if (exact) { CHECK(host[3] == 0); }
    CHECK(host[4] == 0);
    CHECK(host[5] == 1);
  };
  check(in_list, true);
  check(small_list, true);
  check(bloom, false);
}

TEST_CASE("string keys: null build strings are compacted out by all three filters",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto const keys = make_strings({"apple", std::nullopt, "cherry"}, stream);
  REQUIRE(sirius_dynamic_in_list_filter::supports(keys->view()));
  REQUIRE(sirius_dynamic_small_in_list_filter::supports(keys->view()));  // 2 valid keys
  REQUIRE(sirius_dynamic_bloom_filter::supports(keys->type()));

  // cudf's xxhash_64 maps a null row to UINT64_MAX; every filter drops nulls before hashing so
  // that fingerprint is never inserted on a null's behalf, and the IN-lists store the valid keys.
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter small_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  CHECK(in_list.size() == 2);
  CHECK(small_list.size() == 2);

  auto const probe = make_strings({"apple", "cherry", "durian"}, stream);
  std::vector<std::uint8_t> const expected{1, 1, 0};
  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
  CHECK(probe_mask(small_list, probe->view(), nullptr, stream) == expected);
  auto const mask = probe_mask(bloom, probe->view(), nullptr, stream);
  CHECK(mask[0] == 1);
  CHECK(mask[1] == 1);
}

TEST_CASE("string keys decline non-string probes and integer keys decline string probes",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  auto const string_keys = make_strings({"a", "b", "c"}, stream);
  sirius_dynamic_in_list_filter string_in_list{string_keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter string_small{string_keys->view(), stream, mr};
  sirius_dynamic_bloom_filter string_bloom{string_keys->view(), stream, mr};

  // A UINT64 probe shares the rep but is not a fingerprint: it must decline, not be looked up.
  auto const u64_probe   = make_unsigned<std::uint64_t>({1, 2, 3}, stream);
  auto const int64_probe = make_int64({1, 2, 3}, stream);
  for (auto const* probe : {&u64_probe, &int64_probe}) {
    CHECK(string_in_list.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(string_small.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
    CHECK(string_bloom.compute_mask((*probe)->view(), kDevice, stream, mr) == nullptr);
  }

  auto const int_keys = make_unsigned<std::uint64_t>({1, 2, 3}, stream);
  sirius_dynamic_in_list_filter int_in_list{int_keys->view(), stream, mr};
  sirius_dynamic_small_in_list_filter int_small{int_keys->view(), stream, mr};
  sirius_dynamic_bloom_filter int_bloom{int_keys->view(), stream, mr};
  auto const string_probe = make_strings({"1", "2", "3"}, stream);
  CHECK(int_in_list.compute_mask(string_probe->view(), kDevice, stream, mr) == nullptr);
  CHECK(int_small.compute_mask(string_probe->view(), kDevice, stream, mr) == nullptr);
  CHECK(int_bloom.compute_mask(string_probe->view(), kDevice, stream, mr) == nullptr);
}

TEST_CASE("string keys: an empty build column builds an empty fingerprint set",
          "[dynamic_filter][probe][key_domain][string]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto const keys                 = make_strings_from({}, stream);
  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  auto const probe = make_strings({"", "x"}, stream);
  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 0});
  CHECK(probe_mask(bloom, probe->view(), nullptr, stream) == std::vector<std::uint8_t>{0, 0});
}

//===----------------------------------------------------------------------===//
// Device conversion == host predicate (helper/numeric_carrier_rule.hpp)
//===----------------------------------------------------------------------===//

namespace {

/// Inclusive bounds of a probe carrier as __int128. numeric_limits<__int128> is not specialized
/// in strict C++ mode, so the 16-byte carrier gets bounds far outside every rep instead.
template <class Carrier>
std::pair<__int128_t, __int128_t> carrier_bounds()
{
  if constexpr (sizeof(Carrier) == 16) {
    return {-(static_cast<__int128_t>(1) << 100), static_cast<__int128_t>(1) << 100};
  } else {
    return {static_cast<__int128_t>(std::numeric_limits<Carrier>::min()),
            static_cast<__int128_t>(std::numeric_limits<Carrier>::max())};
  }
}

/// Every value a (rep, carrier) conversion could get wrong, restricted to what the carrier itself
/// can hold (a probe column can contain nothing else): the rep's min/max and their neighbours, the
/// carrier's min/max and their neighbours, the set sentinel and its neighbours, and small values.
template <class Rep, class Carrier>
std::vector<__int128_t> boundary_values()
{
  auto const [carrier_min, carrier_max] = carrier_bounds<Carrier>();
  auto const rep_min                    = static_cast<__int128_t>(std::numeric_limits<Rep>::min());
  auto const rep_max                    = static_cast<__int128_t>(std::numeric_limits<Rep>::max());
  auto const sentinel                   = static_cast<__int128_t>(sirius::set_sentinel<Rep>::value);
  std::vector<__int128_t> raw{0,
                              1,
                              -1,
                              2,
                              rep_min,
                              rep_min + 1,
                              rep_min - 1,
                              rep_max,
                              rep_max - 1,
                              rep_max + 1,
                              carrier_min,
                              carrier_min + 1,
                              carrier_max,
                              carrier_max - 1,
                              sentinel,
                              sentinel + 1,
                              sentinel - 1};
  std::vector<__int128_t> values;
  for (auto const v : raw) {
    if (v < carrier_min || v > carrier_max) { continue; }
    if (std::find(values.begin(), values.end(), v) == values.end()) { values.push_back(v); }
  }
  return values;
}

/// Uploads @p values as a column of @p type whose storage element is T (numeric or fixed-point).
template <class T>
std::unique_ptr<cudf::column> make_storage_column(std::vector<T> const& values,
                                                  cudf::data_type type,
                                                  ::cuda::stream_ref stream)
{
  auto const n = static_cast<cudf::size_type>(values.size());
  auto col =
    cudf::is_fixed_point(type)
      ? cudf::make_fixed_point_column(
          type, n, cudf::mask_state::UNALLOCATED, stream, cudf::get_current_device_resource_ref())
      : cudf::make_numeric_column(
          type, n, cudf::mask_state::UNALLOCATED, stream, cudf::get_current_device_resource_ref());
  auto const err = cudaMemcpyAsync(col->mutable_view().head<T>(),
                                   values.data(),
                                   values.size() * sizeof(T),
                                   cudaMemcpyHostToDevice,
                                   stream.get());
  REQUIRE(err == cudaSuccess);
  stream.sync();
  return col;
}

/// Builds every membership filter over the boundary values the rep holds (at @p key_type) and
/// probes all boundary values the carrier holds (at @p probe_type). The device adapter must accept
/// exactly the values the host rule `sirius::value_fits<Rep>` accepts: the exact filters' masks
/// equal the host predicate row for row, and the Bloom filter (no false negatives; a rejected
/// conversion is the only way it answers false for a stored value) is false wherever the host
/// says the value does not fit. The host layers are cross-checked against each other as well:
/// `numeric_range_fits` on a degenerate range must agree with `value_fits`.
template <class Rep, class Carrier>
void check_device_matches_host(cudf::data_type key_type,
                               cudf::data_type probe_type,
                               ::cuda::stream_ref stream)
{
  INFO("key " << static_cast<int>(key_type.id()) << " probe " << static_cast<int>(probe_type.id()));
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const values = boundary_values<Rep, Carrier>();
  // An unsigned rep probed through UINT8 has only {0, 1, 2, 254, 255}: no negatives, and its
  // sentinel (the rep's maximum) lies outside the carrier.
  REQUIRE(values.size() >= 4);

  std::vector<Rep> key_values;
  std::vector<Carrier> probe_values;
  std::vector<std::uint8_t> expected;
  auto const rep_type = sirius::op::membership_rep_type(*classify_membership_key(key_type));
  for (auto const v : values) {
    bool const fits = sirius::value_fits<Rep>(v);
    // Host layers agree: the range predicate compressed materialization uses is the same rule.
    auto const range =
      cudf::is_fixed_point(rep_type)
        ? sirius::decimal_range(v, v, static_cast<std::uint8_t>(-rep_type.scale()))
      : std::is_signed_v<Rep>
        ? sirius::signed_integer_range(
            static_cast<std::int64_t>(std::clamp<__int128_t>(v, INT64_MIN, INT64_MAX)),
            static_cast<std::int64_t>(std::clamp<__int128_t>(v, INT64_MIN, INT64_MAX)))
        : sirius::unsigned_integer_range(
            static_cast<std::uint64_t>(std::clamp<__int128_t>(v, 0, UINT64_MAX)),
            static_cast<std::uint64_t>(std::clamp<__int128_t>(v, 0, UINT64_MAX)));
    bool const clamped = !cudf::is_fixed_point(rep_type) &&
                         (v < (std::is_signed_v<Rep> ? static_cast<__int128_t>(INT64_MIN) : 0) ||
                          v > (std::is_signed_v<Rep> ? static_cast<__int128_t>(INT64_MAX)
                                                     : static_cast<__int128_t>(UINT64_MAX)));
    if (!clamped) { CHECK(sirius::numeric_range_fits(rep_type, range) == fits); }
    if (fits) { key_values.push_back(static_cast<Rep>(v)); }
    probe_values.push_back(static_cast<Carrier>(v));
    expected.push_back(fits ? 1 : 0);
  }
  REQUIRE(!key_values.empty());
  auto const keys  = make_storage_column<Rep>(key_values, key_type, stream);
  auto const probe = make_storage_column<Carrier>(probe_values, probe_type, stream);

  sirius_dynamic_in_list_filter in_list{keys->view(), stream, mr};
  REQUIRE(in_list.domain().rep == classify_membership_key(key_type)->rep);
  CHECK(probe_mask(in_list, probe->view(), nullptr, stream) == expected);
  if (key_values.size() <= sirius_dynamic_small_in_list_filter::k_max_keys) {
    sirius_dynamic_small_in_list_filter small{keys->view(), stream, mr};
    CHECK(probe_mask(small, probe->view(), nullptr, stream) == expected);
  }
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  auto const bloom_mask = probe_mask(bloom, probe->view(), nullptr, stream);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    // A stored value passes (no false negatives); a value the rep cannot hold is rejected by the
    // conversion before the Bloom lookup, exactly where the host rule says it does not fit. The
    // sentinel is the one representable value cuco cannot store, so the Bloom may answer either
    // way for it and the exact filters keep it conservatively.
    if (expected[i] == 0) {
      CHECK(bloom_mask[i] == 0);
    } else if (values[i] != static_cast<__int128_t>(sirius::set_sentinel<Rep>::value)) {
      CHECK(bloom_mask[i] == 1);
    }
  }
}

}  // namespace

TEST_CASE("device probe conversion matches the host fit rule at every carrier boundary",
          "[dynamic_filter][probe][key_domain]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  using id                        = cudf::type_id;
  auto const t = [](id i, std::int32_t scale = 0) { return cudf::data_type{i, scale}; };

  SECTION("signed reps over every signed carrier")
  {
    check_device_matches_host<std::int32_t, std::int8_t>(t(id::INT32), t(id::INT8), stream);
    check_device_matches_host<std::int32_t, std::int16_t>(t(id::INT32), t(id::INT16), stream);
    check_device_matches_host<std::int32_t, std::int32_t>(t(id::INT32), t(id::INT32), stream);
    check_device_matches_host<std::int32_t, std::int64_t>(t(id::INT32), t(id::INT64), stream);
    check_device_matches_host<std::int64_t, std::int8_t>(t(id::INT64), t(id::INT8), stream);
    check_device_matches_host<std::int64_t, std::int16_t>(t(id::INT64), t(id::INT16), stream);
    check_device_matches_host<std::int64_t, std::int32_t>(t(id::INT64), t(id::INT32), stream);
    check_device_matches_host<std::int64_t, std::int64_t>(t(id::INT64), t(id::INT64), stream);
  }
  SECTION("unsigned reps over every unsigned carrier")
  {
    check_device_matches_host<std::uint32_t, std::uint8_t>(t(id::UINT32), t(id::UINT8), stream);
    check_device_matches_host<std::uint32_t, std::uint16_t>(t(id::UINT32), t(id::UINT16), stream);
    check_device_matches_host<std::uint32_t, std::uint32_t>(t(id::UINT32), t(id::UINT32), stream);
    check_device_matches_host<std::uint32_t, std::uint64_t>(t(id::UINT32), t(id::UINT64), stream);
    check_device_matches_host<std::uint64_t, std::uint8_t>(t(id::UINT64), t(id::UINT8), stream);
    check_device_matches_host<std::uint64_t, std::uint16_t>(t(id::UINT64), t(id::UINT16), stream);
    check_device_matches_host<std::uint64_t, std::uint32_t>(t(id::UINT64), t(id::UINT32), stream);
    check_device_matches_host<std::uint64_t, std::uint64_t>(t(id::UINT64), t(id::UINT64), stream);
  }
  SECTION("decimal reps over every same-scale fixed-point carrier, including the __int128 one")
  {
    check_device_matches_host<std::int32_t, std::int32_t>(
      t(id::DECIMAL32, -2), t(id::DECIMAL32, -2), stream);
    check_device_matches_host<std::int32_t, std::int64_t>(
      t(id::DECIMAL32, -2), t(id::DECIMAL64, -2), stream);
    check_device_matches_host<std::int32_t, __int128_t>(
      t(id::DECIMAL32, -2), t(id::DECIMAL128, -2), stream);
    check_device_matches_host<std::int64_t, std::int32_t>(
      t(id::DECIMAL64, -2), t(id::DECIMAL32, -2), stream);
    check_device_matches_host<std::int64_t, std::int64_t>(
      t(id::DECIMAL64, -2), t(id::DECIMAL64, -2), stream);
    check_device_matches_host<std::int64_t, __int128_t>(
      t(id::DECIMAL64, -2), t(id::DECIMAL128, -2), stream);
  }
  SECTION("the host rule itself, on the mixed-signedness cases the kernels never take")
  {
    STATIC_REQUIRE(sirius::value_fits<std::int32_t>(std::int64_t{INT32_MAX}));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::int32_t>(std::int64_t{INT32_MAX} + 1));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::int32_t>(std::int64_t{INT32_MIN} - 1));
    STATIC_REQUIRE(sirius::value_fits<std::int64_t>(std::int8_t{-128}));
    STATIC_REQUIRE(sirius::value_fits<std::uint8_t>(std::int64_t{255}));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::uint8_t>(std::int64_t{256}));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::uint64_t>(std::int8_t{-1}));
    STATIC_REQUIRE(sirius::value_fits<std::uint64_t>(std::int64_t{INT64_MAX}));
    STATIC_REQUIRE(sirius::value_fits<std::int64_t>(std::uint64_t{INT64_MAX}));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::int64_t>(std::uint64_t{INT64_MAX} + 1));
    STATIC_REQUIRE(sirius::value_fits<std::int16_t>(std::uint8_t{255}));
    STATIC_REQUIRE(sirius::value_fits<std::int64_t>(static_cast<__int128_t>(INT64_MIN)));
    STATIC_REQUIRE_FALSE(sirius::value_fits<std::int64_t>(static_cast<__int128_t>(INT64_MIN) - 1));
    STATIC_REQUIRE(sirius::range_fits<std::int16_t>(-32768, 32767));
    STATIC_REQUIRE_FALSE(sirius::range_fits<std::int16_t>(-32768, 32768));
  }
}

namespace {

void check_bool8_prior(sirius::op::sirius_mask_applicable const& filter,
                       cudf::column_view const& probe,
                       ::cuda::stream_ref stream)
{
  auto const mr = cudf::get_current_device_resource_ref();
  auto const n  = probe.size();
  auto unhinted = filter.compute_mask(probe, nullptr, kDevice, stream, mr);
  REQUIRE(unhinted != nullptr);
  auto const plain = mask_to_host(unhinted->view(), stream);
  for (int pattern = 0; pattern < 3; ++pattern) {
    CAPTURE(pattern);
    // Prior and probe offsets deliberately differ.
    std::vector<std::uint8_t> values(static_cast<std::size_t>(n) + 7, 0);
    std::vector<bool> keep(static_cast<std::size_t>(n));
    for (cudf::size_type row = 0; row < n; ++row) {
      keep[row]       = pattern == 0 || (pattern == 1 && row % 3 == 0);
      values[row + 5] = keep[row];
    }
    auto prior_owner   = make_values(values, cudf::data_type{cudf::type_id::BOOL8}, stream);
    auto const prior   = cudf::slice(prior_owner->view(), {5, 5 + n}, stream).front();
    auto const packed  = upload_prior_mask(keep, stream);
    auto stencilled    = filter.compute_mask_if(probe, prior, kDevice, stream, mr);
    auto packed_result = filter.compute_mask(
      probe, static_cast<std::uint32_t const*>(packed.data()), kDevice, stream, mr);
    REQUIRE(stencilled != nullptr);
    REQUIRE(packed_result != nullptr);
    REQUIRE_FALSE(stencilled->nullable());
    rmm::device_uvector<cudf::size_type> counts(3, stream, mr);
    REQUIRE(
      cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(cudf::size_type), stream.get()) ==
      cudaSuccess);
    auto reference = std::make_unique<cudf::column>(unhinted->view(), stream, mr);
    sirius::op::fold_dynamic_filter_mask(
      reference->mutable_view(), prior, counts.data(), false, stream);
    sirius::op::fold_dynamic_filter_mask(
      stencilled->mutable_view(), prior, counts.data() + 1, false, stream);
    sirius::op::fold_dynamic_filter_mask(
      packed_result->mutable_view(), prior, counts.data() + 2, false, stream);
    auto expected = plain;
    for (cudf::size_type row = 0; row < n; ++row) {
      expected[row] = expected[row] && keep[row];
    }
    CHECK(mask_to_host(reference->view(), stream) == expected);
    CHECK(mask_to_host(stencilled->view(), stream) == expected);
    CHECK(mask_to_host(packed_result->view(), stream) == expected);
    std::vector<cudf::size_type> host_counts(3);
    REQUIRE(cudaMemcpyAsync(host_counts.data(),
                            counts.data(),
                            counts.size() * sizeof(cudf::size_type),
                            cudaMemcpyDeviceToHost,
                            stream.get()) == cudaSuccess);
    stream.sync();
    auto const expected_count =
      static_cast<cudf::size_type>(std::count(expected.begin(), expected.end(), 1));
    CHECK(host_counts == std::vector<cudf::size_type>(3, expected_count));
  }
}

void check_all_bool8_priors(cudf::column_view const& keys,
                            cudf::column_view const& probe,
                            ::cuda::stream_ref stream)
{
  auto const mr = cudf::get_current_device_resource_ref();
  sirius_dynamic_small_in_list_filter small{keys, stream, mr};
  sirius_dynamic_in_list_filter hash{keys, stream, mr};
  sirius_dynamic_bloom_filter bloom{keys, stream, mr};
  for (sirius::op::sirius_mask_applicable const* filter :
       std::array<sirius::op::sirius_mask_applicable const*, 3>{&small, &hash, &bloom}) {
    check_bool8_prior(*filter, probe, stream);
  }
}

}  // namespace

TEST_CASE("BOOL8 prior preserves sliced nullable key family conjunctions",
          "[dynamic_filter][probe][bool8_prior]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  SECTION("signed carriers and conservative sentinel")
  {
    auto keys = make_int32({7, 11, std::numeric_limits<std::int32_t>::min()}, stream);
    std::vector<std::int64_t> values(74);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = i % 4 == 0   ? std::numeric_limits<std::int32_t>::min()
                  : i % 4 == 1 ? 7
                  : i % 4 == 2 ? 11
                               : 5'000'000'000LL;
    }
    auto probe = make_int64(values, stream);
    std::vector<bool> valid(values.size(), true);
    for (std::size_t i = 0; i < valid.size(); i += 7) {
      valid[i] = false;
    }
    attach_validity(*probe, valid, stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {3, 73}, stream).front(), stream);
  }
  SECTION("unsigned carriers and sentinel")
  {
    auto keys  = make_values<std::uint32_t>({7, 9, std::numeric_limits<std::uint32_t>::max()},
                                           cudf::data_type{cudf::type_id::UINT32},
                                           stream);
    auto probe = make_values<std::uint64_t>({0,
                                             7,
                                             9,
                                             std::numeric_limits<std::uint32_t>::max(),
                                             std::numeric_limits<std::uint64_t>::max(),
                                             7},
                                            cudf::data_type{cudf::type_id::UINT64},
                                            stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {1, 6}, stream).front(), stream);
  }
  SECTION("narrow DATE carrier")
  {
    auto keys  = make_days({-7, 0, 9}, stream);
    auto probe = make_values<std::int16_t>(
      {99, -7, 0, 8, 9, 99}, cudf::data_type{cudf::type_id::INT16}, stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {1, 5}, stream).front(), stream);
  }
  SECTION("timestamp")
  {
    auto const type = cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
    auto keys       = make_temporal<std::int64_t>({-7, 0, 9}, type, stream);
    auto probe      = make_temporal<std::int64_t>({99, -7, 0, 8, 9, 99}, type, stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {1, 5}, stream).front(), stream);
  }
  SECTION("wide decimal range rejection")
  {
    auto keys = make_decimal<std::int32_t>({-7, 0, 9}, stream);
    auto probe =
      make_decimal<__int128_t>({99, -7, 0, static_cast<__int128_t>(1) << 100, 9, 99}, stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {1, 5}, stream).front(), stream);
  }
  SECTION("nullable strings including empty strings")
  {
    auto keys  = make_strings({"", "pear", "apple", std::nullopt}, stream);
    auto probe = make_strings({"pad", "apple", std::nullopt, "", "pear", "absent", "pad"}, stream);
    check_all_bool8_priors(
      keys->view(), cudf::slice(probe->view(), {1, 6}, stream).front(), stream);
  }
  SECTION("empty probe")
  {
    auto keys  = make_int32({7}, stream);
    auto probe = make_int32({}, stream);
    check_all_bool8_priors(keys->view(), probe->view(), stream);
  }
}

TEST_CASE("BOOL8 prior rejects malformed hints and preserves capability declines",
          "[dynamic_filter][probe][bool8_prior]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto keys                       = make_int32({7}, stream);
  auto probe                      = make_int32({7, 8}, stream);
  auto keep     = make_values<std::uint8_t>({1, 0}, cudf::data_type{cudf::type_id::BOOL8}, stream);
  auto nullable = std::make_unique<cudf::column>(keep->view(), stream, mr);
  attach_validity(*nullable, {true, true}, stream);
  sirius_dynamic_small_in_list_filter small{keys->view(), stream, mr};
  sirius_dynamic_in_list_filter hash{keys->view(), stream, mr};
  sirius_dynamic_bloom_filter bloom{keys->view(), stream, mr};
  for (sirius::op::sirius_mask_applicable const* filter :
       std::array<sirius::op::sirius_mask_applicable const*, 3>{&small, &hash, &bloom}) {
    CHECK_THROWS_AS(filter->compute_mask_if(probe->view(), probe->view(), kDevice, stream, mr),
                    std::invalid_argument);
    CHECK_THROWS_AS(filter->compute_mask_if(probe->view(), nullable->view(), kDevice, stream, mr),
                    std::invalid_argument);
    CHECK_THROWS_AS(
      filter->compute_mask_if(
        probe->view(), cudf::slice(keep->view(), {0, 1}, stream).front(), kDevice, stream, mr),
      std::invalid_argument);
    CHECK(filter->compute_mask_if(keep->view(), keep->view(), kDevice, stream, mr) == nullptr);
    CHECK(filter->compute_mask_if(probe->view(), keep->view(), 1'000'000, stream, mr) == nullptr);
  }
}

TEST_CASE("BOOL8 prior default remains a sound unhinted capability fallback",
          "[dynamic_filter][probe][bool8_prior]")
{
  class ignores_prior final : public sirius::op::sirius_mask_applicable {
   public:
    std::unique_ptr<cudf::column> compute_mask(cudf::column_view const& probe,
                                               std::uint32_t const*,
                                               int,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr) const override
    {
      return std::make_unique<cudf::column>(probe, stream, mr);
    }
  } filter;
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto probe =
    make_values<std::uint8_t>({1, 1, 0, 1, 0, 1}, cudf::data_type{cudf::type_id::BOOL8}, stream);
  check_bool8_prior(filter, probe->view(), stream);
}

TEST_CASE("BOOL8 prior probes accumulated Bloom replicas",
          "[dynamic_filter][probe][bool8_prior][multi_partition]")
{
  sirius::test::accumulation::fixture fixture;
  auto first  = fixture.make_batch(0, 0, 100);
  auto second = fixture.make_batch(0, 1000, 100);
  REQUIRE(fixture.begin({first, second}));
  fixture.contribute(first);
  fixture.contribute(second);
  fixture.publish(0, second->get_batch_id());
  auto const stream = fixture.task_stream(0);
  auto probe        = make_int32({0, 50, 99, 1000, 1099, 9999}, stream);
  check_bool8_prior(fixture.published_bloom(0), probe->view(), stream);
}

TEST_CASE("NULL-preserving membership respects prior rejection for every representation",
          "[dynamic_filter][probe][reverse_rf]")
{
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  auto keys                       = make_int64({1, 2, 3}, stream);
  auto probe                      = make_int32({1, 2, 3, 1}, stream);
  attach_validity(*probe, {true, false, false, true}, stream);
  auto prior = upload_prior_mask({true, true, false, false}, stream);
  auto check = [&](auto& filter) {
    filter.set_preserve_nulls(true);
    auto mask = filter.compute_mask(
      probe->view(), static_cast<std::uint32_t const*>(prior.data()), kDevice, stream, mr);
    REQUIRE(mask != nullptr);
    CHECK_FALSE(mask->nullable());
    CHECK(mask_to_host(mask->view(), stream) == std::vector<std::uint8_t>{1, 1, 0, 0});
    auto bool_prior =
      make_values<std::uint8_t>({1, 1, 0, 0}, cudf::data_type{cudf::type_id::BOOL8}, stream);
    auto bool_mask = filter.compute_mask_if(probe->view(), bool_prior->view(), kDevice, stream, mr);
    REQUIRE(bool_mask != nullptr);
    CHECK_FALSE(bool_mask->nullable());
    CHECK(mask_to_host(bool_mask->view(), stream) == std::vector<std::uint8_t>{1, 1, 0, 0});
    check_bool8_prior(filter, probe->view(), stream);
  };
  SECTION("Bloom")
  {
    sirius_dynamic_bloom_filter filter{keys->view(), stream, mr};
    check(filter);
  }
  SECTION("IN-list")
  {
    sirius_dynamic_in_list_filter filter{keys->view(), stream, mr};
    check(filter);
  }
  SECTION("small IN-list")
  {
    sirius_dynamic_small_in_list_filter filter{keys->view(), stream, mr};
    check(filter);
  }
}
