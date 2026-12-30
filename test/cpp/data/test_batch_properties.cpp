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

#include "catch.hpp"
#include "data/batch_properties.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "op/aggregate/gpu_aggregate_impl.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "operator/operator_test_utils.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using sirius::data::batch_properties;
using sirius::data::value_bounds;

struct env_t {
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> mgr;
  cucascade::memory::memory_space* gpu;
  cucascade::memory::memory_space* host;

  env_t()
    : mgr(sirius::test::operator_utils::initialize_memory_manager()),
      gpu(mgr->get_memory_space(cucascade::memory::Tier::GPU, 0)),
      host(mgr->get_memory_space(cucascade::memory::Tier::HOST, 0))
  {
  }
};

env_t& env()
{
  sirius::test::operator_utils::ensure_converter_registry();
  static env_t e;
  return e;
}

::cuda::stream_ref stream() { return cudf::get_default_stream(); }

template <typename T>
std::unique_ptr<cudf::column> column_of(std::vector<T> const& values,
                                        cudf::type_id id = cudf::type_id::INT64,
                                        std::optional<cudf::size_type> null_row = std::nullopt)
{
  auto const size = static_cast<cudf::size_type>(values.size());
  auto column     = cudf::make_fixed_width_column(
    cudf::data_type{id},
    size,
    null_row ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED,
    stream());
  cudaMemcpy(column->mutable_view().data<T>(),
             values.data(),
             values.size() * sizeof(T),
             cudaMemcpyHostToDevice);
  if (null_row) {
    cudf::set_null_mask(
      column->mutable_view().null_mask(), *null_row, *null_row + 1, false, stream());
    column->set_null_count(1);
  }
  return column;
}

template <typename T>
std::vector<T> host_of(cudf::column_view const& column)
{
  std::vector<T> out(static_cast<std::size_t>(column.size()));
  cudaMemcpy(out.data(), column.data<T>(), out.size() * sizeof(T), cudaMemcpyDeviceToHost);
  return out;
}

std::unique_ptr<cudf::table> table_of(std::vector<std::vector<int64_t>> const& columns)
{
  std::vector<std::unique_ptr<cudf::column>> out;
  for (auto const& c : columns) {
    out.push_back(column_of<int64_t>(c));
  }
  return std::make_unique<cudf::table>(std::move(out));
}

std::shared_ptr<cucascade::data_batch> batch_of(std::vector<std::vector<int64_t>> const& columns,
                                                sirius::data::batch_properties_ptr ordering = {})
{
  return sirius::make_data_batch(table_of(columns), *env().gpu, stream(), {}, std::move(ordering));
}

std::shared_ptr<batch_properties> ordering(std::vector<cudf::size_type> keys,
                                           std::optional<value_bounds> bounds        = std::nullopt,
                                           std::optional<value_bounds> stream_bounds = std::nullopt,
                                           bool unique                               = false)
{
  auto o  = std::make_shared<batch_properties>();
  o->keys = std::move(keys);
  if (bounds) { o->set_bounds(o->keys.front(), *bounds); }
  o->stream_bounds  = stream_bounds;
  o->leading_unique = unique;
  return o;
}

std::map<int64_t, int64_t> sums_by_key(cudf::table_view const& table)
{
  auto const keys = host_of<int64_t>(table.column(0));
  auto const sums = host_of<int64_t>(table.column(1));
  std::map<int64_t, int64_t> out;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    REQUIRE(out.emplace(keys[i], sums[i]).second);
  }
  return out;
}

}  // namespace

TEST_CASE("cuDF's sorted group-by needs only equal keys next to each other", "[batch_properties]")
{
  // Groups out of key order on both key columns: the local aggregate relies on this when the
  // ordering groups its keys without sorting all of them.
  auto keys   = table_of({{3, 3, 1, 1, 2}, {9, 9, 7, 7, 8}});
  auto values = column_of<int64_t>({1, 2, 3, 4, 5});
  cudf::groupby::groupby grouper(keys->view(), cudf::null_policy::INCLUDE, cudf::sorted::YES);
  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = values->view();
  requests[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  auto [out_keys, results] = grouper.aggregate(requests, stream());
  CHECK(host_of<int64_t>(out_keys->get_column(0).view()) == std::vector<int64_t>{3, 1, 2});
  CHECK(host_of<int64_t>(out_keys->get_column(1).view()) == std::vector<int64_t>{9, 7, 8});
  CHECK(host_of<int64_t>(results[0].results[0]->view()) == std::vector<int64_t>{3, 7, 5});
}

TEST_CASE("ascending_bounds gives an ascending integer column's first and last value",
          "[batch_properties]")
{
  using sirius::data::ascending_bounds;
  SECTION("ascending, with ties")
  {
    auto const c = column_of<int64_t>({-5, -5, 0, 7, 7, 9});
    CHECK(ascending_bounds(c->view(), stream()) == value_bounds{-5, 9});
  }
  SECTION("a narrow type")
  {
    auto const c = column_of<int32_t>({1, 2, 3}, cudf::type_id::INT32);
    CHECK(ascending_bounds(c->view(), stream()) == value_bounds{1, 3});
  }
  SECTION("a date counts days")
  {
    auto const c = column_of<int32_t>({10, 11, 400}, cudf::type_id::TIMESTAMP_DAYS);
    CHECK(ascending_bounds(c->view(), stream()) == value_bounds{10, 400});
  }
  SECTION("not ascending")
  {
    auto const c = column_of<int64_t>({1, 3, 2});
    CHECK_FALSE(ascending_bounds(c->view(), stream()));
  }
  SECTION("a NULL")
  {
    auto const c = column_of<int64_t>({1, 2, 3}, cudf::type_id::INT64, 1);
    CHECK_FALSE(ascending_bounds(c->view(), stream()));
  }
  SECTION("floating point")
  {
    auto const c = column_of<double>({1.0, 2.0}, cudf::type_id::FLOAT64);
    CHECK_FALSE(ascending_bounds(c->view(), stream()));
  }
  SECTION("no rows")
  {
    auto const c = column_of<int64_t>({});
    CHECK_FALSE(ascending_bounds(c->view(), stream()));
  }
}

TEST_CASE("remap_properties keeps the key prefix the output still holds", "[batch_properties]")
{
  auto in        = ordering({2, 0}, value_bounds{1, 5}, value_bounds{0, 9}, true);
  in->determined = {3};

  // A projection that reorders, drops column 1 and computes a new column.
  std::vector<cudf::size_type> const source{0, 2, -1, 3};
  auto out = sirius::data::remap_properties(*in, source);
  REQUIRE(out);
  CHECK(out->keys == std::vector<cudf::size_type>{1, 0});
  CHECK(out->determined == std::vector<cudf::size_type>{3});
  CHECK(out->leading_unique);
  CHECK(out->bounds_of(1) == value_bounds{1, 5});
  CHECK(out->stream_bounds == value_bounds{0, 9});

  // Dropping the second key keeps the leading one.
  std::vector<cudf::size_type> const keep_leading{2, 3};
  out = sirius::data::remap_properties(*in, keep_leading);
  REQUIRE(out);
  CHECK(out->keys == std::vector<cudf::size_type>{0});
  CHECK(out->determined == std::vector<cudf::size_type>{1});

  // Dropping the leading key loses the ordering.
  std::vector<cudf::size_type> const drop_leading{0, 1, 3};
  CHECK_FALSE(sirius::data::remap_properties(*in, drop_leading));
}

TEST_CASE("ordering_groups needs a key prefix or determined columns", "[batch_properties]")
{
  auto o        = ordering({0, 1, 2});
  o->determined = {4};
  auto groups   = [&](std::vector<cudf::size_type> g) {
    return sirius::data::ordering_groups(*o, g);
  };
  CHECK(groups({0}));
  CHECK(groups({1, 0}));
  CHECK(groups({0, 1, 2}));
  CHECK(groups({0, 4}));
  CHECK(groups({0, 1, 4}));
  CHECK_FALSE(groups({1}));     // no leading key
  CHECK_FALSE(groups({0, 2}));  // skips key 1
  CHECK_FALSE(groups({0, 3}));  // neither a key nor determined
}

TEST_CASE("verify_properties fails loudly on every wrong claim", "[batch_properties]")
{
  auto const good = table_of({{1, 2, 2, 5}, {7, 8, 8, 9}});
  auto ok         = ordering({0}, value_bounds{1, 5}, value_bounds{0, 10});
  ok->determined  = {1};
  CHECK(sirius::data::properties_hold(good->view(), *ok, stream()));
  CHECK_NOTHROW(sirius::data::verify_properties(good->view(), *ok, "test", stream()));

  auto const unsorted = table_of({{1, 3, 2}});
  CHECK_FALSE(sirius::data::properties_hold(unsorted->view(), *ordering({0}), stream()));
  CHECK_THROWS_AS(
    sirius::data::verify_properties(unsorted->view(), *ordering({0}), "test", stream()),
    std::logic_error);

  CHECK_FALSE(
    sirius::data::properties_hold(good->view(), *ordering({0}, value_bounds{2, 5}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(
    good->view(), *ordering({0}, std::nullopt, value_bounds{0, 4}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(
    good->view(), *ordering({0}, std::nullopt, std::nullopt, true), stream()));

  auto const varies      = table_of({{1, 2, 2}, {7, 8, 9}});
  auto determined        = ordering({0});
  determined->determined = {1};
  CHECK_FALSE(sirius::data::properties_hold(varies->view(), *determined, stream()));

  std::vector<std::unique_ptr<cudf::column>> with_null;
  with_null.push_back(column_of<int64_t>({1, 2, 3}, cudf::type_id::INT64, 2));
  cudf::table const nullable(std::move(with_null));
  CHECK_FALSE(sirius::data::properties_hold(nullable.view(), *ordering({0}), stream()));

  // A multi-column order compares later keys only within equal earlier keys.
  auto const lexicographic = table_of({{1, 1, 2}, {5, 6, 0}});
  CHECK(sirius::data::properties_hold(lexicographic->view(), *ordering({0, 1}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(lexicographic->view(), *ordering({1}), stream()));
}

TEST_CASE("an ordering survives clones and an in-place spill and restore", "[batch_properties]")
{
  auto const o = ordering({0}, value_bounds{1, 3});
  auto batch   = batch_of({{1, 2, 3}, {4, 5, 6}}, o);
  REQUIRE(sirius::data::ordering_of(*batch) == o);

  auto& registry = sirius::converter_registry::get();
  // The batched spill copy needs a stream other than the legacy default stream.
  rmm::cuda_stream spill_stream;
  {
    auto mut = batch->to_mutable();
    mut.convert_to<cucascade::host_data_representation>(registry, env().host, spill_stream);
  }
  CHECK(batch->to_read_only().get_memory_space()->get_tier() == cucascade::memory::Tier::HOST);
  CHECK(sirius::data::ordering_of(*batch) == o);
  {
    auto mut = batch->to_mutable();
    mut.convert_to<cucascade::gpu_table_representation>(registry, env().gpu, spill_stream);
  }
  spill_stream.synchronize();
  CHECK(sirius::data::ordering_of(*batch) == o);

  auto const ro    = batch->to_read_only();
  auto const clone = ro.clone(sirius::get_next_batch_id(), stream());
  CHECK(sirius::data::ordering_of(*clone) == o);
  CHECK(sirius::data::ordering_of(ro) == o);
}

TEST_CASE("the local grouped aggregate skips its check for an ordered batch and stamps its output",
          "[batch_properties]")
{
  auto const in = batch_of({{1, 1, 2, 3, 3, 3}, {1, 2, 3, 4, 5, 6}},
                           ordering({0}, value_bounds{1, 3}, value_bounds{0, 10}));
  auto const ro = in->to_read_only();
  auto out =
    sirius::op::gpu_aggregate_impl::local_grouped_aggregate(ro,
                                                            {0},
                                                            {cudf::aggregation::Kind::SUM},
                                                            {1},
                                                            {{}},
                                                            {},
                                                            {},
                                                            stream(),
                                                            *env().gpu,
                                                            {},
                                                            {},
                                                            {},
                                                            false,
                                                            nullptr,
                                                            true,
                                                            {.enabled = true, .verify = true});
  auto const out_view = sirius::get_cudf_table_view(*out);
  CHECK(sums_by_key(out_view) == std::map<int64_t, int64_t>{{1, 3}, {2, 3}, {3, 15}});
  auto const stamped = sirius::data::ordering_of(*out);
  REQUIRE(stamped);
  CHECK(stamped->keys == std::vector<cudf::size_type>{0});
  CHECK(stamped->leading_unique);
  CHECK(stamped->bounds_of(0) == value_bounds{1, 3});
  CHECK(stamped->stream_bounds == value_bounds{0, 10});

  // Off, nothing is read or stamped.
  auto plain = sirius::op::gpu_aggregate_impl::local_grouped_aggregate(
    ro, {0}, {cudf::aggregation::Kind::SUM}, {1}, {{}}, {}, {}, stream(), *env().gpu);
  CHECK_FALSE(sirius::data::ordering_of(*plain));

  // A claim the batch breaks fails the query under verify.
  auto const wrong    = batch_of({{3, 1, 2}, {1, 1, 1}}, ordering({0}));
  auto const wrong_ro = wrong->to_read_only();
  CHECK_THROWS_AS(
    sirius::op::gpu_aggregate_impl::local_grouped_aggregate(wrong_ro,
                                                            {0},
                                                            {cudf::aggregation::Kind::SUM},
                                                            {1},
                                                            {{}},
                                                            {},
                                                            {},
                                                            stream(),
                                                            *env().gpu,
                                                            {},
                                                            {},
                                                            {},
                                                            false,
                                                            nullptr,
                                                            true,
                                                            {.enabled = true, .verify = true}),
    std::logic_error);
}

TEST_CASE("the merge regroups only the keys where partials meet", "[batch_properties]")
{
  auto partial = [](std::vector<int64_t> keys, std::vector<int64_t> sums) {
    auto const b = value_bounds{keys.front(), keys.back()};
    return batch_of({keys, sums}, ordering({0}, b, value_bounds{0, 100}, true));
  };
  // Out of key order, with a one-row partial between two that share its key.
  std::vector<std::shared_ptr<cucascade::data_batch>> batches{partial({4, 6}, {7, 8}),
                                                              partial({1, 2, 3}, {10, 20, 30}),
                                                              partial({4}, {5}),
                                                              partial({9}, {1}),
                                                              partial({3, 4}, {1, 2})};
  std::vector<cucascade::read_only_data_batch> input;
  for (auto const& b : batches) {
    input.push_back(b->to_read_only());
  }
  std::map<int64_t, int64_t> const expected{{1, 10}, {2, 20}, {3, 31}, {4, 14}, {6, 8}, {9, 1}};

  auto merged =
    sirius::op::gpu_merge_impl::merge_grouped_aggregate(input,
                                                        1,
                                                        {cudf::aggregation::Kind::SUM},
                                                        0,
                                                        {},
                                                        stream(),
                                                        *env().gpu,
                                                        {},
                                                        {},
                                                        {.enabled = true, .verify = true});
  auto const view = sirius::get_cudf_table_view(*merged);
  CHECK(sums_by_key(view) == expected);
  CHECK(host_of<int64_t>(view.column(0)) == std::vector<int64_t>{1, 2, 3, 4, 6, 9});
  auto const stamped = sirius::data::ordering_of(*merged);
  REQUIRE(stamped);
  CHECK(stamped->leading_unique);
  CHECK(stamped->bounds_of(0) == value_bounds{1, 9});
  CHECK(stamped->stream_bounds == value_bounds{0, 100});

  auto plain = sirius::op::gpu_merge_impl::merge_grouped_aggregate(
    input, 1, {cudf::aggregation::Kind::SUM}, 0, {}, stream(), *env().gpu);
  CHECK(sums_by_key(sirius::get_cudf_table_view(*plain)) == expected);

  // Overlapping ranges take the ordinary merge.
  std::vector<std::shared_ptr<cucascade::data_batch>> overlapping{partial({1, 5}, {1, 1}),
                                                                  partial({3, 4}, {1, 1})};
  std::vector<cucascade::read_only_data_batch> overlapping_input;
  for (auto const& b : overlapping) {
    overlapping_input.push_back(b->to_read_only());
  }
  auto fallback =
    sirius::op::gpu_merge_impl::merge_grouped_aggregate(overlapping_input,
                                                        1,
                                                        {cudf::aggregation::Kind::SUM},
                                                        0,
                                                        {},
                                                        stream(),
                                                        *env().gpu,
                                                        {},
                                                        {},
                                                        {.enabled = true, .verify = true});
  CHECK(sums_by_key(sirius::get_cudf_table_view(*fallback)) ==
        std::map<int64_t, int64_t>{{1, 1}, {3, 1}, {4, 1}, {5, 1}});
}

TEST_CASE("a range partition routes sorted and unsorted batches alike", "[batch_properties]")
{
  std::vector<int64_t> keys(100);
  std::iota(keys.begin(), keys.end(), 0);
  auto const boundaries = sirius::op::gpu_partition_impl::range_boundaries(value_bounds{0, 99}, 4);
  CHECK(boundaries == std::vector<__int128_t>{25, 50, 75});

  auto const sorted =
    batch_of({keys, keys}, ordering({0}, value_bounds{0, 99}, value_bounds{0, 99}));
  auto shuffled = keys;
  std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937{7});
  auto const unsorted = batch_of({shuffled, shuffled});

  sirius::data::batch_properties_policy const policy{.enabled = true, .verify = true};
  auto const by_sorted = sirius::op::gpu_partition_impl::range_partition(
    sorted->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, policy);
  auto const by_unsorted = sirius::op::gpu_partition_impl::range_partition(
    unsorted->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, policy);
  REQUIRE(by_sorted.size() == 4);
  REQUIRE(by_unsorted.size() == 4);
  for (std::size_t p = 0; p < 4; ++p) {
    auto a = host_of<int64_t>(sirius::get_cudf_table_view(*by_sorted[p]).column(0));
    auto b = host_of<int64_t>(sirius::get_cudf_table_view(*by_unsorted[p]).column(0));
    std::ranges::sort(b);
    CHECK(a == b);
    REQUIRE(a.size() == 25);
    CHECK(a.front() == static_cast<int64_t>(25 * p));
    auto const stamped = sirius::data::ordering_of(*by_sorted[p]);
    REQUIRE(stamped);
    auto const range =
      value_bounds{static_cast<__int128_t>(25 * p), static_cast<__int128_t>(25 * p + 24)};
    CHECK(stamped->bounds_of(0) == range);
    CHECK(stamped->stream_bounds == range);
    CHECK_FALSE(sirius::data::ordering_of(*by_unsorted[p]));
  }

  // A batch of the stream's first keys leaves the later partitions empty, without key bounds.
  std::vector<int64_t> const first(keys.begin(), keys.begin() + 10);
  auto const prefix =
    batch_of({first, first}, ordering({0}, value_bounds{0, 9}, value_bounds{0, 99}));
  auto const by_prefix = sirius::op::gpu_partition_impl::range_partition(
    prefix->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, policy);
  REQUIRE(by_prefix.size() == 4);
  CHECK(sirius::data::ordering_of(*by_prefix[0])->bounds_of(0) == value_bounds{0, 9});
  for (std::size_t p = 1; p < 4; ++p) {
    auto const view    = sirius::get_cudf_table_view(*by_prefix[p]);
    auto const stamped = sirius::data::ordering_of(*by_prefix[p]);
    CHECK(view.num_rows() == 0);
    REQUIRE(stamped);
    CHECK_FALSE(stamped->bounds_of(0));
    CHECK(sirius::data::properties_hold(view, *stamped, stream()));
  }
}

TEST_CASE("range boundaries stay ascending over the widest DECIMAL128 ranges", "[batch_properties]")
{
  using sirius::op::gpu_partition_impl;
  constexpr auto e37 =
    static_cast<__int128_t>(1'000'000'000'000'000'000LL) * 1'000'000'000'000'000'000LL * 10;
  CHECK(gpu_partition_impl::range_boundaries(value_bounds{-9 * e37, 9 * e37}, 2) ==
        std::vector<__int128_t>{0});
  CHECK(gpu_partition_impl::range_boundaries(value_bounds{-6 * e37, 6 * e37}, 4) ==
        std::vector<__int128_t>{-3 * e37, 0, 3 * e37});
  constexpr auto least    = std::numeric_limits<__int128_t>::min();
  constexpr auto greatest = std::numeric_limits<__int128_t>::max();
  CHECK(gpu_partition_impl::range_boundaries(value_bounds{least, greatest}, 2) ==
        std::vector<__int128_t>{0});
  CHECK(gpu_partition_impl::range_boundaries(value_bounds{least, least}, 3) ==
        std::vector<__int128_t>{least, least});
}

TEST_CASE("a range partition's slices below a boundary at the least DECIMAL128 hold no bounds",
          "[batch_properties]")
{
  constexpr auto least = std::numeric_limits<__int128_t>::min();
  auto const boundaries =
    sirius::op::gpu_partition_impl::range_boundaries(value_bounds{least, least}, 3);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(column_of<__int128_t>({least, least}, cudf::type_id::DECIMAL128));
  auto const batch =
    sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                            *env().gpu,
                            stream(),
                            {},
                            ordering({0}, value_bounds{least, least}, value_bounds{least, least}));
  sirius::data::batch_properties_policy const policy{.enabled = true, .verify = true};
  auto const parts = sirius::op::gpu_partition_impl::range_partition(
    batch->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, policy);
  REQUIRE(parts.size() == 3);
  for (std::size_t p = 0; p < 2; ++p) {
    CHECK(sirius::get_cudf_table_view(*parts[p]).num_rows() == 0);
    auto const stamped = sirius::data::ordering_of(*parts[p]);
    REQUIRE(stamped);
    CHECK_FALSE(stamped->bounds_of(0));
    CHECK_FALSE(stamped->stream_bounds);
  }
  CHECK(sirius::get_cudf_table_view(*parts[2]).num_rows() == 2);
  CHECK(sirius::data::ordering_of(*parts[2])->stream_bounds == value_bounds{least, least});
}

TEST_CASE("a key-range exchange's partition sends NULL keys to the first worker",
          "[batch_properties]")
{
  // Keys 30, NULL, 10, 20, 40 against boundaries 20 and 40: a key equal to a boundary goes up.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(column_of<int64_t>({30, 0, 10, 20, 40}, cudf::type_id::INT64, 1));
  columns.push_back(column_of<int64_t>({0, 1, 2, 3, 4}));
  auto const batch = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(columns)), *env().gpu, stream(), {});
  auto const rows_of = [&](bool nulls_first) {
    auto const parts = sirius::op::gpu_partition_impl::range_partition(
      batch->to_read_only(), 0, {20, 40}, stream(), *env().gpu, {}, {}, nulls_first);
    std::vector<std::vector<int64_t>> rows;
    for (auto const& p : parts) {
      rows.push_back(host_of<int64_t>(sirius::get_cudf_table_view(*p).column(1)));
    }
    return rows;
  };
  CHECK(rows_of(true) == std::vector<std::vector<int64_t>>{{1, 2}, {0, 3}, {4}});
  CHECK(rows_of(false) == std::vector<std::vector<int64_t>>{{2}, {0, 3}, {1, 4}});
}

TEST_CASE("a range partition of narrow keys routes by boundaries outside their type",
          "[batch_properties]")
{
  // INT32 keys INT32_MIN, 5, INT32_MAX: a boundary below INT32_MIN holds them all, one above
  // INT32_MAX none, and casting either to 32 bits would wrap it.
  constexpr auto least    = std::numeric_limits<int32_t>::min();
  constexpr auto greatest = std::numeric_limits<int32_t>::max();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(column_of<int32_t>({least, 5, greatest}, cudf::type_id::INT32));
  columns.push_back(column_of<int64_t>({0, 1, 2}));
  auto const batch = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(columns)), *env().gpu, stream(), {});
  auto const rows_of = [&](std::vector<__int128_t> const& boundaries) {
    auto const parts = sirius::op::gpu_partition_impl::range_partition(
      batch->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, {}, true);
    std::vector<std::vector<int64_t>> rows;
    for (auto const& p : parts) {
      rows.push_back(host_of<int64_t>(sirius::get_cudf_table_view(*p).column(1)));
    }
    return rows;
  };
  auto const huge = __int128_t{std::numeric_limits<int64_t>::max()};
  CHECK(rows_of({huge}) == std::vector<std::vector<int64_t>>{{0, 1, 2}, {}});
  CHECK(rows_of({6, huge}) == std::vector<std::vector<int64_t>>{{0, 1}, {2}, {}});
  CHECK(rows_of({-huge, 6}) == std::vector<std::vector<int64_t>>{{}, {0, 1}, {2}});
  CHECK(rows_of({__int128_t{greatest} + 1, huge}) ==
        std::vector<std::vector<int64_t>>{{0, 1, 2}, {}, {}});
}

TEST_CASE("a range partition of unsigned keys routes by boundaries past the signed range",
          "[batch_properties]")
{
  // UBIGINT keys 1, 2^63 + 5 and 2^64 - 1 against boundaries 2^63 and 2^64 - 1.
  constexpr auto top = std::numeric_limits<uint64_t>::max();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(column_of<uint64_t>({1, (uint64_t{1} << 63) + 5, top}, cudf::type_id::UINT64));
  columns.push_back(column_of<int64_t>({0, 1, 2}));
  auto const batch = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(columns)), *env().gpu, stream(), {});
  auto const parts =
    sirius::op::gpu_partition_impl::range_partition(batch->to_read_only(),
                                                    0,
                                                    {__int128_t{1} << 63, __int128_t{top}},
                                                    stream(),
                                                    *env().gpu,
                                                    {},
                                                    {},
                                                    true);
  std::vector<std::vector<int64_t>> rows;
  for (auto const& p : parts) {
    rows.push_back(host_of<int64_t>(sirius::get_cudf_table_view(*p).column(1)));
  }
  CHECK(rows == std::vector<std::vector<int64_t>>{{0}, {1}, {2}});
}

TEST_CASE("a range partition past a narrow key's boundaries sends NULL keys last and keeps order",
          "[batch_properties]")
{
  auto const huge = __int128_t{std::numeric_limits<int64_t>::max()};
  sirius::data::batch_properties_policy const policy{.enabled = true, .verify = true};
  auto const rows_of = [&](auto const& parts) {
    std::vector<std::vector<int64_t>> rows;
    for (auto const& p : parts) {
      rows.push_back(host_of<int64_t>(sirius::get_cudf_table_view(*p).column(1)));
    }
    return rows;
  };

  SECTION("NULL keys go to the last partition, past the ones no key reaches")
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(column_of<int32_t>({5, 0, 7}, cudf::type_id::INT32, 1));
    columns.push_back(column_of<int64_t>({0, 1, 2}));
    auto const batch = sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(columns)), *env().gpu, stream(), {});
    auto const route = [&](std::vector<__int128_t> const& boundaries) {
      return rows_of(sirius::op::gpu_partition_impl::range_partition(
        batch->to_read_only(), 0, boundaries, stream(), *env().gpu, {}, {}, false));
    };
    CHECK(route({6, huge}) == std::vector<std::vector<int64_t>>{{0}, {2}, {1}});
    CHECK(route({huge, huge + 1}) == std::vector<std::vector<int64_t>>{{0, 2}, {}, {1}});
  }

  SECTION("a sorted batch's slices carry their bounds, an empty one none")
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(column_of<int32_t>({1, 2, 3}, cudf::type_id::INT32));
    columns.push_back(column_of<int64_t>({0, 1, 2}));
    auto const batch =
      sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                              *env().gpu,
                              stream(),
                              {},
                              ordering({0}, value_bounds{1, 3}, value_bounds{1, 3}));
    auto const parts = sirius::op::gpu_partition_impl::range_partition(
      batch->to_read_only(), 0, {2, huge}, stream(), *env().gpu, {}, policy);
    CHECK(rows_of(parts) == std::vector<std::vector<int64_t>>{{0}, {1, 2}, {}});
    REQUIRE(sirius::data::ordering_of(*parts[1]));
    CHECK(sirius::data::ordering_of(*parts[1])->bounds_of(0) == value_bounds{2, 3});
    REQUIRE(sirius::data::ordering_of(*parts[2]));
    CHECK_FALSE(sirius::data::ordering_of(*parts[2])->bounds_of(0));
    auto const all = sirius::op::gpu_partition_impl::range_partition(
      batch->to_read_only(), 0, {huge}, stream(), *env().gpu, {}, policy);
    CHECK(rows_of(all) == std::vector<std::vector<int64_t>>{{0, 1, 2}, {}});
    REQUIRE(sirius::data::ordering_of(*all[0]));
    CHECK(sirius::data::ordering_of(*all[0])->bounds_of(0) == value_bounds{1, 3});
  }
}

TEST_CASE("a hash partition keeps a proven order without checking it", "[batch_properties]")
{
  std::vector<int64_t> keys(1000);
  std::iota(keys.begin(), keys.end(), 0);
  auto const o     = ordering({0}, value_bounds{0, 999});
  auto const batch = batch_of({keys, keys}, o);
  auto const parts =
    sirius::op::gpu_partition_impl::hash_partition(batch->to_read_only(),
                                                   {0},
                                                   {},
                                                   4,
                                                   stream(),
                                                   *env().gpu,
                                                   {},
                                                   cudf::DEFAULT_HASH_SEED,
                                                   true,
                                                   {.enabled = true, .verify = true});
  for (auto const& part : parts) {
    auto const stamped = sirius::data::ordering_of(*part);
    REQUIRE(stamped == o);
    CHECK(sirius::data::properties_hold(sirius::get_cudf_table_view(*part), *stamped, stream()));
  }
}

TEST_CASE("cuDF's distinct hash join keeps the probe order", "[batch_properties][hash_join]")
{
  // The rule "a distinct hash join keeps the probe's ordering" rests on these two properties of
  // cudf::distinct_hash_join, for the inner and the left join.
  constexpr int64_t build_rows = 1 << 20;
  std::vector<int64_t> build(build_rows);
  std::iota(build.begin(), build.end(), 0);
  std::shuffle(build.begin(), build.end(), std::mt19937{11});
  // Sorted probe keys with duplicates and misses (odd keys past the build's range).
  std::vector<int64_t> probe;
  for (int64_t k = 0; k < 3 * build_rows; k += 1 + (k % 3)) {
    probe.push_back(k);
    if (k % 5 == 0) { probe.push_back(k); }
  }
  auto const build_keys = table_of({build});
  auto const probe_keys = table_of({probe});
  cudf::distinct_hash_join join(build_keys->view(), cudf::null_equality::UNEQUAL, 0.5, stream());

  auto [probe_idx, build_idx] = join.inner_join(probe_keys->view(), stream());
  std::vector<cudf::size_type> p(probe_idx->size());
  cudaMemcpy(
    p.data(), probe_idx->data(), p.size() * sizeof(cudf::size_type), cudaMemcpyDeviceToHost);
  REQUIRE(!p.empty());
  CHECK(std::ranges::is_sorted(p));
  CHECK(std::ranges::adjacent_find(p) == p.end());

  auto const left = join.left_join(probe_keys->view(), stream());
  CHECK(left->size() == probe.size());
  std::vector<cudf::size_type> b(left->size());
  cudaMemcpy(b.data(), left->data(), b.size() * sizeof(cudf::size_type), cudaMemcpyDeviceToHost);
  // Build index i belongs to probe row i: the join is in probe order.
  for (std::size_t i = 0; i < probe.size(); i += 997) {
    if (probe[i] < build_rows) {
      CHECK(build[static_cast<std::size_t>(b[i])] == probe[i]);
    } else {
      CHECK((b[i] < 0 || b[i] >= build_rows));
    }
  }
}

namespace {

std::shared_ptr<batch_properties> bounded(std::vector<std::optional<value_bounds>> columns)
{
  auto p           = std::make_shared<batch_properties>();
  p->column_bounds = std::move(columns);
  return p;
}

}  // namespace

TEST_CASE("column bounds follow the columns that pass through", "[batch_properties]")
{
  auto in           = ordering({0}, value_bounds{1, 5});
  in->column_bounds = {value_bounds{1, 5}, value_bounds{-3, 7}, std::nullopt};

  // Dropping the leading key keeps the other columns' bounds without an order.
  std::vector<cudf::size_type> const drop_leading{1, -1, 2};
  auto out = sirius::data::remap_properties(*in, drop_leading);
  REQUIRE(out);
  CHECK_FALSE(out->ordered());
  CHECK(out->bounds_of(0) == value_bounds{-3, 7});
  CHECK_FALSE(out->bounds_of(1));
  CHECK_FALSE(out->bounds_of(2));

  auto const plain = sirius::data::unordered(*in);
  REQUIRE(plain);
  CHECK_FALSE(plain->ordered());
  CHECK(plain->column_bounds == in->column_bounds);
  CHECK_FALSE(sirius::data::unordered(*ordering({0})));

  // Nothing left is no properties at all.
  std::vector<cudf::size_type> const computed{-1, 2};
  CHECK_FALSE(sirius::data::remap_properties(*in, computed));

  auto batch = batch_of({{1}}, bounded({std::nullopt}));
  CHECK_FALSE(sirius::data::properties_of(*batch));
}

TEST_CASE("max_abs_of bounds a column's magnitude when it fits 64 bits", "[batch_properties]")
{
  auto const p = bounded({value_bounds{-9, 4},
                          value_bounds{2, 3},
                          value_bounds{0, __int128_t{1} << 64},
                          value_bounds{std::numeric_limits<int64_t>::min(), 0}});
  CHECK(p->max_abs_of(0) == 9);
  CHECK(p->max_abs_of(1) == 3);
  CHECK_FALSE(p->max_abs_of(2));
  CHECK(p->max_abs_of(3) == std::uint64_t{1} << 63);
  CHECK_FALSE(p->max_abs_of(4));
}

TEST_CASE("verify_properties checks column bounds on the non-NULL values", "[batch_properties]")
{
  auto const t = table_of({{1, 5, 3}, {-2, 0, 2}});
  CHECK(sirius::data::properties_hold(
    t->view(), *bounded({value_bounds{1, 5}, value_bounds{-2, 2}}), stream()));
  CHECK(sirius::data::properties_hold(t->view(), *bounded({value_bounds{0, 10}}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(t->view(), *bounded({value_bounds{2, 5}}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(
    t->view(), *bounded({std::nullopt, value_bounds{-1, 2}}), stream()));
  CHECK_THROWS_AS(
    sirius::data::verify_properties(t->view(), *bounded({value_bounds{1, 4}}), "test", stream()),
    std::logic_error);
  CHECK_FALSE(sirius::data::properties_hold(
    t->view(), *bounded({std::nullopt, std::nullopt, value_bounds{0, 1}}), stream()));

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(column_of<int64_t>({1, 100, 3}, cudf::type_id::INT64, 1));
  columns.push_back(column_of<double>({1.0, 2.0, 3.0}, cudf::type_id::FLOAT64));
  cudf::table const mixed(std::move(columns));
  CHECK(sirius::data::properties_hold(mixed.view(), *bounded({value_bounds{1, 3}}), stream()));
  CHECK_FALSE(sirius::data::properties_hold(
    mixed.view(), *bounded({std::nullopt, value_bounds{1, 3}}), stream()));
}

TEST_CASE("a hash partition carries an unordered batch's column bounds", "[batch_properties]")
{
  std::vector<int64_t> keys(1000);
  std::iota(keys.begin(), keys.end(), 0);
  std::shuffle(keys.begin(), keys.end(), std::mt19937{3});
  auto const p     = bounded({value_bounds{0, 999}, value_bounds{-5, 1005}});
  auto const batch = batch_of({keys, keys}, p);
  auto const parts =
    sirius::op::gpu_partition_impl::hash_partition(batch->to_read_only(),
                                                   {0},
                                                   {},
                                                   4,
                                                   stream(),
                                                   *env().gpu,
                                                   {},
                                                   cudf::DEFAULT_HASH_SEED,
                                                   false,
                                                   {.enabled = true, .verify = true});
  for (auto const& part : parts) {
    auto const stamped = sirius::data::properties_of(*part);
    REQUIRE(stamped);
    CHECK_FALSE(stamped->ordered());
    CHECK(stamped->column_bounds == p->column_bounds);
  }
}

TEST_CASE("a grouped aggregate carries its keys' bounds and narrows a SUM by the batch's bounds",
          "[batch_properties]")
{
  // DECIMAL128 values the batch bounds to 64 bits, so the SUM may run over DECIMAL64.
  auto const batch_with = [](sirius::data::batch_properties_ptr properties) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(column_of<int64_t>({2, 1, 2, 3}));
    columns.push_back(column_of<__int128_t>({10, -20, 30, 40}, cudf::type_id::DECIMAL128));
    return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                   *env().gpu,
                                   stream(),
                                   {},
                                   std::move(properties));
  };
  auto const in = batch_with(bounded({value_bounds{1, 3}, value_bounds{-20, 40}}));
  auto const ro = in->to_read_only();
  auto out =
    sirius::op::gpu_aggregate_impl::local_grouped_aggregate(ro,
                                                            {0},
                                                            {cudf::aggregation::Kind::SUM},
                                                            {1},
                                                            {{}},
                                                            {},
                                                            {},
                                                            stream(),
                                                            *env().gpu,
                                                            {},
                                                            {},
                                                            {},
                                                            false,
                                                            nullptr,
                                                            true,
                                                            {.enabled = true, .verify = true});
  auto const view = sirius::get_cudf_table_view(*out);
  REQUIRE(view.num_rows() == 3);
  CHECK(view.column(1).type().id() == cudf::type_id::DECIMAL128);
  auto const keys = host_of<int64_t>(view.column(0));
  auto const sums = host_of<__int128_t>(view.column(1));
  std::map<int64_t, __int128_t> by_key;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    by_key[keys[i]] = sums[i];
  }
  CHECK(by_key == std::map<int64_t, __int128_t>{{1, -20}, {2, 40}, {3, 40}});
  auto const stamped = sirius::data::properties_of(*out);
  REQUIRE(stamped);
  CHECK(stamped->bounds_of(0) == value_bounds{1, 3});
  CHECK_FALSE(stamped->bounds_of(1));

  // A bound the batch breaks fails the query under verify.
  auto const wrong_in = batch_with(bounded({std::nullopt, value_bounds{-20, 39}}));
  auto const wrong    = wrong_in->to_read_only();
  CHECK_THROWS_AS(
    sirius::op::gpu_aggregate_impl::local_grouped_aggregate(wrong,
                                                            {0},
                                                            {cudf::aggregation::Kind::SUM},
                                                            {1},
                                                            {{}},
                                                            {},
                                                            {},
                                                            stream(),
                                                            *env().gpu,
                                                            {},
                                                            {},
                                                            {},
                                                            false,
                                                            nullptr,
                                                            true,
                                                            {.enabled = true, .verify = true}),
    std::logic_error);
}
