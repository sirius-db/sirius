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

#include "data/data_batch_utils.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_window.hpp"
#include "op/sirius_physical_window_endpoint.hpp"
#include "op/sirius_physical_window_ghost_slice.hpp"
#include "op/sirius_physical_window_index.hpp"
#include "op/window/framed.hpp"
#include "op/window/range_cut.hpp"
#include "op/window/range_index.hpp"
#include "operator/operator_test_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/error.hpp>

#include <catch.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace sirius::op;
using sirius::aggregate_id;

struct test_row {
  std::int32_t row_id;
  std::optional<std::int32_t> group;
  std::optional<std::int32_t> key;
};

std::unique_ptr<cudf::column> make_nullable_i32(
  std::vector<std::optional<std::int32_t>> const& vals,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                       static_cast<cudf::size_type>(vals.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       mr);
  std::vector<std::int32_t> raw(vals.size(), 0);
  bool any_null = false;
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (vals[i]) {
      raw[i] = *vals[i];
    } else {
      any_null = true;
    }
  }
  if (!raw.empty()) {
    REQUIRE(cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                            raw.data(),
                            raw.size() * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice,
                            stream.get()) == cudaSuccess);
  }
  if (any_null) {
    auto mask = cudf::create_null_mask(
      static_cast<cudf::size_type>(vals.size()), cudf::mask_state::ALL_VALID, stream, mr);
    cudf::size_type nulls = 0;
    for (cudf::size_type i = 0; i < static_cast<cudf::size_type>(vals.size()); ++i) {
      if (!vals[static_cast<std::size_t>(i)]) {
        cudf::set_null_mask(static_cast<cudf::bitmask_type*>(mask.data()), i, i + 1, false, stream);
        ++nulls;
      }
    }
    col->set_null_mask(std::move(mask), nulls);
  }
  stream.sync();
  return col;
}

std::unique_ptr<cudf::table> make_test_table(std::vector<test_row> const& rows,
                                             bool partitioned,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  std::vector<std::optional<std::int32_t>> ids;
  std::vector<std::optional<std::int32_t>> groups;
  std::vector<std::optional<std::int32_t>> keys;
  ids.reserve(rows.size());
  groups.reserve(rows.size());
  keys.reserve(rows.size());
  for (auto const& r : rows) {
    ids.push_back(r.row_id);
    groups.push_back(r.group);
    keys.push_back(r.key);
  }
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_nullable_i32(ids, stream, mr));
  if (partitioned) { cols.push_back(make_nullable_i32(groups, stream, mr)); }
  cols.push_back(make_nullable_i32(keys, stream, mr));
  return std::make_unique<cudf::table>(std::move(cols));
}

// Two limbs hold the exact sum of two signed 128-bit inputs. The high limb
// is the sign extension plus unsigned carry, so comparison never wraps.
auto exact_tick_sum(__int128_t left, __int128_t right)
{
  auto const low = static_cast<__uint128_t>(left) + static_cast<__uint128_t>(right);
  return std::pair{-(left < 0) - (right < 0) + (low < static_cast<__uint128_t>(left)), low};
}

auto mathematical_range_order(window_key_value const& candidate,
                              window_key_value const& requester,
                              __int128_t shift,
                              bool descending,
                              bool nulls_first)
{
  if (candidate.is_null() || requester.is_null()) {
    return nulls_first ? requester.is_null() <=> candidate.is_null()
                       : candidate.is_null() <=> requester.is_null();
  }
  auto const category = [](window_key_value const& key) {
    auto const value = std::get<__int128_t>(key.value);
    if (!cudf::is_timestamp(key.type)) { return 0; }
    auto const sentinel = key.type.id() == cudf::type_id::TIMESTAMP_DAYS
                            ? static_cast<__int128_t>(INT32_MAX)
                            : static_cast<__int128_t>(INT64_MAX);
    return (value == sentinel) - (value == -sentinel);
  };
  auto const lhs = category(candidate);
  auto const rhs = category(requester);
  auto order     = lhs <=> rhs;
  if (lhs == 0 && rhs == 0) {
    order = exact_tick_sum(std::get<__int128_t>(candidate.value), 0) <=>
            exact_tick_sum(std::get<__int128_t>(requester.value), shift);
  }
  return descending ? 0 <=> order : order;
}

// Compute exact ordered member row_ids for `frame` at row `row_idx` of `rows` (already sorted).
std::vector<std::int32_t> reference_frame_members(std::vector<test_row> const& rows,
                                                  std::size_t row_idx,
                                                  bool partitioned,
                                                  cudf::order dir,
                                                  cudf::null_order nulls,
                                                  window_frame const& frame)
{
  auto const same_grp = [&](std::size_t a, std::size_t b) {
    return !partitioned || rows[a].group == rows[b].group;
  };
  std::size_t grp_begin = row_idx;
  while (grp_begin > 0 && same_grp(grp_begin - 1, row_idx)) {
    --grp_begin;
  }
  std::size_t grp_end = row_idx + 1;
  while (grp_end < rows.size() && same_grp(grp_end, row_idx)) {
    ++grp_end;
  }

  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const kv  = [&](std::optional<std::int32_t> v) -> window_key_value {
    if (!v) { return {i32, std::monostate{}}; }
    return {i32, static_cast<__int128_t>(*v)};
  };

  if (frame.unit == frame_unit::rows) {
    auto const rel = [](frame_bound const& b) -> std::optional<std::int64_t> {
      if (std::holds_alternative<frame_unbounded>(b)) { return std::nullopt; }
      if (std::holds_alternative<frame_current_row>(b)) { return 0; }
      auto const& off = std::get<frame_row_offset>(b);
      return off.preceding ? -off.rows : off.rows;
    };
    auto const s_rel = rel(frame.start);
    auto const e_rel = rel(frame.end);
    if (s_rel && e_rel && *s_rel > *e_rel) { return {}; }
    std::int64_t const cur = static_cast<std::int64_t>(row_idx);
    std::int64_t const gb  = static_cast<std::int64_t>(grp_begin);
    std::int64_t const ge  = static_cast<std::int64_t>(grp_end);
    std::int64_t const lo  = s_rel ? std::max(gb, cur + *s_rel) : gb;
    std::int64_t const hi  = e_rel ? std::min(ge - 1, cur + *e_rel) : (ge - 1);
    std::vector<std::int32_t> members;
    for (std::int64_t j = lo; j <= hi; ++j) {
      members.push_back(rows[static_cast<std::size_t>(j)].row_id);
    }
    return members;
  }

  auto const requester   = kv(rows[row_idx].key);
  auto const descending  = dir == cudf::order::DESCENDING;
  auto const nulls_first = (nulls == cudf::null_order::BEFORE) != descending;
  auto const satisfies =
    [&](window_key_value const& candidate, frame_bound const& bound, bool start) {
      if (std::holds_alternative<frame_unbounded>(bound)) { return true; }
      auto const* off = std::get_if<frame_range_offset>(&bound);
      auto const shift =
        !off ? __int128_t{0} : (off->preceding != descending ? -off->delta : off->delta);
      auto const comparison =
        mathematical_range_order(candidate, requester, shift, descending, nulls_first);
      return start ? comparison >= 0 : comparison <= 0;
    };

  std::vector<std::int32_t> members;
  for (std::size_t j = grp_begin; j < grp_end; ++j) {
    auto const candidate = kv(rows[j].key);
    if (satisfies(candidate, frame.start, true) && satisfies(candidate, frame.end, false)) {
      members.push_back(rows[j].row_id);
    }
  }
  return members;
}

void wire_window_test_stage(sirius_physical_operator& producer,
                            sirius_physical_operator& consumer,
                            cucascade::shared_data_repository& repo)
{
  auto port  = std::make_unique<sirius_physical_operator::port>();
  port->repo = &repo;
  port->type = MemoryBarrierType::FULL;
  consumer.add_port("default", std::move(port));
  producer.add_next_port_after_sink({&consumer, "default", {}});
}

}  // namespace

namespace {

std::vector<window_key_tuple> displaced_keys(window_key_spec const& spec,
                                             cudf::data_type type,
                                             __int128_t limit)
{
  std::vector<window_key_tuple> keys;
  auto const add = [&](int group, std::optional<__int128_t> key) {
    window_key_value const group_key{cudf::data_type{cudf::type_id::INT32},
                                     static_cast<__int128_t>(group)};
    keys.push_back({group_key, key ? window_key_value{type, *key} : window_key_value{type}});
  };
  add(0, 10);
  add(0, 20);
  add(1, std::nullopt);
  add(1, std::nullopt);
  for (auto value : std::vector<__int128_t>{
         -limit - 1, -limit, -limit + 1, 70, 80, 90, 90, 90, 100, 105, limit - 1, limit}) {
    add(1, value);
  }
  add(2, 30);
  add(2, 40);
  std::sort(keys.begin(), keys.end(), [&](auto const& a, auto const& b) {
    return compare_window_keys(spec, a, b) < 0;
  });
  return keys;
}

__int128_t displaced_test_limit(cudf::type_id type)
{
  switch (type) {
    case cudf::type_id::INT8: return std::numeric_limits<std::int8_t>::max();
    case cudf::type_id::INT16: return std::numeric_limits<std::int16_t>::max();
    case cudf::type_id::INT32:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::TIMESTAMP_DAYS: return std::numeric_limits<std::int32_t>::max();
    case cudf::type_id::DECIMAL128: return std::numeric_limits<__int128_t>::max();
    default: return std::numeric_limits<std::int64_t>::max();
  }
}

}  // namespace

TEST_CASE("Ordered RANGE cuts preserve mathematical membership",
          "[window_index][window_fragments][ordered_cuts_host]")
{
  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  auto const prefix      = GENERATE(false, true);
  auto const shift       = GENERATE(-10, -1, 0, 1, 10);
  auto const type        = GENERATE(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                             cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                             cudf::data_type{cudf::type_id::DECIMAL128, -2});
  auto const dir         = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls = nulls_first != descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  auto const side  = prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  auto const limit = displaced_test_limit(type.id());
  auto const delta = prefix != descending ? shift : -shift;
  auto const temporal     = cudf::is_timestamp(type);
  auto const displacement = describe_window_range_cut(type, delta, side, dir, nulls, temporal);
  std::vector<window_key_value> keys{{type}};
  for (auto tick : std::array<__int128_t, 12>{-limit,
                                              -limit,
                                              -limit + 1,
                                              -limit + 10,
                                              -1,
                                              0,
                                              1,
                                              limit - 10,
                                              limit - 1,
                                              limit,
                                              limit,
                                              limit}) {
    keys.push_back({type, tick});
  }
  keys.push_back({type, -limit - 1});
  std::sort(keys.begin(), keys.end(), [&](auto const& a, auto const& b) {
    return mathematical_range_order(a, b, 0, descending, nulls_first) < 0;
  });
  auto const value = [&](window_key_value const& key) {
    if (key.is_null()) { return __int128_t{0}; }
    auto const ticks = std::get<__int128_t>(key.value);
    if (temporal && ticks == -limit) { return ticks - 1; }
    if (temporal && ticks == -limit - 1) { return ticks + 1; }
    return ticks;
  };

  std::size_t last_cut = 0;
  for (auto const& requester : keys) {
    auto const cut           = displacement.cut(value(requester), !requester.is_null());
    std::size_t cut_position = 0;
    for (auto const& candidate : keys) {
      auto const before = displacement.row_before_cut(value(candidate), !candidate.is_null(), cut);
      auto const order =
        mathematical_range_order(candidate, requester, shift, descending, nulls_first);
      CHECK((prefix ? before : !before) == (prefix ? order <= 0 : order >= 0));
      cut_position += before;
    }
    CHECK(cut_position >= last_cut);
    last_cut = cut_position;
  }
}

TEST_CASE("Ordered RANGE prunes owner edges with two extrema searches",
          "[window_index][window_fragments][ordered_cuts_host]")
{
  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  auto const prefix      = GENERATE(false, true);
  auto const temporal    = GENERATE(false, true);
  auto const grouped     = GENERATE(false, true);
  auto const stride      = GENERATE(1, 5, 12);
  auto const shift       = GENERATE(-30, -1, 1, 30);
  auto const type =
    cudf::data_type{temporal ? cudf::type_id::TIMESTAMP_MICROSECONDS : cudf::type_id::INT64};
  auto const direction = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls = nulls_first != descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  auto const side  = prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  using ep         = framed_window_plan::range_endpoint;
  ep const endpoint{ep::kind::offset, prefix != descending ? shift : -shift, temporal};
  auto const group = window_key_value{cudf::data_type{cudf::type_id::INT32}, __int128_t{9}};
  window_key_spec const spec{
    grouped ? std::vector<cudf::size_type>{0} : std::vector<cudf::size_type>{},
    {{grouped ? 1 : 0}, {direction}, {nulls}}};

  constexpr __int128_t inf = INT64_MAX;
  std::vector<window_key_value> keys{
    {type}, {type, -inf - 1}, {type, -inf}, {type, -inf + 1}, {type, inf - 1}, {type, inf}};
  for (__int128_t tick = -40; tick <= 40; tick += 4) {
    keys.push_back({type, tick});
    keys.push_back({type, tick});
  }
  std::stable_sort(keys.begin(), keys.end(), [&](auto const& a, auto const& b) {
    return mathematical_range_order(a, b, 0, descending, nulls_first) < 0;
  });
  auto const encode = [&](window_key_value key) {
    if (temporal && !key.is_null()) {
      auto& tick = std::get<__int128_t>(key.value);
      if (tick == -inf - 1) {
        ++tick;
      } else if (tick == -inf) {
        --tick;
      }
    }
    return grouped ? window_key_tuple{group, key} : window_key_tuple{key};
  };
  auto const n = static_cast<cudf::size_type>(keys.size());
  std::vector<window_range_descriptor> ranges;
  for (cudf::size_type start = 0; start < n; start += stride) {
    auto const count = std::min(stride, n - start);
    ranges.push_back(
      {ranges.size(), count, 0, encode(keys[start]), encode(keys[start + count - 1])});
    ranges.back().boundary_states.first_group_end = count;
  }
  auto const index = index_window_fragments(ranges, spec);
  REQUIRE(index.fragments.size() == ranges.size());

  std::size_t uploaded      = 0;
  std::size_t comparisons   = 0;
  std::size_t previous_last = 0;
  for (auto const& source : index.fragments) {
    auto const [owners, compared] = prune_window_range_owners(index, source, spec, endpoint, side);
    uploaded += owners.size();
    comparisons += compared;
    std::optional<std::size_t> first, last;
    for (auto row = source.batch * stride; row < source.batch * stride + ranges[source.batch].rows;
         ++row) {
      std::optional<std::size_t> selected;
      for (std::size_t candidate = 0; candidate < keys.size(); ++candidate) {
        auto const cmp =
          mathematical_range_order(keys[candidate], keys[row], shift, descending, nulls_first);
        if (!(prefix ? cmp <= 0 : cmp >= 0)) { continue; }
        if (prefix || !selected) { selected = candidate / stride; }
      }
      if (selected) {
        if (!first) { first = selected; }
        last = selected;
      }
    }
    if (first) {
      REQUIRE_FALSE(owners.empty());
      CHECK(owners.front().batch == *first);
      CHECK(owners.back().batch == *last);
      CHECK(owners.front().batch >= previous_last);
      previous_last = owners.back().batch;
    } else {
      CHECK(owners.empty());
    }
  }
  CHECK(uploaded <= 2 * ranges.size() - 1);
  CHECK(comparisons <= 2 * ranges.size() * std::bit_width(ranges.size()));
}

TEST_CASE("Uncut displaced RANGE agrees with mathematical membership",
          "[window][window_index][displaced_window][gpu]")
{
  auto manager           = sirius::test::operator_utils::initialize_memory_manager();
  auto& space            = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr                = sirius::test::operator_utils::get_resource_ref(space);
  auto stream            = space.acquire_stream();
  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  auto const type_id     = GENERATE(cudf::type_id::INT8,
                                cudf::type_id::INT16,
                                cudf::type_id::INT32,
                                cudf::type_id::INT64,
                                cudf::type_id::DECIMAL32,
                                cudf::type_id::DECIMAL64,
                                cudf::type_id::DECIMAL128,
                                cudf::type_id::TIMESTAMP_DAYS,
                                cudf::type_id::TIMESTAMP_NANOSECONDS);
  auto const type  = cudf::is_fixed_point(cudf::data_type{type_id}) ? cudf::data_type{type_id, -2}
                                                                    : cudf::data_type{type_id};
  auto const limit = displaced_test_limit(type_id);
  auto const direction = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls = nulls_first != descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  window_key_spec const spec{{0}, {{1}, {direction}, {nulls}}};
  auto keys = displaced_keys(spec, type, limit);
  if (cudf::is_timestamp(type)) {
    std::erase_if(keys, [&](auto const& row) {
      return row.back().value == window_key_value{type, -limit - 1}.value;
    });
  }
  std::vector<std::unique_ptr<cudf::table>> rows;
  std::vector<cudf::table_view> views;
  for (auto const& key : keys) {
    rows.push_back(make_key_needle_table(key, stream, mr));
    views.push_back(rows.back()->view());
  }
  auto const table     = cudf::concatenate(views, stream, mr);
  auto const prefix    = GENERATE(false, true);
  auto const preceding = GENERATE(false, true);
  window_frame const frame{
    frame_unit::range,
    prefix ? frame_bound{frame_unbounded{}} : frame_bound{frame_range_offset{10, preceding}},
    prefix ? frame_bound{frame_range_offset{10, preceding}} : frame_bound{frame_unbounded{}}};
  auto const plan   = plan_framed_window({keys.front().front().type, type},
                                       spec.group_columns,
                                       spec.order,
                                         {{aggregate_id::count_star, 0, frame}});
  auto const result = evaluate_framed_window(plan, table->view(), stream, mr);
  auto const side   = prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  using kind        = framed_window_plan::range_endpoint::kind;
  framed_window_plan::range_endpoint const finite{kind::offset, preceding == prefix ? -10 : 10};
  auto const local_result = evaluate_local_window_range(plan,
                                                        table->view(),
                                                        plan.frames.front().requests,
                                                        finite,
                                                        side,
                                                        sirius::pipeline::gpu_task_workspace{},
                                                        space,
                                                        stream,
                                                        mr);
  auto const local_outputs =
    sirius::op::detail::make_window_outputs(plan, local_result->release(), stream, mr);
  for (std::size_t row = 0; row < keys.size(); ++row) {
    CAPTURE(descending, nulls_first, type_id, prefix, preceding, row);
    auto const shift    = preceding != descending ? -10 : 10;
    auto const expected = std::ranges::count_if(keys, [&](auto const& candidate) {
      if (candidate.front() != keys[row].front()) { return false; }
      auto const order = mathematical_range_order(
        candidate.back(), keys[row].back(), shift, descending, nulls_first);
      return prefix ? order <= 0 : order >= 0;
    });
    auto const actual =
      extract_key_cell(result->view().column(0), static_cast<cudf::size_type>(row), stream, mr);
    REQUIRE(std::get<__int128_t>(actual.value) == expected);
    REQUIRE(extract_key_cell(
              local_outputs.front()->view(), static_cast<cudf::size_type>(row), stream, mr) ==
            actual);
  }
}

TEST_CASE("A straddling RANGE group routes a same-batch interval and remote keys",
          "[window][window_index][displaced_window][gpu]")
{
  auto manager  = sirius::test::operator_utils::initialize_memory_manager();
  auto& space   = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto const mr = space.get_default_allocator();
  auto stream   = space.acquire_stream();
  cudf::data_type const i32{cudf::type_id::INT32};
  auto const key = [&](int group, int value) -> window_key_tuple {
    return {{i32, __int128_t{group}}, {i32, __int128_t{value}}};
  };
  std::vector<window_range_descriptor> ranges{
    {0, 1, 0, key(1, 50), key(1, 50)},
    {1, 4, 0, key(7, 10), key(7, 40)},
    {2, 2, 0, key(7, 50), key(7, 60)},
    {3, 1, 0, key(8, 50), key(8, 50)},
  };
  window_key_spec const spec{{0}, {{1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}}};
  auto const side = window_endpoint_side::suffix;
  framed_window_plan::range_endpoint const endpoint{
    framed_window_plan::range_endpoint::kind::offset, -15};
  for (auto& range : ranges) {
    range.boundary_states.first_group_end = range.rows;
  }
  auto const index     = index_window_fragments(ranges, spec);
  auto const* fragment = window_fragment_at(index, 1, 0);
  REQUIRE(fragment);
  auto const candidates = prune_window_range_owners(index, *fragment, spec, endpoint, side);
  auto const route = make_window_ordered_range_route(candidates.owners, endpoint, side, stream, mr);
  REQUIRE(route.bounds->size() == 2);
  auto const orders   = make_nullable_i32({10, 20, 30, 40}, stream, mr);
  auto const outgoing = slice_window_range_requests(orders->view(),
                                                    route,
                                                    1,
                                                    spec.order.directions.front(),
                                                    spec.order.nulls.front(),
                                                    side,
                                                    5,
                                                    stream,
                                                    mr);
  REQUIRE(outgoing.size() == 2);
  CHECK(outgoing[0].owner == 1);
  CHECK(outgoing[0].first_primary_row == 5);
  REQUIRE(outgoing[0].rows->num_columns() == 1);
  using sirius::test::operator_utils::copy_column_to_host;
  CHECK(copy_column_to_host<int>(outgoing[0].rows->view().column(0), stream) == std::vector{2});
  CHECK(outgoing[1].owner == 2);
  CHECK(outgoing[1].first_primary_row == 7);
  REQUIRE(outgoing[1].rows->num_columns() == 1);
  CHECK(copy_column_to_host<int>(outgoing[1].rows->view().column(0), stream) ==
        std::vector{30, 40});

  auto const plan =
    plan_framed_window({i32, i32},
                       spec.group_columns,
                       spec.order,
                       {{aggregate_id::count_star,
                         0,
                         {frame_unit::range, frame_range_offset{15, false}, frame_unbounded{}}}});
  auto owner                            = ranges[1];
  owner.boundary_states.first_group_end = owner.rows;
  window_group_carries carries;
  carries.following = {{cudf::data_type{cudf::type_id::INT64}, __int128_t{2}}};
  std::vector<std::unique_ptr<cudf::column>> scan;
  scan.push_back(make_nullable_i32({4, 3, 2, 1}, stream, mr));
  auto const endpoints       = make_nullable_i32({10, 20}, stream, mr);
  cudf::size_type const zero = 0;
  rmm::device_scalar<cudf::size_type> valid_route(zero, stream, mr);
  auto const reply = answer_window_range_fragment(plan,
                                                  plan.frames.front().requests,
                                                  scan,
                                                  owner,
                                                  carries,
                                                  side,
                                                  orders->view(),
                                                  endpoints->view(),
                                                  0,
                                                  endpoint,
                                                  valid_route.data(),
                                                  stream,
                                                  mr);
  CHECK(valid_route.value(stream) == 0);
  CHECK(reply->num_columns() == 1);
  CHECK(copy_column_to_host<std::int64_t>(reply->view().column(0), stream) ==
        std::vector<std::int64_t>{4, 3});

  // A miss flags the reply task and keeps the gather inside the chosen fragment.
  // In the rebased scan row 5 belongs to the next fragment.
  auto const storage = make_nullable_i32({99, 10, 20, 30, 40}, stream, mr);
  auto const self    = cudf::slice(storage->view(), {1, 5}, stream).front();
  auto const remote  = cudf::column(self, stream, mr);
  for (auto probes : {self, remote.view()}) {
    rmm::device_scalar<cudf::size_type> miss(zero, stream, mr);
    auto const indices = resolve_shifted_window_range(
      orders->view(), probes, {}, 0, spec.order, endpoint, side, stream, mr, 1, miss.data());
    CHECK(copy_column_to_host<cudf::size_type>(indices->view(), stream) == std::vector{3, 4, 1, 1});
    CHECK(miss.value(stream) == 1);
  }
}

TEST_CASE("Fused integer group lookup handles inward and outward overflow",
          "[window][window_index][displaced_window][gpu]")
{
  auto manager      = sirius::test::operator_utils::initialize_memory_manager();
  auto& space       = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto const mr     = space.get_default_allocator();
  auto stream       = space.acquire_stream();
  constexpr auto lo = std::numeric_limits<std::int32_t>::min();
  constexpr auto hi = std::numeric_limits<std::int32_t>::max();
  auto const order  = make_nullable_i32({lo, lo + 4, hi - 4, hi}, stream, mr);
  auto const side   = GENERATE(window_endpoint_side::prefix, window_endpoint_side::suffix);
  auto const delta  = GENERATE(-5, 5);
  bool const prefix = side == window_endpoint_side::prefix;
  auto const rows   = try_lookup_shifted_window_group_endpoints(
    order->view(), order->view(), {}, 0, 0, -1, delta, cudf::order::ASCENDING, side, stream, mr);
  REQUIRE(rows);
  auto const expected = prefix ? (delta < 0 ? std::vector{-1, -1, 1, 1} : std::vector{1, 1, 3, 3})
                               : (delta < 0 ? std::vector{2, 2, -1, -1} : std::vector{0, 0, 2, 2});
  CHECK(sirius::test::operator_utils::copy_column_to_host<int>(rows->view(), stream) == expected);
}

TEST_CASE("Benchmark ordered RANGE owner endpoint lookup", "[.][range_endpoint_bench]")
{
  // At 64M rows each DECIMAL128 column occupies 1 GiB.
  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.gpu_bytes = std::size_t{8} << 30});
  auto& space          = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto const mr        = space.get_default_allocator();
  auto stream          = space.acquire_stream();
  auto const direction = cudf::order::ASCENDING;
  auto const side      = window_endpoint_side::suffix;
  auto const nulls     = cudf::null_order::AFTER;
  window_order const order{{0}, {direction}, {nulls}};
  using endpoint = framed_window_plan::range_endpoint;
  using cudf::size_type;
  using cudf::type_id;
  constexpr std::size_t iterations = 9;
  std::cout << "key_type,owner_rows,request_rows,spacing,distribution,owner_span,following_ticks,"
               "strategy,median_ms\n";
  auto const run = [&]<typename Rep>(char const* name, cudf::data_type type) {
    auto const make_keys = [&](size_type count, auto key_at) {
      std::vector<Rep> keys(count);
      for (size_type row = 0; row < count; ++row) {
        keys[row] = key_at(row);
      }
      auto col =
        cudf::make_fixed_width_column(type, count, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpyAsync(col->mutable_view().head(),
                              keys.data(),
                              keys.size() * sizeof(Rep),
                              cudaMemcpyHostToDevice,
                              stream.get()) == cudaSuccess);
      stream.sync();
      return col;
    };
    for (size_type const n : {1 << 20, 16 << 20, 64 << 20}) {
      auto const owner = make_keys(n, [](auto row) { return 2 * row; });
      auto const keys  = owner->view();
      for (size_type const spacing : {1, 10, 16, 100, 10000}) {
        auto const m = n / spacing;
        for (auto const& [distribution, span] : {std::pair{"uniform", n},
                                                 std::pair{"clustered", std::max(2, m / 4)},
                                                 std::pair{"repeated", 1}}) {
          // Even owner keys. Alternating exact hits and gaps both have the
          // prescribed lower-bound rank. Repeated probes use a single key.
          auto const rank = [&](size_type row) {
            return (n - span) / 2 + std::int64_t{row} * (span - 1) / (m - 1);
          };
          auto const needle = [&](size_type row) {
            auto const pos = rank(row);
            return 2 * pos - (span > 1 && pos % 2 != 0);
          };
          for (int const ticks : {0, 32768}) {
            CAPTURE(name, n, m, spacing, distribution, ticks);
            endpoint const frame{endpoint::kind::offset, -ticks};
            auto const original = make_keys(m, [&](auto row) { return needle(row) - ticks; });
            auto const raw      = original->view();
            auto const lookup   = [&] {
              return resolve_shifted_window_range(keys, raw, {}, 0, order, frame, side, stream, mr);
            };
            {
              auto const result = lookup();
              auto const rows   = sirius::test::operator_utils::copy_column_to_host<size_type>(
                result->view(), stream);
              REQUIRE(rows.size() == static_cast<std::size_t>(m));
              for (size_type row = 0; row < m; ++row) {
                if (rows[row] != rank(row)) {
                  CAPTURE(row);
                  FAIL("Expected rank " << rank(row) << ", got " << rows[row]);
                }
              }
            }
            std::array<double, iterations> samples{};
            for (auto& sample : samples) {
              auto const start  = std::chrono::steady_clock::now();
              auto const result = lookup();
              stream.sync();
              sample =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                  .count();
            }
            std::sort(samples.begin(), samples.end());
            std::cout << name << ',' << n << ',' << m << ',' << spacing << ',' << distribution
                      << ',' << span << ',' << ticks << ",typed_raw," << samples[iterations / 2]
                      << '\n';
            std::cout.flush();
          }
        }
      }
    }
  };
  run.operator()<std::int32_t>("int32", cudf::data_type{type_id::INT32});
  run.operator()<std::int64_t>("int64", cudf::data_type{type_id::INT64});
  run.operator()<std::int64_t>("decimal64", cudf::data_type{type_id::DECIMAL64, -2});
  run.operator()<__int128_t>("decimal128", cudf::data_type{type_id::DECIMAL128, -2});
  run.operator()<std::int64_t>("timestamp_us", cudf::data_type{type_id::TIMESTAMP_MICROSECONDS});
}

enum class bench_key { integer, decimal, timestamp };

void benchmark_post_sort(std::size_t batches, bench_key kind, bool sweep)
{
  auto manager                   = sirius::test::operator_utils::initialize_memory_manager(1);
  auto& space                    = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto stream                    = space.acquire_stream();
  auto mr                        = space.get_default_allocator();
  constexpr cudf::size_type rows = 1 << 21;
  bool const temporal            = kind == bench_key::timestamp;
  bool const decimal             = kind == bench_key::decimal;
  auto const width               = static_cast<cudf::size_type>(rows / batches);
  using stage                    = sirius_physical_window_endpoint;
  using sirius::test::operator_utils::copy_column_to_host;
  auto const i64    = cudf::data_type{cudf::type_id::INT64};
  auto const bigint = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto const string = sirius::logical_type::make(sirius::type_id::VARCHAR);
  window_order const order{{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
  auto const timestamp = sirius::logical_type::make(sirius::type_id::TIMESTAMP);
  auto const key_type  = temporal  ? cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}
                         : decimal ? cudf::data_type{cudf::type_id::DECIMAL64, -2}
                                   : i64;
  auto const logical   = temporal  ? timestamp
                         : decimal ? sirius::logical_type::make_decimal(18, 2)
                                   : bigint;
  auto const key_label = temporal ? "timestamp_us" : decimal ? "decimal64" : "int64";
  if (sweep || (batches == 4 && kind == bench_key::integer)) {
    std::cout << "variant,key_type,batches,iteration,warmup,route_workspace_bytes,index_ms,route_"
                 "ms,reply_ms,assembly_ms,"
                 "logical_pairs,requests,remote_requests,request_bytes,reply_bytes,"
                 "owner_bounds_uploaded,host_bound_comparisons,device_bound_searches,lookup,shift,"
                 "group_rows,cut_delta,max_remote_sources\n";
  }
  auto run = [&](std::string_view name,
                 std::string_view variant,
                 cudf::size_type shift,
                 cudf::size_type group_rows = 0,
                 int perturb                = 0,
                 bool hot                   = false) {
    // Keep the sorted relation identical when moving every interior cut.
    auto cut = [&](std::size_t b) {
      return static_cast<cudf::size_type>(b * width) + (b && b < batches ? perturb : 0);
    };
    // With displacement N every key before the gap lands on the first key
    // of the final batch, and every key in the final batch misses.
    auto key_at = [&](std::int64_t id) { return id + (hot && id >= rows - width ? rows : 0); };
    window_frame const frame{
      frame_unit::range, frame_range_offset{shift, false}, frame_unbounded{}};
    duckdb::vector<sirius::logical_type> types{logical};
    std::vector<cudf::data_type> physical_types{key_type};
    std::vector<cudf::size_type> groups;
    if (variant != "ungrouped") {
      groups.push_back(1);
      types.push_back(variant == "string" ? string : bigint);
      physical_types.push_back(variant == "string" ? cudf::data_type{cudf::type_id::STRING} : i64);
    }
    if (variant == "composite") {
      groups.push_back(2);
      types.push_back(string);
      physical_types.push_back(cudf::data_type{cudf::type_id::STRING});
    }
    auto plan =
      plan_framed_window(physical_types, groups, order, {{aggregate_id::count_star, 0, frame}});
    auto& range = std::get<framed_window_plan::offset_range_frame>(plan.frames.front().strategy);
    range.start.normalized_temporal = temporal;
    range.end.normalized_temporal   = temporal;
    auto const displaced            = select_displaced_window_frame(plan);
    REQUIRE(displaced);
    auto result_types = types;
    result_types.push_back(bigint);
    std::vector<std::shared_ptr<cucascade::data_batch>> input;
    for (std::size_t b = 0; b < batches; ++b) {
      auto const batch_rows = cut(b + 1) - cut(b);
      cudf::numeric_scalar<std::int64_t> const first(key_at(cut(b)), true, stream, mr);
      cudf::numeric_scalar<std::int64_t> const key(17, variant != "null", stream, mr);
      cudf::string_scalar const label("constant", true, stream, mr);
      std::vector<std::unique_ptr<cudf::column>> columns;
      auto ticks = cudf::sequence(batch_rows, first, stream, mr);
      if (key_type != i64) {
        columns.push_back(
          std::make_unique<cudf::column>(cudf::bit_cast(ticks->view(), key_type), stream, mr));
      } else {
        columns.push_back(std::move(ticks));
      }
      if (group_rows != 0) {
        auto const keys = cudf::bit_cast(columns.front()->view(), i64);
        cudf::numeric_scalar<std::int64_t> const size(group_rows, true, stream, mr);
        columns.push_back(
          cudf::binary_operation(keys, size, cudf::binary_operator::DIV, i64, stream, mr));
      } else if (!groups.empty()) {
        auto const& scalar = variant == "string" ? static_cast<cudf::scalar const&>(label) : key;
        columns.push_back(cudf::make_column_from_scalar(scalar, batch_rows, stream, mr));
      }
      if (variant == "composite") {
        columns.push_back(cudf::make_column_from_scalar(label, batch_rows, stream, mr));
      }
      input.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                              space,
                                              stream,
                                              sirius::telemetry::batch_telemetry_info{}));
    }
    stream.sync();
    for (int i = 0; i <= 3; ++i) {
      // The constrained run is smaller than a dense remote payload for any batch count.
      std::size_t const route_budget = !sweep && i == 3 && group_rows == 0 ? 128 * 1024 : 0;
      auto const index               = std::make_shared<window_range_index>();
      sirius_physical_window_index index_op(types, rows, {groups, order}, {}, index, plan);
      stage route(types, rows, plan, index, *displaced, stage::phase::route);
      stage reply(types, rows, plan, index, *displaced, stage::phase::reply);
      sirius_physical_window window(
        result_types, types, types.size(), plan, rows, framed_cut_mode::full_key);
      window.use_endpoint_replies(index);
      cucascade::shared_data_repository indexed, requests, replies;
      wire_window_test_stage(index_op, route, indexed);
      wire_window_test_stage(route, reply, requests);
      wire_window_test_stage(reply, window, replies);

      auto const timed = [&](auto&& operation) {
        auto const start = std::chrono::steady_clock::now();
        operation();
        stream.sync();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count();
      };
      auto const drain = [&](sirius_physical_operator& op) {
        while (auto task = op.get_next_task_input_data()) {
          task->prepare_for_processing(&space, stream);
          if (&op == &route && route_budget != 0) {
            auto const* allocator = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
            dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*task).set_workspace_reservation(
              allocator->get_allocated_bytes(stream) + route_budget);
          }
          op.sink(*op.execute(*task, stream), stream);
        }
      };
      auto const index_ms = timed([&] {
        for (std::size_t b = 0; b < batches; ++b) {
          pipelineable_operator_data task({input[b]}, b);
          task.prepare_for_processing(&space, stream);
          index_op.sink(*index_op.execute(task, stream), stream);
        }
      });
      auto const route_ms = timed([&] { drain(route); });
      std::set<std::pair<std::size_t, std::size_t>> logical_pairs;
      std::size_t self_payloads = 0;
      for (std::size_t owner = 0; owner < static_cast<std::size_t>(batches); ++owner) {
        for (auto const slot : requests.get_positions(owner)) {
          if (slot == 0) { continue; }
          auto const position = decode_window_endpoint_slot(batches, slot);
          logical_pairs.emplace(position.batch, owner);
          self_payloads += position.batch == owner;
        }
      }
      std::vector<std::size_t> fan_in(batches);
      for (auto const& [source, owner] : logical_pairs) {
        if (source != owner) { ++fan_in[owner]; }
      }
      auto const max_fan_in = *std::max_element(fan_in.begin(), fan_in.end());
      if (hot) { REQUIRE(fan_in.back() == batches - 1); }
      auto const reply_ms = timed([&] { drain(reply); });
      std::vector<std::unique_ptr<operator_data>> outputs;
      auto const assembly_ms = timed([&] {
        while (auto task = window.get_next_task_input_data()) {
          task->prepare_for_processing(&space, stream);
          outputs.push_back(window.execute(*task, stream));
        }
      });
      REQUIRE(outputs.size() == batches);
      for (std::size_t b = 0; b < batches; ++b) {
        auto const output =
          dynamic_cast<pipelineable_operator_data&>(*outputs[b]).get_read_only_batches();
        auto const table = sirius::get_cudf_table_view(output.front());
        auto const keys =
          copy_column_to_host<std::int64_t>(cudf::bit_cast(table.column(0), i64), stream);
        auto const counts = copy_column_to_host<std::int64_t>(table.column(types.size()), stream);
        auto const batch_rows = cut(b + 1) - cut(b);
        REQUIRE(table.num_rows() == batch_rows);
        auto correct = true;
        for (cudf::size_type row = 0; row < batch_rows && correct; ++row) {
          auto const id  = static_cast<std::int64_t>(cut(b) + row);
          auto const end = group_rows != 0
                             ? std::min<std::int64_t>(rows, (id / group_rows + 1) * group_rows)
                             : rows;
          auto const expected =
            hot ? (b + 1 == batches ? 0 : width) : std::max<std::int64_t>(0, end - id - shift);
          correct = keys[row] == key_at(id) && counts[row] == expected;
        }
        REQUIRE(correct);
      }
      auto const rt = route.transfers();
      auto const rp = reply.transfers();
      if (!sweep && group_rows == 0) {
        CHECK(logical_pairs.size() == 2 * batches - 1);
        CHECK(rt.owner_bounds_uploaded == 2 * batches - 1);
        if (route_budget == 0) {
          CHECK(rt.payloads == logical_pairs.size());
          CHECK(rt.remote_payloads == batches - 1);
          CHECK(rp.remote_payloads == batches - 1);
          CHECK(rt.owner_bound_searches == rt.owner_bounds_uploaded);
        } else {
          CHECK(rt.payloads > logical_pairs.size());
          CHECK(rt.owner_bound_searches > rt.owner_bounds_uploaded);
        }
        CHECK(rt.routed_bytes == (batches - 1) * shift * sizeof(std::int64_t) +
                                   self_payloads * sizeof(cudf::size_type));
      }
      auto const lookup = rt.payloads == 0 ? "none" : "typed_raw";
      std::cout << name << ',' << key_label << ',' << batches << ',' << i << ',' << (i == 0) << ','
                << route_budget << ',' << index_ms << ',' << route_ms << ',' << reply_ms << ','
                << assembly_ms << ',' << logical_pairs.size() << ',' << rt.payloads << ','
                << rt.remote_payloads << ',' << rt.routed_bytes << ',' << rp.routed_bytes << ','
                << rt.owner_bounds_uploaded << ',' << rt.owner_bound_comparisons << ','
                << rt.owner_bound_searches << ',' << lookup << ',' << shift << ',' << group_rows
                << ',' << perturb << ',' << max_fan_in << '\n';
    }
  };
  if (sweep) {
    for (auto shift :
         {1, width / 4, width - 1, width, width + 1, 4 * width, rows - 1, rows, rows + 1}) {
      run("uniform", "ungrouped", shift);
    }
    run("hot", "ungrouped", rows, 0, 0, true);
    for (int delta : {-1, 0, 1}) {
      run("cuts", "integer", 1, width, delta);
    }
  } else {
    for (std::string_view name : {"ungrouped", "integer", "string", "null", "composite"}) {
      run(name, name, 32768);
    }
    run("small_groups", "integer", 1024, 8191);
  }
}

TEST_CASE("Benchmark index through assembly for RANGE on fixed physical cuts",
          "[.][range_post_sort_bench]")
{
  auto const batches = GENERATE(4, 16, 32);
  auto const kind    = GENERATE(bench_key::integer, bench_key::decimal, bench_key::timestamp);
  benchmark_post_sort(batches, kind, false);
}

TEST_CASE("Displaced RANGE boundary and destination sensitivity", "[.][range_skew_bench]")
{
  benchmark_post_sort(16, bench_key::integer, true);
}

TEST_CASE("Ordered RANGE cuts match the predecessor and successor oracle",
          "[window][window_index][displaced_window][gpu]")
{
  auto manager          = sirius::test::operator_utils::initialize_memory_manager();
  auto& space           = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto const mr         = space.get_default_allocator();
  auto stream           = space.acquire_stream();
  bool const descending = GENERATE(false, true);
  auto const side       = GENERATE(window_endpoint_side::prefix, window_endpoint_side::suffix);
  auto const delta      = GENERATE(-40, -5, 5, 40);
  auto const type       = GENERATE(cudf::data_type{cudf::type_id::INT8},
                             cudf::data_type{cudf::type_id::INT16},
                             cudf::data_type{cudf::type_id::INT32},
                             cudf::data_type{cudf::type_id::INT64},
                             cudf::data_type{cudf::type_id::DECIMAL32, -2},
                             cudf::data_type{cudf::type_id::DECIMAL64, -2},
                             cudf::data_type{cudf::type_id::DECIMAL128, -2},
                             cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS});
  auto const direction  = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  window_key_spec const spec{{}, {{0}, {direction}, {cudf::null_order::AFTER}}};
  using kind = framed_window_plan::range_endpoint::kind;
  framed_window_plan::range_endpoint const endpoint{kind::offset, delta};
  std::vector<int> key_values{-70, -50, -50, -50, -25, -5, 0, 1, 5, 15, 15, 18, 100, 110};
  if (descending) { std::reverse(key_values.begin(), key_values.end()); }
  std::vector<window_key_tuple> keys;
  std::vector<std::unique_ptr<cudf::table>> rows;
  std::vector<cudf::table_view> views;
  for (auto const value : key_values) {
    keys.push_back({{type, static_cast<__int128_t>(value)}});
    rows.push_back(make_key_needle_table(keys.back(), stream, mr));
    views.push_back(rows.back()->view());
  }
  auto const sorted = cudf::concatenate(views, stream, mr);
  std::vector<cudf::size_type> const cuts{0, 1, 2, 3, 6, 7, 8, 12, 14};
  std::vector<window_range_descriptor> ranges;
  for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
    ranges.push_back({i, cuts[i + 1] - cuts[i], 0, keys[cuts[i]], keys[cuts[i + 1] - 1]});
  }
  for (auto& range : ranges) {
    range.boundary_states.first_group_end = range.rows;
  }
  auto const index      = index_window_fragments(ranges, spec);
  auto const chunk_rows = GENERATE(1, 2, 14);
  auto const rank       = [&](std::size_t row) {
    return static_cast<std::int64_t>(key_values[row]) * (descending ? -1 : 1);
  };
  bool const prefix = side == window_endpoint_side::prefix;
  std::vector<int> owners(keys.size(), -1);
  std::size_t uploaded    = 0;
  std::size_t comparisons = 0;
  for (std::size_t source = 0; source < ranges.size(); ++source) {
    auto const* fragment = window_fragment_at(index, source, 0);
    REQUIRE(fragment);
    auto const candidates = prune_window_range_owners(index, *fragment, spec, endpoint, side);
    auto const route =
      make_window_ordered_range_route(candidates.owners, endpoint, side, stream, mr);
    uploaded += route.owners.size();
    comparisons += candidates.host_comparisons;
    for (auto start = cuts[source]; start < cuts[source + 1]; start += chunk_rows) {
      auto const end      = std::min(start + chunk_rows, cuts[source + 1]);
      auto const chunk    = cudf::slice(sorted->view(), {start, end}, stream).front();
      auto const messages = slice_window_range_requests(chunk.column(0),
                                                        route,
                                                        source,
                                                        direction,
                                                        spec.order.nulls.front(),
                                                        side,
                                                        start - cuts[source],
                                                        stream,
                                                        mr);
      for (auto const& message : messages) {
        REQUIRE(message.first_primary_row);
        auto const begin  = *message.first_primary_row;
        auto const domain = decode_window_range_domain(ranges, index, source, message.owner, begin);
        auto const payload = message.rows->view();
        auto const count   = dense_window_range_request_rows(domain, begin, payload, stream, mr);
        auto const base    = cuts[source] + begin;
        REQUIRE(base >= start);
        REQUIRE(base + count <= end);
        auto const owner_begin = cuts[message.owner];
        auto const owner_end   = cuts[message.owner + 1];
        auto const owner_order =
          cudf::slice(sorted->view().column(0), {owner_begin, owner_end}, stream).front();
        auto const probes =
          domain.self ? cudf::slice(sorted->view().column(0), {base, base + count}, stream).front()
                      : payload.column(0);
        auto const indices = resolve_shifted_window_range(
          owner_order, probes, {}, 0, spec.order, endpoint, side, stream, mr, owner_begin);
        auto const absolute = sirius::test::operator_utils::copy_column_to_host<cudf::size_type>(
          indices->view(), stream);
        for (auto i = 0; i < count; ++i) {
          auto const row = base + i;
          REQUIRE(owners[row] == -1);
          owners[row] = message.owner;
          CHECK(extract_key_cell(probes, i, stream, mr) == keys[row].back());
          auto const q = rank(row) + (prefix ? delta : -delta);
          std::optional<cudf::size_type> match;
          for (auto r = owner_begin; r < owner_end; ++r) {
            if (prefix ? rank(r) <= q : rank(r) >= q) {
              match = r;
              if (!prefix) { break; }
            }
          }
          REQUIRE(match);
          CHECK(absolute[i] == *match);
        }
      }
    }
  }
  CHECK(uploaded <= 2 * ranges.size() - 1);
  CHECK(comparisons <= 2 * ranges.size() * std::bit_width(ranges.size()));
  std::size_t pairs = 0;
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    int previous = -1;
    for (auto row = cuts[b]; row < cuts[b + 1]; ++row) {
      auto const q = rank(row) + (prefix ? delta : -delta);
      std::optional<std::size_t> answer;
      for (std::size_t candidate = 0; candidate < key_values.size(); ++candidate) {
        if (prefix && rank(candidate) <= q) { answer = candidate; }
        if (!prefix && rank(candidate) >= q) {
          answer = candidate;
          break;
        }
      }
      auto const owner =
        answer ? std::upper_bound(cuts.begin(), cuts.end(), *answer) - cuts.begin() - 1 : -1;
      CHECK(owners[row] == owner);
      if (owners[row] >= 0 && owners[row] != previous) { ++pairs; }
      previous = owners[row];
    }
  }
  CHECK(pairs <= 2 * ranges.size() - 1);
}

TEST_CASE("Dense RANGE decodes single-row INT32 requests using their positioned domain",
          "[window_index][window_fragments][displaced_window]")
{
  auto manager   = sirius::test::operator_utils::initialize_memory_manager();
  auto& gpu      = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto stream    = gpu.acquire_stream();
  auto mr        = gpu.get_default_allocator();
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const key = [&](int v) -> window_key_tuple { return {{i32, __int128_t{v}}}; };
  std::vector<window_range_descriptor> ranges{
    {1, 3, 0, key(0), key(2)},
    {5, 2, 0, key(3), key(4)},
  };
  for (auto& range : ranges) {
    range.boundary_states.first_group_end = range.rows;
  }
  window_key_spec const spec{{}, {{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}}};
  auto const index  = index_window_fragments(ranges, spec);
  auto const self   = decode_window_range_domain(ranges, index, 0, 0, 1);
  auto const remote = decode_window_range_domain(ranges, index, 0, 1, 1);
  CHECK(self.owner.batch == 0);
  CHECK(remote.owner.batch == 1);
  // Both requests use exactly the same schema and value.
  auto const storage = make_nullable_i32({2}, stream, mr);
  cudf::table_view const payload{{storage->view()}};
  CHECK(dense_window_range_request_rows(self, 1, payload, stream, mr) == 2);
  CHECK(dense_window_range_request_rows(remote, 1, payload, stream, mr) == 1);
  CHECK_THROWS(dense_window_range_request_rows(self, 2, payload, stream, mr));
  CHECK_THROWS(decode_window_range_domain(ranges, index, 0, 1, 3));
  CHECK_THROWS(decode_window_range_domain(ranges, index, 0, 2, 0));
}

TEST_CASE("Window fragment index records only groups crossing physical cuts",
          "[window_index][window_fragments]")
{
  auto const grouped    = GENERATE(false, true);
  auto const descending = GENERATE(false, true);
  auto const i32        = cudf::data_type{cudf::type_id::INT32};
  auto const str        = cudf::data_type{cudf::type_id::STRING};
  auto const key        = [&](std::int32_t v) {
    return window_key_value{i32, static_cast<__int128_t>(descending ? -v : v)};
  };
  window_key_spec const spec{
    grouped ? std::vector<cudf::size_type>{0, 1} : std::vector<cudf::size_type>{},
    {{grouped ? 2 : 0},
     {descending ? cudf::order::DESCENDING : cudf::order::ASCENDING},
     {cudf::null_order::AFTER}}};
  std::vector<std::int32_t> const groups{0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3};
  std::vector<std::int32_t> const order{0, 1, 3, 3, 3, 3, 3, 6, 6, 7, 9, 12, 12, 16};
  auto const group_at = [&](std::size_t row) { return grouped ? groups[row] : 0; };
  auto const full_key = [&](std::size_t row) {
    auto const group = group_at(row);
    window_key_tuple result;
    if (grouped) {
      result.push_back({i32,
                        group < 2 ? window_key_value::payload_t{std::monostate{}}
                                  : window_key_value::payload_t{__int128_t{1}}});
      result.push_back({str, std::to_string(group % 2)});
    }
    result.push_back(key(order[row]));
    return result;
  };
  using fragment   = std::tuple<std::size_t, std::size_t, std::size_t>;
  auto const check = [&](std::vector<std::size_t> const& cuts) {
    CAPTURE(cuts);
    window_range_index index;
    std::vector<std::vector<fragment>> expected(4);
    // Deliberately publish ranges in reverse order and skip repository positions.
    for (std::size_t b = cuts.size() - 1; b-- > 0;) {
      auto const start = cuts[b];
      auto const end   = cuts[b + 1];
      window_range_descriptor descriptor{3 * b + 1,
                                         static_cast<cudf::size_type>(end - start),
                                         0,
                                         full_key(start),
                                         full_key(end - 1)};
      auto& edges = descriptor.boundary_states;
      for (auto first = start; first < end;) {
        auto const group = group_at(first);
        auto last        = first + 1;
        while (last < end && group_at(last) == group) {
          ++last;
        }
        if (first == start) { edges.first_group_end = last - start; }
        if (last == end) { edges.last_group_begin = first - start; }
        if ((first > 0 && group_at(first - 1) == group) ||
            (last < order.size() && group_at(last) == group)) {
          expected[group].emplace_back(b, first - start, last - start);
        }
        first = last;
      }
      if (edges.first_group_end != descriptor.rows) {
        descriptor.inner_order_keys.emplace(key(order[start + edges.first_group_end - 1]),
                                            key(order[start + edges.last_group_begin]));
      }
      auto stale  = descriptor;
      stale.bytes = 1;
      index.record(std::move(stale));
      index.record(std::move(descriptor));
    }
    index.finalize(&spec);
    auto const& view = index.fragments();
    index.finalize(&spec);
    CHECK(&view == &index.fragments());
    REQUIRE(view.batches.size() + 1 == cuts.size());
    auto n_fragments = std::size_t{0};
    for (auto& group : expected) {
      std::reverse(group.begin(), group.end());
      auto const first = n_fragments;
      n_fragments += group.size();
      REQUIRE(n_fragments <= view.fragments.size());
      for (std::size_t i = 0; i < group.size(); ++i) {
        auto const [b, begin, end] = group[i];
        auto const& actual         = view.fragments[first + i];
        CHECK(actual.batch == b);
        CHECK(actual.begin == begin);
        CHECK(actual.end == end);
        CHECK(actual.first_order == key(order[cuts[b] + begin]));
        CHECK(actual.last_order == key(order[cuts[b] + end - 1]));
        CHECK(actual.sequence_begin == first);
        CHECK(actual.sequence_end == n_fragments);
      }
    }
    CHECK(view.fragments.size() == n_fragments);
    for (std::size_t b = 0; b < view.batches.size(); ++b) {
      auto const& batch = view.batches[b];
      CHECK(index.descriptors()[b].position == 3 * b + 1);
      CHECK(index.descriptors()[b].bytes == 0);
      CHECK(batch.fragment_end - batch.fragment_begin <= 2);
      std::vector<int> covered(cuts[b + 1] - cuts[b]);
      for (auto i = batch.fragment_begin; i < batch.fragment_end; ++i) {
        auto const& frag = view.fragments[i];
        REQUIRE(frag.batch == b);
        for (auto row = frag.begin; row < frag.end; ++row) {
          ++covered.at(row);
        }
      }
      for (auto row = batch.contained_begin; row < batch.contained_end; ++row) {
        ++covered.at(row);
      }
      CHECK(std::all_of(covered.begin(), covered.end(), [](int count) { return count == 1; }));
    }
    CHECK(n_fragments <= 2 * (cuts.size() > 1 ? cuts.size() - 2 : 0));
  };
  check({0});
  check({0, order.size()});
  for (std::size_t cut = 1; cut < order.size(); ++cut) {
    check({0, cut, order.size()});
  }
  check({0, 2, 4, 6, 10, order.size()});
  check({0, 3, 8, 9, order.size()});
}

TEST_CASE("Constant partition keys preserve cut displaced RANGE results",
          "[window][window_index][displaced_window][range_control]")
{
  int device_count{};
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    SKIP("Requires a CUDA device");
  }
  enum class partition { absent, integer, string, null, adjacent, adjacent_overflow };
  auto const grouping = GENERATE(partition::absent,
                                 partition::integer,
                                 partition::string,
                                 partition::null,
                                 partition::adjacent,
                                 partition::adjacent_overflow);
  bool const adjacent = grouping == partition::adjacent || grouping == partition::adjacent_overflow;
  auto const prefix   = GENERATE(false, true);
  auto const descending = GENERATE(false, true);
  auto const shift      = GENERATE(2, 100);
  CAPTURE(static_cast<int>(grouping), prefix, descending, shift);
  auto manager       = sirius::test::operator_utils::initialize_memory_manager(1);
  auto& space        = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto stream        = space.acquire_stream();
  auto mr            = space.get_default_allocator();
  using stage        = sirius_physical_window_endpoint;
  auto const i32     = cudf::data_type{cudf::type_id::INT32};
  auto const integer = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto const bigint  = sirius::logical_type::make(sirius::type_id::BIGINT);
  duckdb::vector<sirius::logical_type> types{integer, integer, integer};
  std::vector<cudf::data_type> cudf_types{i32, i32, i32};
  std::vector<cudf::size_type> groups;
  if (grouping != partition::absent) {
    groups.push_back(3);
    auto const string_group = grouping == partition::string;
    types.push_back(string_group ? sirius::logical_type::make(sirius::type_id::VARCHAR) : integer);
    cudf_types.push_back(string_group ? cudf::data_type{cudf::type_id::STRING} : i32);
  }
  window_order const order{{1},
                           {descending ? cudf::order::DESCENDING : cudf::order::ASCENDING},
                           {cudf::null_order::AFTER}};
  window_frame const frame =
    prefix ? window_frame{frame_unit::range, frame_unbounded{}, frame_range_offset{shift, true}}
           : window_frame{frame_unit::range, frame_range_offset{shift, false}, frame_unbounded{}};
  auto const plan =
    plan_framed_window(cudf_types,
                       groups,
                       order,
                       {{aggregate_id::count_star, 0, frame}, {aggregate_id::sum, 2, frame}});
  auto const displaced = select_displaced_window_frame(plan);
  REQUIRE(displaced);
  std::vector<std::int32_t> keys{0, 1, 3, 3, 3, 3, 3, 6, 6, 7, 9, 12, 12, 16};
  if (descending) {
    for (auto& key : keys) {
      key = -key;
    }
  }
  bool const overflow = grouping == partition::adjacent_overflow && shift == 2;
  if (overflow) {
    keys[prefix ? 3 : 7] = prefix != descending ? std::numeric_limits<std::int32_t>::min()
                                                : std::numeric_limits<std::int32_t>::max();
  }
  std::vector<std::optional<std::int32_t>> values;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    values.emplace_back(row % 4 == 0 ? std::nullopt
                                     : std::optional<std::int32_t>(1 + (17 * row + 3) % 97));
  }
  std::array<cudf::size_type, 6> const cuts{0, 2, overflow && prefix ? 5 : 4, 6, 10, 14};
  std::array<std::optional<std::int32_t>, 14> const group_ids{
    0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3};
  auto const index = std::make_shared<window_range_index>();
  sirius_physical_window_index index_op(types, keys.size(), {groups, order}, {}, index, plan);
  stage route(types, keys.size(), plan, index, *displaced, stage::phase::route);
  stage reply(types, keys.size(), plan, index, *displaced, stage::phase::reply);
  auto result_types = types;
  result_types.insert(result_types.end(), {bigint, bigint});
  sirius_physical_window window(
    result_types, types, types.size(), plan, keys.size(), framed_cut_mode::full_key);
  window.use_endpoint_replies(index);
  struct route_repository : cucascade::shared_data_repository {
    int payloads_before_failure = -1;
    void add_data_batch_at_position_unlocked(std::shared_ptr<cucascade::data_batch> const& batch,
                                             std::size_t position,
                                             std::size_t partition) override
    {
      if (payloads_before_failure >= 0 && position != 0 && payloads_before_failure-- == 0) {
        throw rmm::out_of_memory("injected route publication failure");
      }
      cucascade::shared_data_repository::add_data_batch_at_position_unlocked(
        batch, position, partition);
    }
  } requests;
  cucascade::shared_data_repository indexed, replies;
  wire_window_test_stage(index_op, route, indexed);
  wire_window_test_stage(route, reply, requests);
  wire_window_test_stage(reply, window, replies);
  auto const execute = [&](sirius_physical_operator& op, operator_data& input, bool publish) {
    input.prepare_for_processing(&space, stream);
    auto output = op.execute(input, stream);
    if (publish) { op.sink(*output, stream); }
    return output;
  };
  for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
    auto const begin = cuts[b];
    auto const end   = cuts[b + 1];
    std::vector<std::optional<std::int32_t>> ids;
    for (auto row = begin; row < end; ++row) {
      ids.emplace_back(row);
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_nullable_i32(ids, stream, mr));
    columns.push_back(make_nullable_i32({keys.begin() + begin, keys.begin() + end}, stream, mr));
    columns.push_back(
      make_nullable_i32({values.begin() + begin, values.begin() + end}, stream, mr));
    if (grouping == partition::string) {
      cudf::string_scalar const key("constant", true, stream, mr);
      columns.push_back(cudf::make_column_from_scalar(key, end - begin, stream, mr));
    } else if (adjacent) {
      columns.push_back(
        make_nullable_i32({group_ids.begin() + begin, group_ids.begin() + end}, stream, mr));
    } else if (grouping != partition::absent) {
      cudf::numeric_scalar<std::int32_t> const key(7, grouping != partition::null, stream, mr);
      columns.push_back(cudf::make_column_from_scalar(key, end - begin, stream, mr));
    }
    auto batch = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                         space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
    pipelineable_operator_data input({batch}, 2 * b + 1);
    execute(index_op, input, true);
  }
  std::size_t routed_batch = 0;
  while (auto input = route.get_next_task_input_data()) {
    if (routed_batch == 3 && shift == 2 && !adjacent) {
      auto const before                = route.transfers().payloads;
      requests.payloads_before_failure = 1;
      REQUIRE_THROWS_AS(execute(route, *input, true), rmm::out_of_memory);
      CHECK(route.transfers().payloads == before + 1);
      dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*input).set_workspace_reservation(1024 *
                                                                                            1024);
    }
    execute(route, *input, true);
    ++routed_batch;
  }
  auto const ranges = index->descriptors();
  REQUIRE(ranges.size() + 1 == cuts.size());
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    CHECK(ranges[b].position == 2 * b + 1);
    CHECK(ranges[b].rows == cuts[b + 1] - cuts[b]);
    auto const& key = ranges[b].first_key;
    REQUIRE(key.size() == groups.size() + 1);
    if (grouping == partition::integer) { CHECK(std::get<__int128_t>(key[0].value) == 7); }
    if (grouping == partition::string) { CHECK(std::get<std::string>(key[0].value) == "constant"); }
    if (grouping == partition::null) {
      CHECK(std::holds_alternative<std::monostate>(key[0].value));
    }
  }
  auto const& fragments = index->fragments();
  REQUIRE(fragments.batches.size() == ranges.size());
  for (auto const& fragment : fragments.fragments) {
    auto const begin = cuts[fragment.batch] + fragment.begin;
    auto const end   = cuts[fragment.batch] + fragment.end;
    CHECK(std::get<__int128_t>(fragment.first_order.value) == keys.at(begin));
    CHECK(std::get<__int128_t>(fragment.last_order.value) == keys.at(end - 1));
  }
  if (adjacent) {
    CHECK(fragments.fragments.size() == 7);
    CHECK(fragments.batches[1].contained_begin == fragments.batches[1].contained_end);
    CHECK(fragments.batches[3].contained_end - fragments.batches[3].contained_begin == 1);
  } else {
    REQUIRE(fragments.fragments.size() == ranges.size());
    for (auto const& f : fragments.fragments) {
      CHECK(f.sequence_begin == 0);
      CHECK(f.sequence_end == ranges.size());
    }
  }
  // Decode the actual traffic. In particular a single INT32 remote key must
  // not be interpreted as a self interval length.
  std::vector<int> actual_owner(keys.size(), -1);
  auto const rank_key = [&](std::size_t row) {
    return static_cast<std::int64_t>(keys[row]) * (descending ? -1 : 1);
  };
  auto const same_group = [&](std::size_t lhs, std::size_t rhs) {
    return !adjacent || group_ids[lhs] == group_ids[rhs];
  };
  for (std::size_t owner = 0; owner < ranges.size(); ++owner) {
    for (auto slot : requests.get_positions(owner)) {
      if (slot == 0) { continue; }
      auto const [source, start] = decode_window_endpoint_slot(ranges.size(), slot);
      auto const batch           = requests.get_data_batch_by_position(slot, owner)->to_read_only();
      batch.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
      auto const payload = sirius::get_cudf_table_view(batch);
      auto const domain  = decode_window_range_domain(ranges, fragments, source, owner, start);
      auto const rows    = dense_window_range_request_rows(domain, start, payload, stream, mr);
      for (auto i = 0; i < rows; ++i) {
        auto const row = cuts[source] + start + i;
        REQUIRE(actual_owner.at(row) == -1);
        actual_owner[row] = owner;
        if (!domain.self) {
          CHECK(std::get<__int128_t>(extract_key_cell(payload.column(0), i, stream, mr).value) ==
                keys[row]);
        }
      }
    }
  }
  for (std::size_t row = 0; row < keys.size(); ++row) {
    auto const bound = rank_key(row) + (prefix ? -shift : shift);
    std::optional<std::size_t> answer;
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (!same_group(row, i)) { continue; }
      if (prefix && rank_key(i) <= bound) { answer = i; }
      if (!prefix && rank_key(i) >= bound) {
        answer = i;
        break;
      }
    }
    auto const source  = std::upper_bound(cuts.begin(), cuts.end(), row) - cuts.begin() - 1;
    int expected_owner = -1;
    if (answer && window_fragment_at(fragments, source, row - cuts[source])) {
      expected_owner = std::upper_bound(cuts.begin(), cuts.end(), *answer) - cuts.begin() - 1;
    }
    CHECK(actual_owner[row] == expected_owner);
  }
  while (auto input = reply.get_next_task_input_data()) {
    execute(reply, *input, true);
  }
  auto const route_stats = route.transfers();
  auto const reply_stats = reply.transfers();
  UNSCOPED_INFO("route payloads/remote/bytes: "
                << route_stats.payloads << '/' << route_stats.remote_payloads << '/'
                << route_stats.routed_bytes
                << " reply payloads/remote/bytes: " << reply_stats.payloads << '/'
                << reply_stats.remote_payloads << '/' << reply_stats.routed_bytes);
  if (shift == 2) {
    CHECK(route_stats.remote_payloads > 0);
    CHECK(reply_stats.remote_payloads > 0);
  } else {
    CHECK(route_stats.payloads == 0);
    CHECK(reply_stats.payloads == 0);
  }
  std::vector<bool> seen(keys.size());
  while (auto input = window.get_next_task_input_data()) {
    auto output        = execute(window, *input, false);
    auto const batches = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
    auto const table   = sirius::get_cudf_table_view(batches.front());
    for (cudf::size_type pos = 0; pos < table.num_rows(); ++pos) {
      auto const id  = extract_key_cell(table.column(0), pos, stream, mr);
      auto const row = static_cast<std::size_t>(std::get<__int128_t>(id.value));
      REQUIRE(row < keys.size());
      CHECK_FALSE(seen[row]);
      seen[row] = true;
      CAPTURE(row);
      // Compare candidates directly in logical order, using widened arithmetic for translation.
      auto const bound            = rank_key(row) + (prefix ? -shift : shift);
      std::int64_t expected_count = 0;
      std::optional<std::int64_t> expected_sum;
      for (std::size_t candidate = 0; candidate < keys.size(); ++candidate) {
        if (!same_group(row, candidate)) { continue; }
        auto const key = rank_key(candidate);
        if (!(prefix ? key <= bound : key >= bound)) { continue; }
        ++expected_count;
        if (values[candidate]) { expected_sum = expected_sum.value_or(0) + *values[candidate]; }
      }
      auto const count = extract_key_cell(table.column(types.size()), pos, stream, mr);
      auto const sum   = extract_key_cell(table.column(types.size() + 1), pos, stream, mr);
      CHECK(std::get<__int128_t>(count.value) == expected_count);
      if (expected_sum) {
        CHECK(std::get<__int128_t>(sum.value) == *expected_sum);
      } else {
        CHECK(std::holds_alternative<std::monostate>(sum.value));
      }
    }
  }
  CHECK(std::all_of(seen.begin(), seen.end(), [](bool present) { return present; }));
}

TEST_CASE("Timestamp RANGE cuts survive positioned routing and replies",
          "[window][window_index][displaced_window][ordered_cuts_gpu]")
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { SKIP("Requires CUDA"); }
  auto manager              = sirius::test::operator_utils::initialize_memory_manager(1);
  auto& space               = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto stream               = space.acquire_stream();
  auto const mr             = space.get_default_allocator();
  using stage               = sirius_physical_window_endpoint;
  auto const descending     = GENERATE(false, true);
  auto const nulls_first    = GENERATE(false, true);
  auto const prefix         = GENERATE(false, true);
  auto const preceding      = GENERATE(false, true);
  auto const grouped        = GENERATE(false, true);
  auto const has_infinities = GENERATE(false, true);
  auto const has_nulls      = GENERATE(false, true);
  auto const split          = GENERATE(false, true);
  auto const direction      = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls = nulls_first != descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  auto const i32   = cudf::data_type{cudf::type_id::INT32};
  auto const ts    = cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
  auto const integer   = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto const bigint    = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto const hugeint   = sirius::logical_type::make(sirius::type_id::HUGEINT);
  auto const timestamp = sirius::logical_type::make(sirius::type_id::TIMESTAMP);
  std::vector<cudf::size_type> const groups =
    grouped ? std::vector<cudf::size_type>{0} : std::vector<cudf::size_type>{};
  window_order const order{{1}, {direction}, {nulls}};
  window_key_spec const spec{groups, order};
  auto const frame =
    prefix ? window_frame{frame_unit::range, frame_unbounded{}, frame_range_offset{10, preceding}}
           : window_frame{frame_unit::range, frame_range_offset{10, preceding}, frame_unbounded{}};
  auto plan =
    plan_framed_window({i32, ts, i32},
                       groups,
                       order,
                       {{aggregate_id::count_star, 0, frame}, {aggregate_id::sum, 2, frame}});
  auto& range = std::get<framed_window_plan::offset_range_frame>(plan.frames.front().strategy);
  range.start.normalized_temporal = true;
  range.end.normalized_temporal   = true;
  auto const displaced            = select_displaced_window_frame(plan);
  REQUIRE(displaced);

  std::vector<window_key_value> keys;
  constexpr __int128_t inf = INT64_MAX;
  for (auto tick : std::array<__int128_t, 11>{
         -inf, -inf, -inf - 1, -inf + 1, -inf + 10, 0, 20, inf - 10, inf - 1, inf, inf}) {
    if (has_infinities || (tick != -inf && tick != inf)) { keys.push_back({ts, tick}); }
  }
  if (has_nulls) {
    keys.push_back({ts});
    keys.push_back({ts});
  }
  std::stable_sort(keys.begin(), keys.end(), [&](auto const& a, auto const& b) {
    return mathematical_range_order(a, b, 0, descending, nulls_first) < 0;
  });
  auto const n = static_cast<cudf::size_type>(keys.size());
  duckdb::vector<sirius::logical_type> const types{integer, timestamp, integer};
  auto const index = std::make_shared<window_range_index>();
  sirius_physical_window_index index_op(types, n, spec, {}, index, plan);
  stage route(types, n, plan, index, *displaced, stage::phase::route);
  stage reply(types, n, plan, index, *displaced, stage::phase::reply);
  sirius_physical_window window({integer, timestamp, integer, bigint, hugeint},
                                types,
                                types.size(),
                                plan,
                                n,
                                framed_cut_mode::full_key);
  window.use_endpoint_replies(index);
  cucascade::shared_data_repository indexed, requests, replies;
  wire_window_test_stage(index_op, route, indexed);
  wire_window_test_stage(route, reply, requests);
  wire_window_test_stage(reply, window, replies);

  std::vector<std::unique_ptr<cudf::table>> owners;
  std::vector<cudf::table_view> rows;
  for (cudf::size_type id = 0; id < n; ++id) {
    auto encoded = keys[id];
    if (!encoded.is_null()) {
      auto& value = std::get<__int128_t>(encoded.value);
      if (value == -inf) {
        --value;
      } else if (value == -inf - 1) {
        ++value;
      }
    }
    owners.push_back(make_key_needle_table(
      window_key_tuple{{i32, __int128_t{7}},
                       encoded,
                       id % 3 == 0 ? window_key_value{i32} : window_key_value{i32, __int128_t{id}}},
      stream,
      mr));
    rows.push_back(owners.back()->view());
  }
  std::vector<cudf::size_type> starts;
  auto const stride = split ? 1 : 3;
  for (cudf::size_type start = 0; start < n; start += stride) {
    starts.push_back(start);
    auto const end = std::min(start + stride, n);
    auto table     = cudf::concatenate({rows.begin() + start, rows.begin() + end}, stream, mr);
    auto batch     = sirius::make_data_batch(std::move(table), space, stream, {});
    pipelineable_operator_data input({std::move(batch)}, starts.size() - 1);
    input.prepare_for_processing(&space, stream);
    index_op.sink(*index_op.execute(input, stream), stream);
  }
  while (auto input = route.get_next_task_input_data()) {
    input->prepare_for_processing(&space, stream);
    route.sink(*route.execute(*input, stream), stream);
  }
  auto const stats = route.transfers();
  CHECK(stats.owner_bounds_uploaded <= 2 * starts.size() - 1);
  CHECK(stats.owner_bound_searches == stats.owner_bounds_uploaded);
  CHECK(stats.owner_bound_comparisons <= 2 * starts.size() * std::bit_width(starts.size()));
  auto const ranges = index->descriptors();
  std::vector<int> destinations(n, -1);
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    for (auto slot : requests.get_positions(b)) {
      if (slot == 0) { continue; }
      auto const [source, offset] = decode_window_endpoint_slot(ranges.size(), slot);
      auto const request          = requests.get_data_batch_by_position(slot, b)->to_read_only();
      request.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
      auto const length = dense_window_range_request_rows(
        decode_window_range_domain(ranges, index->fragments(), source, b, offset),
        offset,
        sirius::get_cudf_table_view(request),
        stream,
        mr);
      for (auto i = starts[source] + offset; i < starts[source] + offset + length; ++i) {
        REQUIRE(destinations.at(i) == -1);
        destinations[i] = b;
      }
    }
  }
  while (auto input = reply.get_next_task_input_data()) {
    input->prepare_for_processing(&space, stream);
    reply.sink(*reply.execute(*input, stream), stream);
  }

  std::size_t batch = 0;
  while (auto input = window.get_next_task_input_data()) {
    input->prepare_for_processing(&space, stream);
    auto output        = window.execute(*input, stream);
    auto const batches = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
    auto const table   = sirius::get_cudf_table_view(batches.front());
    for (cudf::size_type row = 0; row < table.num_rows(); ++row) {
      auto const id = starts[batch] + row;
      CAPTURE(
        id, descending, nulls_first, prefix, preceding, grouped, has_infinities, has_nulls, split);
      auto const shift = preceding != descending ? -10 : 10;
      std::optional<cudf::size_type> endpoint;
      __int128_t count = 0;
      window_key_value sum{cudf::data_type{cudf::type_id::DECIMAL128, 0}};
      for (cudf::size_type i = 0; i < n; ++i) {
        auto const cmp =
          mathematical_range_order(keys[i], keys[id], shift, descending, nulls_first);
        if (!(prefix ? cmp <= 0 : cmp >= 0)) { continue; }
        if (prefix || !endpoint) { endpoint = i; }
        ++count;
        if (i % 3 != 0) {
          sum.value = (sum.is_null() ? __int128_t{0} : std::get<__int128_t>(sum.value)) + i;
        }
      }
      auto const expected_owner =
        endpoint ? std::upper_bound(starts.begin(), starts.end(), *endpoint) - starts.begin() - 1
                 : -1;
      CHECK(destinations[id] == expected_owner);
      CHECK(std::get<__int128_t>(extract_key_cell(table.column(3), row, stream, mr).value) ==
            count);
      CHECK(extract_key_cell(table.column(4), row, stream, mr) == sum);
    }
    ++batch;
  }
  CHECK(batch == starts.size());
}

TEST_CASE("Exceptional RANGE replies replay after trimming a contained group",
          "[window][window_index][displaced_window][multi_gpu]")
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { SKIP("Requires CUDA"); }
  using tier   = cucascade::memory::Tier;
  using stage  = sirius_physical_window_endpoint;
  auto manager = sirius::test::operator_utils::initialize_memory_manager(1);
  auto& space  = *manager->get_memory_space(tier::GPU, 0);
  auto* host   = manager->get_memory_space(tier::HOST, 0);
  REQUIRE(host);
  auto stream   = space.acquire_stream();
  auto const mr = space.get_default_allocator();

  constexpr cudf::size_type rows = 4096;
  auto const contained_rows      = GENERATE(1, 65536);
  auto const i32                 = cudf::data_type{cudf::type_id::INT32};
  auto const integer             = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto const bigint              = sirius::logical_type::make(sirius::type_id::BIGINT);
  duckdb::vector<sirius::logical_type> const types{integer, integer, integer};
  window_order const order{{1}, {cudf::order::ASCENDING}, {cudf::null_order::BEFORE}};
  window_frame const frame{frame_unit::range, frame_unbounded{}, frame_range_offset{10, true}};
  auto const plan =
    plan_framed_window({i32, i32, i32}, {0}, order, {{aggregate_id::count_star, 0, frame}});
  auto const displaced = select_displaced_window_frame(plan);
  REQUIRE(displaced);
  auto const index          = std::make_shared<window_range_index>();
  auto const crossing_start = 3 + contained_rows;
  auto const total          = 2 * rows + crossing_start;
  sirius_physical_window_index index_op(types, total, {{0}, order}, {}, index, plan);
  stage route(types, total, plan, index, *displaced, stage::phase::route);
  stage reply(types, total, plan, index, *displaced, stage::phase::reply);
  sirius_physical_window window({integer, integer, integer, bigint},
                                types,
                                types.size(),
                                plan,
                                total,
                                framed_cut_mode::full_key);
  window.use_endpoint_replies(index);

  struct reply_repository : cucascade::shared_data_repository {
    std::size_t published = 0;
    bool fail             = true;

    void add_data_batch_at_position_unlocked(std::shared_ptr<cucascade::data_batch> const& batch,
                                             std::size_t slot,
                                             std::size_t partition) override
    {
      if (partition == 2 && slot != 0) {
        if (fail && published == 1) {
          throw rmm::out_of_memory("injected split RANGE reply failure");
        }
        ++published;
      }
      cucascade::shared_data_repository::add_data_batch_at_position_unlocked(
        batch, slot, partition);
    }
  } replies;
  cucascade::shared_data_repository indexed, requests;
  wire_window_test_stage(index_op, route, indexed);
  wire_window_test_stage(route, reply, requests);
  wire_window_test_stage(reply, window, replies);
  auto const execute = [&](
                         sirius_physical_operator& op, operator_data& input, bool publish = true) {
    input.prepare_for_processing(&space, stream);
    auto output = op.execute(input, stream);
    if (publish) { op.sink(*output, stream); }
    return output;
  };

  std::vector<std::optional<std::int32_t>> group{0, 0, 0, 1};
  std::vector<std::optional<std::int32_t>> key{100, 100, 110, 5};
  group.resize(crossing_start, 1);
  key.resize(crossing_start, 5);
  group.resize(total, 2);
  key.resize(rows + crossing_start, std::nullopt);
  key.resize(total, std::numeric_limits<std::int32_t>::min() + 5);
  std::vector<std::optional<std::int32_t>> id;
  for (cudf::size_type row = 0; row < total; ++row) {
    id.emplace_back(row);
  }
  std::array<cudf::size_type, 4> const cuts{0, 2, rows + crossing_start, total};
  for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
    auto const make = [&](std::vector<std::optional<std::int32_t>> const& column) {
      return make_nullable_i32(
        {column.begin() + cuts[b], column.begin() + cuts[b + 1]}, stream, mr);
    };
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(make(group));
    cols.push_back(make(key));
    cols.push_back(make(id));
    auto batch =
      sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)), space, stream, {});
    pipelineable_operator_data input({std::move(batch)}, b);
    execute(index_op, input);
  }
  while (auto input = route.get_next_task_input_data()) {
    execute(route, *input);
  }

  auto owner0 = reply.get_next_task_input_data();
  REQUIRE(owner0);
  execute(reply, *owner0);
  auto owner1 = reply.get_next_task_input_data();
  REQUIRE(owner1);
  auto const& spans = index->fragments().batches[1];
  REQUIRE(spans.contained_end - spans.contained_begin == contained_rows);
  REQUIRE(spans.fragment_end - spans.fragment_begin == 2);
  auto& workspace = dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*owner1);
  REQUIRE(workspace.estimated_workspace_bytes());
  CHECK(*workspace.estimated_workspace_bytes() < 256 * 1024);
  workspace.set_workspace_reservation(44 * 1024);
  REQUIRE_THROWS_AS(execute(reply, *owner1), rmm::out_of_memory);
  REQUIRE(replies.published == 1);
  auto const first_slots = replies.get_positions(2);
  REQUIRE(first_slots.size() == 1);

  auto const spill = [&](std::shared_ptr<cucascade::data_batch> const& batch) {
    REQUIRE(batch);
    {
      auto writable = batch->to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
      stream.sync();
    }
    CHECK(batch->to_read_only().get_memory_space()->get_tier() == tier::HOST);
  };
  auto const pending = requests.get_positions(1);
  auto const remote  = std::ranges::find_if(
    pending, [](auto slot) { return decode_window_endpoint_slot(3, slot).batch == 2; });
  REQUIRE(remote != pending.end());
  spill(requests.get_data_batch_by_position(*remote, 1));
  spill(replies.get_data_batch_by_position(first_slots.front(), 2));
  workspace.set_workspace_reservation(1024 * 1024);
  replies.fail = false;
  execute(reply, *owner1);
  CHECK(requests.get_positions(1).empty());
  CHECK(replies.published > 1);
  CHECK(replies.get_data_batch_by_position(first_slots.front(), 2)
          ->to_read_only()
          .get_memory_space()
          ->get_tier() == tier::HOST);
  auto const published = replies.get_positions(2);
  CHECK(published.size() == replies.published);
  while (auto input = reply.get_next_task_input_data()) {
    execute(reply, *input);
  }

  using sirius::test::operator_utils::copy_column_to_host;
  std::size_t checked = 0;
  while (auto input = window.get_next_task_input_data()) {
    input->prepare_for_processing(&space, stream);
    auto& window_workspace = dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*input);
    REQUIRE(window_workspace.estimated_workspace_bytes());
    auto const bytes = *window_workspace.estimated_workspace_bytes();
    auto* allocator  = space.get_memory_resource_of<tier::GPU>();
    auto arena       = space.make_reservation(bytes);
    REQUIRE(arena);
    auto attachment = allocator->override_reservation(
      stream,
      std::move(arena),
      std::make_unique<cucascade::memory::fail_reservation_limit_policy>());
    window_workspace.set_workspace_reservation(bytes);
    auto output = window.execute(*input, stream);
    CHECK(allocator->get_peak_allocated_bytes(stream) <= bytes);
    auto const batches = dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
    auto const table   = sirius::get_cudf_table_view(batches.front());
    auto const ids     = copy_column_to_host<std::int32_t>(table.column(2), stream);
    auto const counts  = copy_column_to_host<std::int64_t>(table.column(3), stream);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto const expected = ids[i] >= crossing_start ? rows : ids[i] == 2 ? 2 : 0;
      CHECK(counts[i] == expected);
      ++checked;
    }
  }
  CHECK(checked == total);
}

TEST_CASE("A hot displaced endpoint streams spillable chunks and replays split replies",
          "[window][window_index][displaced_window][multi_gpu]")
{
  int device_count{};
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    SKIP("Requires a CUDA device");
  }
  using stage  = sirius_physical_window_endpoint;
  using tier   = cucascade::memory::Tier;
  auto manager = sirius::test::operator_utils::initialize_memory_manager(std::min(device_count, 2));
  auto& gpu0   = *manager->get_memory_space(tier::GPU, 0);
  auto& gpu1   = *manager->get_memory_space(tier::GPU, device_count > 1 ? 1 : 0);
  auto* host   = manager->get_memory_space(tier::HOST, 0);
  REQUIRE(host);
  struct fail_one_reply : cucascade::shared_data_repository {
    int replies_before_failure = 1;

    void add_data_batch_at_position_unlocked(std::shared_ptr<cucascade::data_batch> const& batch,
                                             std::size_t position,
                                             std::size_t partition) override
    {
      if (position != 0 && replies_before_failure-- == 0) {
        throw rmm::out_of_memory("injected reply publication failure");
      }
      cucascade::shared_data_repository::add_data_batch_at_position_unlocked(
        batch, position, partition);
    }
  };
  enum class endpoints { range, clipped_rows, linear_rows };
  auto run = [&](std::size_t n_ranges, std::int32_t offset, endpoints kind, bool split) {
    bool const ordinal = kind != endpoints::range;
    bool const clipped = kind == endpoints::clipped_rows;
    CAPTURE(n_ranges, offset, ordinal, split, clipped);
    constexpr cudf::size_type rows = 4096;
    auto const i32                 = cudf::data_type{cudf::type_id::INT32};
    auto const integer             = sirius::logical_type::make(sirius::type_id::INTEGER);
    auto const bigint              = sirius::logical_type::make(sirius::type_id::BIGINT);
    window_order const order{{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
    // The large preceding ROWS suffix clips every endpoint to owner zero.
    auto const frame =
      ordinal
        ? window_frame{frame_unit::rows,
                       frame_row_offset{static_cast<std::int64_t>(clipped ? rows * n_ranges : rows),
                                        true},
                       frame_unbounded{}}
        : window_frame{frame_unit::range, frame_unbounded{}, frame_range_offset{offset, true}};
    auto const plan = plan_framed_window({i32}, {}, order, {{aggregate_id::count_star, 0, frame}});
    auto const displaced = select_displaced_window_frame(plan);
    REQUIRE(displaced);
    auto index = std::make_shared<window_range_index>();
    sirius_physical_window_index index_op({integer}, rows * n_ranges, {{}, order}, {}, index, plan);
    stage route({integer}, rows * n_ranges, plan, index, *displaced, stage::phase::route);
    stage reply({integer}, rows * n_ranges, plan, index, *displaced, stage::phase::reply);
    sirius_physical_window window(
      {integer, bigint}, {integer}, 1, plan, rows * n_ranges, framed_cut_mode::full_key);
    window.use_endpoint_replies(index);
    cucascade::shared_data_repository indexed;
    cucascade::shared_data_repository requests;
    fail_one_reply replies;
    wire_window_test_stage(index_op, route, indexed);
    wire_window_test_stage(route, reply, requests);
    wire_window_test_stage(reply, window, replies);
    {
      rmm::cuda_set_device_raii device(rmm::cuda_device_id{0});
      auto stream = gpu0.acquire_stream();
      auto mr     = gpu0.get_default_allocator();
      for (std::size_t b = 0; b < n_ranges; ++b) {
        cudf::numeric_scalar<std::int32_t> const key(b == 0 ? 0 : offset, true, stream, mr);
        std::vector<std::unique_ptr<cudf::column>> columns;
        columns.push_back(cudf::make_column_from_scalar(key, rows, stream, mr));
        auto batch = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                             gpu0,
                                             stream,
                                             sirius::telemetry::batch_telemetry_info{});
        pipelineable_operator_data data({batch}, 2 * b + 1);
        data.prepare_for_processing(&gpu0, stream);
        auto output = index_op.execute(data, stream);
        index_op.sink(*output, stream);
      }
    }
    auto const execute = [&](sirius_physical_operator& op,
                             operator_data& input,
                             cucascade::memory::memory_space& space,
                             bool publish) {
      rmm::cuda_set_device_raii device(rmm::cuda_device_id{space.get_device_id()});
      auto stream = space.acquire_stream();
      input.prepare_for_processing(&space, stream);
      auto output = op.execute(input, stream);
      if (publish) { op.sink(*output, stream); }
      return output;
    };
    auto const spill = [&](std::shared_ptr<cucascade::data_batch> const& batch) {
      REQUIRE(batch);
      auto const device_id = batch->to_read_only().get_memory_space()->get_device_id();
      rmm::cuda_set_device_raii device(rmm::cuda_device_id{device_id});
      auto stream = (device_id == 0 ? gpu0 : gpu1).acquire_stream();
      auto mut    = batch->to_mutable();
      mut.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
      stream.sync();
    };
    auto const device_payload_bytes = [&](cucascade::shared_data_repository const& repo,
                                          std::size_t partition) {
      std::size_t bytes = 0;
      for (auto const position : repo.get_positions(partition)) {
        if (position <= n_ranges) { continue; }
        auto const batch = repo.get_data_batch_by_position(position, partition)->to_read_only();
        if (batch.get_memory_space()->get_tier() == tier::GPU) {
          bytes += batch.get_data()->get_size_in_bytes();
        }
      }
      return bytes;
    };
    std::size_t b = 0;
    while (auto input = route.get_next_task_input_data()) {
      auto& space = b % 2 == 0 ? gpu0 : gpu1;
      if (!ordinal && !split && b == 1) {
        // For this source every row is remote. Enforce the admission estimate after
        // materialization, as the route must hold the entire published key column.
        rmm::cuda_set_device_raii device(rmm::cuda_device_id{space.get_device_id()});
        auto stream = space.acquire_stream();
        input->prepare_for_processing(&space, stream);
        auto& workspace = dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*input);
        REQUIRE(workspace.estimated_workspace_bytes());
        auto const bytes = *workspace.estimated_workspace_bytes();
        CHECK(bytes < 2 * rows * sizeof(std::int32_t));
        auto* allocator = space.get_memory_resource_of<tier::GPU>();
        auto arena      = space.make_reservation(bytes);
        REQUIRE(arena);
        auto attachment = allocator->override_reservation(
          stream,
          std::move(arena),
          std::make_unique<cucascade::memory::fail_reservation_limit_policy>());
        workspace.set_workspace_reservation(bytes);
        auto const output = route.execute(*input, stream);
        route.sink(*output, stream);
        CHECK(allocator->get_allocated_bytes(stream) >= rows * sizeof(std::int32_t));
        CHECK(allocator->get_peak_allocated_bytes(stream) <= bytes);
      } else {
        execute(route, *input, space, true);
      }
      ++b;
    }
    REQUIRE(b == n_ranges);
    auto const hot_positions     = requests.get_positions(0);
    auto const requests_to_owner = ordinal ? (clipped ? n_ranges : 2) : n_ranges - 1;
    REQUIRE(hot_positions.size() == requests_to_owner + 1);
    auto const request_bytes = device_payload_bytes(requests, 0);
    spill(requests.get_data_batch_by_position(0, 0));
    spill(requests.get_data_batch_by_position(hot_positions.back(), 0));
    CHECK(device_payload_bytes(requests, 0) < request_bytes);
    auto hot = reply.get_next_task_input_data();
    REQUIRE(hot);
    auto& workspace = dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*hot);
    if (split) { workspace.set_workspace_reservation((ordinal ? 32 : 44) * 1024); }
    CHECK(requests.get_positions(0).size() == requests_to_owner);
    REQUIRE_THROWS_AS(execute(reply, *hot, gpu1, true), rmm::out_of_memory);
    CHECK(requests.get_positions(0).size() == requests_to_owner - (split && !ordinal ? 0 : 1));
    if (!ordinal && !split) {
      rmm::cuda_set_device_raii device(rmm::cuda_device_id{gpu1.get_device_id()});
      auto stream = gpu1.acquire_stream();
      hot->prepare_for_processing(&gpu1, stream);
      auto* allocator = gpu1.get_memory_resource_of<tier::GPU>();
      REQUIRE(workspace.estimated_workspace_bytes());
      auto const reserved = *workspace.estimated_workspace_bytes();
      auto arena          = gpu1.make_reservation(reserved);
      REQUIRE(arena);
      auto attachment = allocator->override_reservation(
        stream,
        std::move(arena),
        std::make_unique<cucascade::memory::fail_reservation_limit_policy>());
      workspace.set_workspace_reservation(reserved);
      auto output = reply.execute(*hot, stream);
      // Published replies outlive their scan and staging. Their data remains in this arena.
      CHECK(allocator->get_allocated_bytes(stream) > rows * sizeof(std::int64_t));
      CHECK(allocator->get_peak_allocated_bytes(stream) <= reserved);
      reply.sink(*output, stream);
    } else {
      execute(reply, *hot, gpu1, true);
    }
    CHECK(requests.get_positions(0).empty());
    auto const before_replay = reply.transfers();
    execute(reply, *hot, gpu1, true);
    CHECK(reply.transfers().routed_bytes == before_replay.routed_bytes);
    while (auto input = reply.get_next_task_input_data()) {
      if (!ordinal) {
        CHECK(
          dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*input).estimated_workspace_bytes() ==
          0);
      }
      if (split && ordinal && !clipped) {
        dynamic_cast<sirius::pipeline::gpu_task_workspace&>(*input).set_workspace_reservation(32 *
                                                                                              1024);
      }
      execute(reply, *input, gpu0, true);
    }
    auto const remote_positions = replies.get_positions(n_ranges - 1);
    if (split && (!ordinal || !clipped)) {
      REQUIRE(remote_positions.size() > 2);
    } else {
      REQUIRE(remote_positions.size() == 2);
    }
    CHECK(device_payload_bytes(replies, n_ranges - 1) > 0);
    for (auto const position : remote_positions) {
      if (position != 0) { spill(replies.get_data_batch_by_position(position, n_ranges - 1)); }
    }
    CHECK(device_payload_bytes(replies, n_ranges - 1) == 0);
    b = 0;
    while (auto input = window.get_next_task_input_data()) {
      auto& space = b % 2 == 0 ? gpu0 : gpu1;
      auto output = execute(window, *input, space, false);
      auto const batches =
        dynamic_cast<pipelineable_operator_data&>(*output).get_read_only_batches();
      rmm::cuda_set_device_raii device(rmm::cuda_device_id{space.get_device_id()});
      auto stream = space.acquire_stream();
      batches.front().get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(
        stream);
      auto const counts = sirius::get_cudf_table_view(batches.front()).column(1);
      for (auto const row : {0, rows - 1}) {
        auto const count    = extract_key_cell(counts, row, stream, space.get_default_allocator());
        auto const endpoint = b == 0 || clipped ? 0 : (b - 1) * rows + row;
        auto const expected = ordinal ? rows * n_ranges - endpoint : (b == 0 ? 0 : rows);
        CHECK(std::get<__int128_t>(count.value) == expected);
      }
      ++b;
    }
    REQUIRE(b == n_ranges);
    return std::pair{route.transfers(), reply.transfers()};
  };
  auto const [short_route, short_reply] = run(4, 10, endpoints::range, false);
  auto const [long_route, long_reply]   = run(12, 100000, endpoints::range, false);
  CHECK(long_route.routed_bytes > short_route.routed_bytes);
  CHECK(long_reply.routed_bytes > short_reply.routed_bytes);
  CHECK(long_route.peak_chunk_bytes == short_route.peak_chunk_bytes);
  CHECK(long_reply.peak_chunk_bytes == short_reply.peak_chunk_bytes);
  run(4, 10, endpoints::range, true);
  auto const clipped_reply = run(4, 10, endpoints::clipped_rows, true).second;
  CHECK(clipped_reply.routed_bytes < 1024);
  run(4, 10, endpoints::linear_rows, true);
}

TEST_CASE("Displaced ROWS intervals clip or omit endpoints across many ranges",
          "[window][window_index][displaced_window]")
{
  using size = cudf::size_type;
  std::vector<int> const groups{0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3};
  std::vector<size> const cuts{0, 3, 5, 6, 7, 9, 13, 14, 17};
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const key = [&](size row) -> window_key_tuple {
    return {{i32, static_cast<__int128_t>(groups[row])}};
  };
  std::vector<window_range_descriptor> ranges;
  std::vector<std::vector<size>> offsets;
  for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
    auto const start = cuts[b];
    auto const end   = cuts[b + 1];
    auto& boundaries = offsets.emplace_back(1, 0);
    for (auto row = start + 1; row < end; ++row) {
      if (groups[row] != groups[row - 1]) { boundaries.push_back(row - start); }
    }
    boundaries.push_back(end - start);
    window_range_descriptor desc{2 * b + 1, end - start, 0, key(start), key(end - 1)};
    desc.boundary_states.first_group_end  = boundaries[1];
    desc.boundary_states.last_group_begin = boundaries[boundaries.size() - 2];
    ranges.push_back(std::move(desc));
  }
  auto const index     = index_window_ordinals(ranges, {{0}, {}});
  auto const prefix    = GENERATE(false, true);
  auto const preceding = GENERATE(false, true);
  auto const amount    = GENERATE(std::int64_t{0},
                               std::int64_t{1},
                               std::int64_t{5},
                               std::int64_t{20},
                               std::numeric_limits<std::int64_t>::max());
  auto const side      = prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
  std::vector<std::optional<std::int64_t>> resolved(groups.size());
  for (std::size_t b = 0; b < ranges.size(); ++b) {
    for (size first = 0; first < ranges[b].rows; first += 2) {
      auto const end = std::min(first + 2, ranges[b].rows);
      for (auto const& interval :
           route_window_rows(index, b, offsets[b], first, end, {amount, preceding}, side)) {
        for (size i = 0; i < interval.length; ++i) {
          auto const destination = cuts[b] + interval.first_primary_row + i;
          auto const local       = interval.first_owner_row + i * interval.step;
          REQUIRE_FALSE(resolved[destination]);
          REQUIRE(local < ranges[interval.owner].rows);
          resolved[destination] = index[interval.owner].first_row + local;
        }
      }
    }
  }
  for (std::size_t row = 0; row < groups.size(); ++row) {
    CAPTURE(prefix, preceding, amount, row);
    auto const first = std::find(groups.begin(), groups.end(), groups[row]) - groups.begin();
    auto const last =
      std::find(groups.rbegin(), groups.rend(), groups[row]).base() - groups.begin() - 1;
    auto const relative = static_cast<__int128_t>(row) + (preceding ? -amount : amount);
    if ((prefix && relative < first) || (!prefix && relative > last)) {
      CHECK_FALSE(resolved[row]);
    } else {
      auto const clipped = std::clamp<__int128_t>(relative, first, last);
      CHECK(resolved[row] == static_cast<std::int64_t>(clipped));
    }
  }
}

TEST_CASE(
  "fused MERGE_SORT and WINDOW_INDEX populate ordered repository and finalize skipping gaps",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  duckdb::vector<sirius::logical_type> const types{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER)};

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(duckdb::OrderType::ASCENDING,
                      duckdb::OrderByNullType::NULLS_FIRST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::INTEGER, duckdb::idx_t{1}));
  orders.emplace_back(duckdb::OrderType::ASCENDING,
                      duckdb::OrderByNullType::NULLS_LAST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::INTEGER, duckdb::idx_t{2}));

  auto index = std::make_shared<window_range_index>();
  window_key_spec const key_spec{{1}, {{2}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}}};

  auto merge = duckdb::make_uniq<sirius_physical_merge_sort>(
    types, std::move(orders), duckdb::vector<std::size_t>{0, 1, 2}, 6);
  auto* merge_ptr = merge.get();
  sirius_physical_window_index index_op(types, 6, key_spec, {}, index);
  index_op.children.push_back(std::move(merge));

  // Wire partitioned input into MERGE_SORT (6 partitions, with empty gaps at 0, 2 and 4).
  cucascade::shared_data_repository sort_repo;
  sort_repo.set_num_partitions(6);
  auto make_batch = [&](std::vector<test_row> const& rows) {
    return sirius::make_data_batch(make_test_table(rows, /*partitioned=*/true, stream, mr),
                                   space,
                                   stream,
                                   sirius::telemetry::batch_telemetry_info{});
  };
  sort_repo.add_data_batch(make_batch({{0, 1, 10}, {2, 1, 20}}), 1);
  sort_repo.add_data_batch(make_batch({{1, 1, 15}}), 1);
  sort_repo.add_data_batch(make_batch({{3, 1, 20}, {4, 1, std::nullopt}}), 3);
  sort_repo.add_data_batch(make_batch({{5, 2, 5}}), 5);

  auto merge_port  = std::make_unique<sirius_physical_operator::port>();
  merge_port->repo = &sort_repo;
  merge_port->type = MemoryBarrierType::FULL;
  merge_ptr->add_port("default", std::move(merge_port));

  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto plan      = plan_framed_window(
    {i32, i32, i32}, {1}, key_spec.order, {{aggregate_id::count_star, 0, default_window_frame()}});
  sirius_physical_window_ghost_slice slicer(types, 6, plan, index);
  cucascade::shared_data_repository ordered_repo;
  auto slice_port  = std::make_unique<sirius_physical_operator::port>();
  slice_port->repo = &ordered_repo;
  slice_port->type = MemoryBarrierType::FULL;
  slicer.add_port("default", std::move(slice_port));
  index_op.add_next_port_after_sink({&slicer, "default", {}});

  std::vector<std::unique_ptr<operator_data>> tasks;
  while (auto task_in = merge_ptr->get_next_task_input_data()) {
    tasks.push_back(std::move(task_in));
  }
  REQUIRE(tasks.size() == 3);

  for (std::size_t idx : {2U, 0U, 1U}) {
    dynamic_cast<pipelineable_operator_data&>(*tasks[idx]).prepare_for_processing(&space, stream);
    auto merged = merge_ptr->execute(*tasks[idx], stream);
    dynamic_cast<pipelineable_operator_data&>(*merged).prepare_for_processing(&space, stream);
    if (idx == 1U) { (void)index_op.execute(*merged, stream); }
    auto indexed = index_op.execute(*merged, stream);
    index_op.sink(*indexed, stream);
  }

  CHECK(ordered_repo.get_ordering() == cucascade::data_repository_ordering::ORDERED);
  CHECK(ordered_repo.get_positions() == std::vector<std::size_t>{1, 3, 5});

  index->finalize();
  auto const descs = index->descriptors();
  REQUIRE(descs.size() == 3);
  CHECK(descs[0].position == 1);
  CHECK(descs[0].rows == 3);
  CHECK(descs[1].position == 3);
  CHECK(descs[1].rows == 2);
  CHECK(descs[1].last_key[1].is_null());
  CHECK(descs[2].position == 5);
  CHECK(descs[2].rows == 1);
}

TEST_CASE(
  "ghost slicer skips unreachable gap batches, drops empty sparse slices and evaluates in "
  "parallel order",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  // Schema: [payload_unused, arg, order_key] so active_slots = {1, 2} < prepared width 3.
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  window_order const order{{2}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
  window_frame const sparse_f{
    frame_unit::range, frame_range_offset{90, true}, frame_range_offset{85, true}};
  window_frame const hit_f{
    frame_unit::range, frame_range_offset{55, true}, frame_range_offset{45, true}};
  auto const plan = plan_framed_window(
    {i32, i32, i32}, {}, order, {{aggregate_id::sum, 1, sparse_f}, {aggregate_id::sum, 1, hit_f}});

  // Five globally sorted batches for cursor 4 ([100, 105]):
  // batch 0 (pos 10): keys {0, 8}      -> below [10, 20], skipped at host planning time
  // batch 1 (pos 15): keys {9, 40}     -> bbox [9, 40] overlaps [10, 20], GPU search trims to 0
  // batch 2 (pos 20): keys {50, 55}    -> inside [45, 60] for `hit_f`, keeps 2 active-column rows
  // batch 3 (pos 25): keys {70, 80}    -> wholly in gap (60, 100), skipped at host planning time
  // batch 4 (pos 40): keys {100, 105}  -> cursor 4
  std::vector<std::pair<std::size_t, std::vector<test_row>>> const input_batches{
    {10, {{900, 11, 0}, {901, 22, 8}}},
    {15, {{902, 33, 9}, {903, 44, 40}}},
    {20, {{904, 55, 50}, {905, 66, 55}}},
    {25, {{906, 77, 70}, {907, 88, 80}}},
    {40, {{908, 99, 100}, {909, 110, 105}}},
  };

  duckdb::vector<sirius::logical_type> const prepared{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER)};
  duckdb::vector<sirius::logical_type> const output_types{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::HUGEINT),
    sirius::logical_type::make(sirius::type_id::HUGEINT)};

  auto index = std::make_shared<window_range_index>();
  sirius_physical_window_index index_op(prepared, 10, window_key_spec{{}, order}, {}, index);
  sirius_physical_window_ghost_slice slicer(prepared, 10, plan, index);
  sirius_physical_window window(output_types, prepared, 2, plan, 10, framed_cut_mode::full_key);

  cucascade::shared_data_repository indexed_repo;
  cucascade::shared_data_repository sliced_repo;
  {
    auto p  = std::make_unique<sirius_physical_operator::port>();
    p->repo = &indexed_repo;
    p->type = MemoryBarrierType::FULL;
    slicer.add_port("default", std::move(p));
    index_op.add_next_port_after_sink({&slicer, "default", {}});
  }
  {
    auto p  = std::make_unique<sirius_physical_operator::port>();
    p->repo = &sliced_repo;
    p->type = MemoryBarrierType::FULL;
    window.add_port("default", std::move(p));
    slicer.add_next_port_after_sink({&window, "default", {}});
  }

  std::vector<test_row> all_rows;
  for (auto const& [pos, b_rows] : input_batches) {
    all_rows.insert(all_rows.end(), b_rows.begin(), b_rows.end());
    auto batch = sirius::make_data_batch(make_test_table(b_rows, /*partitioned=*/true, stream, mr),
                                         space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
    pipelineable_operator_data in({batch}, pos);
    in.prepare_for_processing(&space, stream);
    auto out = index_op.execute(in, stream);
    index_op.sink(*out, stream);
  }

  // Batches 0 and 3 (gaps) have no outgoing ghost targets for cursor 4; batches 1 and 2 target 4.
  index->finalize();
  auto const source_plans = build_source_ghost_plans(index->descriptors(), plan);
  REQUIRE(source_plans.size() == 5);
  auto const targets_4 = [](std::vector<window_target_slice_plan> const& plans) {
    return std::any_of(
      plans.begin(), plans.end(), [](auto const& t) { return t.target_primary == 4; });
  };
  CHECK_FALSE(targets_4(source_plans[0]));
  CHECK(targets_4(source_plans[1]));
  CHECK(targets_4(source_plans[2]));
  CHECK_FALSE(targets_4(source_plans[3]));
  CHECK_FALSE(targets_4(source_plans[4]));

  // Claim all 5 source tasks and execute them in scrambled order `{3, 4, 1, 0, 2}`.
  std::vector<std::unique_ptr<operator_data>> slice_tasks;
  while (auto task_in = slicer.get_next_task_input_data()) {
    slice_tasks.push_back(std::move(task_in));
  }
  REQUIRE(slice_tasks.size() == 5);
  CHECK(indexed_repo.all_empty());

  for (std::size_t idx : {3U, 4U, 1U, 0U, 2U}) {
    dynamic_cast<pipelineable_operator_data&>(*slice_tasks[idx])
      .prepare_for_processing(&space, stream);
    auto out = slicer.execute(*slice_tasks[idx], stream);
    slicer.sink(*out, stream);
  }

  // Batch 1's sparse key range [10, 20] trimmed to 0 rows, so partition 4 holds only position 2
  // (active-only 2-column ghost from batch 2) and position 4 (3-column primary).
  REQUIRE(sliced_repo.num_partitions() == 5);
  CHECK(sliced_repo.get_positions(4) == std::vector<std::size_t>{2, 4});
  {
    auto ghost_handle = sliced_repo.get_data_batch_by_position(2, 4)->to_read_only();
    auto const gv     = sirius::get_cudf_table_view(ghost_handle);
    CHECK(gv.num_columns() == 2);
    CHECK(gv.num_rows() == 2);
  }

  // Drain all 5 window tasks and compare with uncut evaluation.
  std::vector<cudf::table_view> out_views;
  std::vector<cucascade::read_only_data_batch> keep_alive;
  while (auto win_in = window.get_next_task_input_data()) {
    dynamic_cast<pipelineable_operator_data&>(*win_in).prepare_for_processing(&space, stream);
    auto win_out = window.execute(*win_in, stream);
    auto ro      = dynamic_cast<pipelineable_operator_data&>(*win_out).get_read_only_batches();
    REQUIRE(ro.size() == 1);
    out_views.push_back(sirius::get_cudf_table_view(ro[0]));
    keep_alive.push_back(std::move(ro[0]));
  }
  CHECK(sliced_repo.all_empty());
  auto combined = cudf::concatenate(out_views, stream, mr);

  auto uncut      = make_test_table(all_rows, /*partitioned=*/true, stream, mr);
  auto uncut_eval = evaluate_framed_window(plan, uncut->view(), stream, mr);
  CHECK(sirius::test::operator_utils::copy_column_to_host<std::int32_t>(combined->view().column(0),
                                                                        stream) ==
        sirius::test::operator_utils::copy_column_to_host<std::int32_t>(uncut->view().column(0),
                                                                        stream));
  for (cudf::size_type c = 0; c < 2; ++c) {
    auto const actual_col = combined->view().column(2 + c);
    auto const exp_col    = uncut_eval->view().column(c);
    auto const valid      = sirius::test::operator_utils::copy_validity_to_host(exp_col);
    CHECK(sirius::test::operator_utils::copy_validity_to_host(actual_col) == valid);
    auto const actual_sum =
      sirius::test::operator_utils::copy_column_to_host<__int128_t>(actual_col, stream);
    auto const expected_sum =
      sirius::test::operator_utils::copy_column_to_host<__int128_t>(exp_col, stream);
    for (std::size_t r = 0; r < valid.size(); ++r) {
      if (valid[r]) { CHECK(actual_sum[r] == expected_sum[r]); }
    }
  }
}

TEST_CASE("planned ghost slices preserve exact frame-member row IDs across cut placements",
          "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  auto const partitioned = GENERATE(false, true);
  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  CAPTURE(partitioned, descending, nulls_first);

  auto const dir = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls =
    (nulls_first != descending) ? cudf::null_order::BEFORE : cudf::null_order::AFTER;

  std::vector<test_row> rows{
    {0, std::nullopt, std::nullopt},
    {0, std::nullopt, 10},
    {0, std::nullopt, 10},
    {0, 1, std::nullopt},
    {0, 1, std::nullopt},
    {0, 1, 5},
    {0, 1, 20},
    {0, 1, 20},
    {0, 1, 20},
    {0, 1, 55},
    {0, 2, 7},
    {0, 2, 40},
  };

  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const kv  = [&](std::optional<std::int32_t> v) -> window_key_value {
    if (!v) { return {i32, std::monostate{}}; }
    return {i32, static_cast<__int128_t>(*v)};
  };

  std::vector<cudf::size_type> const group_cols =
    partitioned ? std::vector<cudf::size_type>{1} : std::vector<cudf::size_type>{};
  cudf::size_type const key_col = partitioned ? 2 : 1;
  window_order const order{{key_col}, {dir}, {nulls}};
  window_key_spec const spec{group_cols, order};

  std::stable_sort(rows.begin(), rows.end(), [&](test_row const& a, test_row const& b) {
    window_key_tuple ka;
    window_key_tuple kb;
    if (partitioned) {
      ka.push_back(kv(a.group));
      kb.push_back(kv(b.group));
    }
    ka.push_back(kv(a.key));
    kb.push_back(kv(b.key));
    return compare_window_keys(spec, ka, kb) < 0;
  });
  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i].row_id = static_cast<std::int32_t>(100 + i);
  }

  std::vector<window_frame> const frames{
    {frame_unit::range, frame_unbounded{}, frame_current_row{}},
    {frame_unit::range, frame_current_row{}, frame_unbounded{}},
    {frame_unit::range, frame_range_offset{15, true}, frame_range_offset{15, false}},
    {frame_unit::range, frame_range_offset{35, true}, frame_range_offset{20, true}},
    {frame_unit::range, frame_range_offset{20, false}, frame_range_offset{40, false}},
    {frame_unit::range, frame_range_offset{5, true}, frame_range_offset{20, true}},
    {frame_unit::rows, frame_row_offset{2, true}, frame_row_offset{1, false}},
    {frame_unit::rows, frame_row_offset{4, true}, frame_row_offset{2, true}},
    {frame_unit::rows, frame_row_offset{2, false}, frame_row_offset{4, false}},
    {frame_unit::rows, frame_row_offset{2, true}, frame_row_offset{4, true}},
  };

  std::vector<cudf::data_type> input_types{i32, i32};
  if (partitioned) { input_types.push_back(i32); }

  std::vector<std::vector<window_frame>> const frame_bundles{
    frames,
    {{frame_unit::range, frame_range_offset{35, true}, frame_range_offset{20, true}}},
    {{frame_unit::rows, frame_row_offset{4, true}, frame_row_offset{2, true}}},
    {{frame_unit::rows, frame_row_offset{2, false}, frame_row_offset{4, false}}},
  };

  auto uncut_device   = make_test_table(rows, partitioned, stream, mr);
  std::size_t const n = rows.size();

  std::vector<std::vector<cudf::size_type>> cut_sets;
  cut_sets.push_back({0, static_cast<cudf::size_type>(n)});
  for (cudf::size_type c1 = 1; c1 < static_cast<cudf::size_type>(n); ++c1) {
    cut_sets.push_back({0, c1, static_cast<cudf::size_type>(n)});
  }
  for (cudf::size_type c1 = 1; c1 < static_cast<cudf::size_type>(n) - 1; c1 += 2) {
    for (cudf::size_type c2 = c1 + 1; c2 < static_cast<cudf::size_type>(n); c2 += 2) {
      cut_sets.push_back({0, c1, c2, static_cast<cudf::size_type>(n)});
    }
  }
  cut_sets.push_back({0, 2, 5, 8, static_cast<cudf::size_type>(n)});
  cut_sets.push_back({0, 1, 4, 7, 10, static_cast<cudf::size_type>(n)});

  auto const full_cols = spec.columns();

  for (auto const& bundle : frame_bundles) {
    std::vector<framed_aggregate> aggs;
    for (auto const& f : bundle) {
      aggs.push_back({aggregate_id::sum, 0, f});
    }
    auto const plan       = plan_framed_window(input_types, group_cols, order, aggs);
    auto const uncut_eval = evaluate_framed_window(plan, uncut_device->view(), stream, mr);

    for (auto const& cuts : cut_sets) {
      window_range_index index;
      std::vector<cudf::table_view> batch_views;
      std::size_t const num_batches = cuts.size() - 1;
      for (std::size_t b = 0; b < num_batches; ++b) {
        auto view = cudf::slice(uncut_device->view(), {cuts[b], cuts[b + 1]}, stream).front();
        batch_views.push_back(view);
        auto [fk, lk] = extract_endpoint_keys(view, full_cols, 0, view.num_rows(), stream, mr);
        index.record({b * 3 + 1, view.num_rows(), 64, std::move(fk), std::move(lk)});
      }
      index.finalize();
      auto const descs        = index.descriptors();
      auto const source_plans = build_source_ghost_plans(descs, plan);

      // Simulate WINDOW_GHOST_SLICE from the source-batch perspective into per-primary lists.
      struct slice_entry {
        std::size_t source_batch;
        cudf::size_type begin_row;
        cudf::size_type end_row;
      };
      std::vector<std::vector<slice_entry>> per_primary(num_batches);
      for (std::size_t b = 0; b < num_batches; ++b) {
        per_primary[b].push_back({b, 0, descs[b].rows});
        for (auto const& target : source_plans[b]) {
          auto const intervals = resolve_batch_slices_on_device(
            descs[b], target.requests, plan, batch_views[b].select(plan.input_columns), stream, mr);
          for (auto const& [lo, hi] : intervals) {
            per_primary[target.target_primary].push_back({b, lo, hi});
          }
        }
      }

      for (std::size_t primary = 0; primary < num_batches; ++primary) {
        auto entries = std::move(per_primary[primary]);
        std::sort(entries.begin(), entries.end(), [](auto const& a, auto const& b) {
          return a.source_batch != b.source_batch ? a.source_batch < b.source_batch
                                                  : a.begin_row < b.begin_row;
        });

        std::vector<test_row> concat_rows;
        std::vector<cudf::table_view> concat_views;
        cudf::size_type cursor_offset = 0;
        cudf::size_type cursor_rows   = cuts[primary + 1] - cuts[primary];
        for (auto const& e : entries) {
          if (e.source_batch < primary) { cursor_offset += (e.end_row - e.begin_row); }
          for (auto r = cuts[e.source_batch] + e.begin_row; r < cuts[e.source_batch] + e.end_row;
               ++r) {
            concat_rows.push_back(rows[static_cast<std::size_t>(r)]);
          }
          concat_views.push_back(cudf::slice(batch_views[e.source_batch].select(plan.input_columns),
                                             {e.begin_row, e.end_row},
                                             stream)
                                   .front());
        }
        for (std::size_t i = 1; i < concat_rows.size(); ++i) {
          REQUIRE(concat_rows[i - 1].row_id < concat_rows[i].row_id);
        }

        for (cudf::size_type c_row = 0; c_row < cursor_rows; ++c_row) {
          auto const uncut_idx  = static_cast<std::size_t>(cuts[primary] + c_row);
          auto const concat_idx = static_cast<std::size_t>(cursor_offset + c_row);
          REQUIRE(concat_rows[concat_idx].row_id == rows[uncut_idx].row_id);
          for (std::size_t f_idx = 0; f_idx < plan.frames.size(); ++f_idx) {
            auto const expected_members = reference_frame_members(
              rows, uncut_idx, partitioned, dir, nulls, plan.frames[f_idx].definition);
            auto const actual_members = reference_frame_members(
              concat_rows, concat_idx, partitioned, dir, nulls, plan.frames[f_idx].definition);
            REQUIRE(actual_members == expected_members);
          }
        }

        auto concat_table = cudf::concatenate(concat_views, stream, mr);
        auto eval         = evaluate_active_framed_window(
          plan, concat_table->view(), cursor_offset, cursor_rows, stream, mr);
        for (cudf::size_type out_col = 0; out_col < uncut_eval->num_columns(); ++out_col) {
          auto expected_slice =
            cudf::slice(
              uncut_eval->view().column(out_col), {cuts[primary], cuts[primary + 1]}, stream)
              .front();
          auto actual_slice = eval->view().column(out_col);
          CHECK(sirius::test::operator_utils::copy_validity_to_host(actual_slice) ==
                sirius::test::operator_utils::copy_validity_to_host(expected_slice));
          auto const actual_vals =
            sirius::test::operator_utils::copy_column_to_host<__int128_t>(actual_slice, stream);
          auto const expected_vals =
            sirius::test::operator_utils::copy_column_to_host<__int128_t>(expected_slice, stream);
          auto const valid = sirius::test::operator_utils::copy_validity_to_host(expected_slice);
          for (std::size_t r = 0; r < valid.size(); ++r) {
            if (valid[r]) { REQUIRE(actual_vals[r] == expected_vals[r]); }
          }
        }
      }
    }
  }
}

TEST_CASE(
  "offset RANGE endpoints handle saturation and inward domain overflow without fencepost ghosts",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  auto const i8  = cudf::data_type{cudf::type_id::INT8};
  auto const i32 = cudf::data_type{cudf::type_id::INT32};

  SECTION("an inward cut below the numeric domain skips the extreme keys")
  {
    window_order const order{{1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
    auto const plan = plan_framed_window(
      {i32, i8},
      {},
      order,
      {{aggregate_id::count_star,
        0,
        {frame_unit::range, frame_range_offset{20, true}, frame_range_offset{10, true}}}});
    std::vector<window_range_descriptor> const descs{
      {0, 2, 16, {{i8, __int128_t{-128}}}, {{i8, __int128_t{-128}}}},
      {1, 2, 16, {{i8, __int128_t{-125}}}, {{i8, __int128_t{-120}}}},
    };
    CHECK(plan_primary_ghost_requests(descs, 1, plan).empty());
  }

  SECTION("saturated endpoints near INT32 limits match uncut evaluation across cuts")
  {
    auto const descending  = GENERATE(false, true);
    auto const nulls_first = GENERATE(false, true);
    auto const dir         = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
    auto const nulls =
      (nulls_first != descending) ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
    auto const kv = [&](std::optional<std::int32_t> v) -> window_key_value {
      if (!v) { return {i32, std::monostate{}}; }
      return {i32, static_cast<__int128_t>(*v)};
    };

    auto const lo = std::numeric_limits<std::int32_t>::min();
    auto const hi = std::numeric_limits<std::int32_t>::max();
    std::vector<test_row> rows{
      {0, 1, std::nullopt},
      {0, 1, lo},
      {0, 1, lo + 5},
      {0, 1, 0},
      {0, 1, hi - 5},
      {0, 1, hi},
    };
    window_order const order{{1}, {dir}, {nulls}};
    window_key_spec const spec{{}, order};
    std::stable_sort(rows.begin(), rows.end(), [&](test_row const& a, test_row const& b) {
      return compare_window_keys(spec, {kv(a.key)}, {kv(b.key)}) < 0;
    });
    for (std::size_t i = 0; i < rows.size(); ++i) {
      rows[i].row_id = static_cast<std::int32_t>(10 + i);
    }

    std::vector<framed_aggregate> const aggs{
      {aggregate_id::sum,
       0,
       {frame_unit::range, frame_range_offset{20, true}, frame_range_offset{20, false}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{100, true}, frame_range_offset{10, true}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_unbounded{}, frame_range_offset{10, true}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{10, false}, frame_unbounded{}}},
    };
    auto const plan       = plan_framed_window({i32, i32}, {}, order, aggs);
    auto const uncut      = make_test_table(rows, /*partitioned=*/false, stream, mr);
    auto const uncut_eval = evaluate_framed_window(plan, uncut->view(), stream, mr);

    std::vector<cudf::size_type> const cuts = GENERATE(
      std::vector<cudf::size_type>{0, 2, 4, 6}, std::vector<cudf::size_type>{0, 1, 2, 4, 5, 6});
    window_range_index index;
    std::vector<cudf::table_view> batch_views;
    std::array<cudf::size_type, 1> const key_cols{1};
    for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
      auto v = cudf::slice(uncut->view(), {cuts[b], cuts[b + 1]}, stream).front();
      batch_views.push_back(v);
      auto [fk, lk] = extract_endpoint_keys(v, key_cols, 0, v.num_rows(), stream, mr);
      index.record({b, v.num_rows(), 64, std::move(fk), std::move(lk)});
    }
    index.finalize();
    auto const descs        = index.descriptors();
    auto const source_plans = build_source_ghost_plans(descs, plan);

    std::vector<std::vector<std::pair<std::size_t, std::pair<cudf::size_type, cudf::size_type>>>>
      per_primary(descs.size());
    for (std::size_t b = 0; b < descs.size(); ++b) {
      per_primary[b].push_back({b, {0, descs[b].rows}});
      for (auto const& t : source_plans[b]) {
        for (auto const& iv : resolve_batch_slices_on_device(
               descs[b], t.requests, plan, batch_views[b].select(plan.input_columns), stream, mr)) {
          per_primary[t.target_primary].push_back({b, iv});
        }
      }
    }

    for (std::size_t p = 0; p < descs.size(); ++p) {
      auto& entries = per_primary[p];
      std::sort(entries.begin(), entries.end());
      std::vector<cudf::table_view> views;
      cudf::size_type cursor_offset = 0;
      for (auto const& [b, iv] : entries) {
        if (b < p) { cursor_offset += (iv.second - iv.first); }
        views.push_back(
          cudf::slice(batch_views[b].select(plan.input_columns), {iv.first, iv.second}, stream)
            .front());
      }
      auto concat = cudf::concatenate(views, stream, mr);
      auto eval   = evaluate_active_framed_window(
        plan, concat->view(), cursor_offset, descs[p].rows, stream, mr);
      for (cudf::size_type c = 0; c < uncut_eval->num_columns(); ++c) {
        auto exp =
          cudf::slice(uncut_eval->view().column(c), {cuts[p], cuts[p + 1]}, stream).front();
        CHECK(sirius::test::operator_utils::copy_validity_to_host(eval->view().column(c)) ==
              sirius::test::operator_utils::copy_validity_to_host(exp));
        if (c == 0) {
          auto const av = sirius::test::operator_utils::copy_column_to_host<__int128_t>(
            eval->view().column(0), stream);
          auto const ev =
            sirius::test::operator_utils::copy_column_to_host<__int128_t>(exp, stream);
          auto const val = sirius::test::operator_utils::copy_validity_to_host(exp);
          for (std::size_t r = 0; r < val.size(); ++r) {
            if (val[r]) { CHECK(av[r] == ev[r]); }
          }
        } else {
          CHECK(sirius::test::operator_utils::copy_column_to_host<std::int64_t>(
                  eval->view().column(c), stream) ==
                sirius::test::operator_utils::copy_column_to_host<std::int64_t>(exp, stream));
        }
      }
    }
  }

  SECTION("temporal +/-infinity endpoints and multi-range peer runs match uncut evaluation")
  {
    auto const dt_type     = cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    auto const descending  = GENERATE(false, true);
    auto const nulls_first = GENERATE(false, true);
    auto const dir         = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
    auto const nulls =
      (nulls_first != descending) ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
    auto const d_hi = std::numeric_limits<std::int32_t>::max();
    auto const kv   = [&](std::optional<std::int32_t> v) -> window_key_value {
      if (!v) { return {dt_type, std::monostate{}}; }
      return {dt_type, static_cast<__int128_t>(*v)};
    };

    std::vector<std::optional<std::int32_t>> raw_dates{
      std::nullopt,
      std::nullopt,
      -d_hi,
      -d_hi,
      -d_hi,
      -d_hi + 3,
      100,
      d_hi - 3,
      d_hi,
      d_hi,
      d_hi,
    };
    window_order const order{{1}, {dir}, {nulls}};
    window_key_spec const spec{{}, order};
    std::stable_sort(raw_dates.begin(), raw_dates.end(), [&](auto const& a, auto const& b) {
      return compare_window_keys(spec, {kv(a)}, {kv(b)}) < 0;
    });

    std::vector<std::optional<std::int32_t>> payload(raw_dates.size());
    for (std::size_t i = 0; i < raw_dates.size(); ++i) {
      payload[i] = static_cast<std::int32_t>(1 + i);
    }
    auto const null_cnt =
      static_cast<cudf::size_type>(std::count(raw_dates.begin(), raw_dates.end(), std::nullopt));
    auto id_col       = make_nullable_i32(payload, stream, mr);
    auto raw_key_col  = make_nullable_i32(raw_dates, stream, mr);
    auto key_contents = raw_key_col->release();
    auto dt_col       = std::make_unique<cudf::column>(dt_type,
                                                 static_cast<cudf::size_type>(raw_dates.size()),
                                                 std::move(*key_contents.data),
                                                 std::move(*key_contents.null_mask),
                                                 null_cnt);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::move(id_col));
    cols.push_back(std::move(dt_col));
    cudf::table const uncut(std::move(cols));

    std::vector<framed_aggregate> const aggs{
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{1, false}, frame_range_offset{2, false}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{2, true}, frame_range_offset{1, true}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{2, false}, frame_range_offset{1, false}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_unbounded{}, frame_range_offset{10, true}}},
      {aggregate_id::count_star,
       0,
       {frame_unit::range, frame_range_offset{10, false}, frame_unbounded{}}},
      {aggregate_id::sum,
       0,
       {frame_unit::range, frame_range_offset{1, false}, frame_range_offset{2, false}}},
    };
    auto const plan       = plan_framed_window({i32, dt_type}, {}, order, aggs);
    auto const uncut_eval = evaluate_framed_window(plan, uncut.view(), stream, mr);

    std::vector<std::vector<cudf::size_type>> const cut_sets{
      {0, 1, 2, 4, 6, 8, 9, 11},
      {0, 2, 3, 5, 7, 10, 11},
      {0, 3, 6, 9, 11},
    };
    std::array<cudf::size_type, 1> const key_cols{1};
    for (auto const& cuts : cut_sets) {
      window_range_index index;
      std::vector<cudf::table_view> batch_views;
      for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
        auto v = cudf::slice(uncut.view(), {cuts[b], cuts[b + 1]}, stream).front();
        batch_views.push_back(v);
        auto [fk, lk] = extract_endpoint_keys(v, key_cols, 0, v.num_rows(), stream, mr);
        index.record({b, v.num_rows(), 64, std::move(fk), std::move(lk)});
      }
      index.finalize();
      auto const descs        = index.descriptors();
      auto const source_plans = build_source_ghost_plans(descs, plan);

      std::vector<std::vector<std::pair<std::size_t, std::pair<cudf::size_type, cudf::size_type>>>>
        per_primary(descs.size());
      for (std::size_t b = 0; b < descs.size(); ++b) {
        per_primary[b].push_back({b, {0, descs[b].rows}});
        for (auto const& t : source_plans[b]) {
          for (auto const& iv :
               resolve_batch_slices_on_device(descs[b],
                                              t.requests,
                                              plan,
                                              batch_views[b].select(plan.input_columns),
                                              stream,
                                              mr)) {
            per_primary[t.target_primary].push_back({b, iv});
          }
        }
      }

      for (std::size_t p = 0; p < descs.size(); ++p) {
        auto& entries = per_primary[p];
        std::sort(entries.begin(), entries.end());
        std::vector<cudf::table_view> views;
        cudf::size_type cursor_offset = 0;
        for (auto const& [b, iv] : entries) {
          if (b < p) { cursor_offset += (iv.second - iv.first); }
          views.push_back(
            cudf::slice(batch_views[b].select(plan.input_columns), {iv.first, iv.second}, stream)
              .front());
        }
        auto concat = cudf::concatenate(views, stream, mr);
        auto eval   = evaluate_active_framed_window(
          plan, concat->view(), cursor_offset, descs[p].rows, stream, mr);
        for (cudf::size_type c = 0; c < uncut_eval->num_columns(); ++c) {
          auto exp =
            cudf::slice(uncut_eval->view().column(c), {cuts[p], cuts[p + 1]}, stream).front();
          CHECK(sirius::test::operator_utils::copy_validity_to_host(eval->view().column(c)) ==
                sirius::test::operator_utils::copy_validity_to_host(exp));
          if (c == 5) {
            auto const av = sirius::test::operator_utils::copy_column_to_host<__int128_t>(
              eval->view().column(c), stream);
            auto const ev =
              sirius::test::operator_utils::copy_column_to_host<__int128_t>(exp, stream);
            auto const val = sirius::test::operator_utils::copy_validity_to_host(exp);
            for (std::size_t r = 0; r < val.size(); ++r) {
              if (val[r]) { CHECK(av[r] == ev[r]); }
            }
          } else {
            CHECK(sirius::test::operator_utils::copy_column_to_host<std::int64_t>(
                    eval->view().column(c), stream) ==
                  sirius::test::operator_utils::copy_column_to_host<std::int64_t>(exp, stream));
          }
        }
      }
    }
  }
}

TEST_CASE("Window carries reset at partition boundaries", "[window_index][window_carry]")
{
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const i64 = cudf::data_type{cudf::type_id::INT64};
  auto const key = [i32](int value) {
    return window_key_tuple{{i32, static_cast<__int128_t>(value)}};
  };
  auto const count = [i64](int value) {
    return window_carry_state{{i64, static_cast<__int128_t>(value)}};
  };

  framed_window_plan plan;
  plan.requests.push_back({0, window_aggregate_plan::aggregation::count_all, i64});
  std::vector<window_range_descriptor> const ranges{
    {0, 2, 0, key(1), key(1), {count(2), count(2)}},
    {2, 3, 0, key(1), key(1), {count(3), count(3)}},
    {5, 7, 0, key(1), key(2), {count(4), count(3)}},
    {6, 2, 0, key(2), key(2), {count(2), count(2)}},
    {9, 1, 0, key(3), key(3), {count(1), count(1)}},
  };
  auto const carries = scan_window_group_carries(window_key_spec{{0}, {}}, plan, ranges);
  REQUIRE(carries[0].preceding.empty());
  REQUIRE(carries[0].following == count(7));
  REQUIRE(carries[1].preceding == count(2));
  REQUIRE(carries[1].following == count(4));
  REQUIRE(carries[2].preceding == count(5));
  REQUIRE(carries[2].following == count(2));
  REQUIRE(carries[3].preceding == count(3));
  REQUIRE(carries[3].following.empty());
  REQUIRE(carries[4].preceding.empty());
  REQUIRE(carries[4].following.empty());
}
