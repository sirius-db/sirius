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
    auto const route =
      make_window_ordered_range_route(index, *fragment, spec, endpoint, side, stream, mr);
    uploaded += route.owners.size();
    comparisons += route.host_comparisons;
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
