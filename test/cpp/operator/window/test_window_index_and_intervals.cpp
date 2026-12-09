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
#include "op/sirius_physical_window_index.hpp"
#include "op/window/framed.hpp"
#include "op/window/range_index.hpp"
#include "operator/operator_test_utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <catch.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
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

// Compute exact ordered member row_ids for `frame` at row `row_idx` of `rows` (already sorted).
std::vector<std::int32_t> reference_frame_members(std::vector<test_row> const& rows,
                                                  std::size_t row_idx,
                                                  bool partitioned,
                                                  cudf::order dir,
                                                  cudf::null_order nulls,
                                                  window_frame const& frame,
                                                  std::int64_t detached_shift = 0)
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
    auto const rel = [](frame_bound const& b, bool is_start) -> std::optional<std::int64_t> {
      if (std::holds_alternative<frame_unbounded>(b)) { return std::nullopt; }
      if (std::holds_alternative<frame_current_row>(b)) { return 0; }
      auto const& off = std::get<frame_row_offset>(b);
      return off.preceding ? -off.rows : off.rows;
    };
    auto s_rel = rel(frame.start, true);
    auto e_rel = rel(frame.end, false);
    if (s_rel && e_rel && *s_rel > *e_rel) { return {}; }
    if (detached_shift != 0 && s_rel && e_rel) {
      if (*e_rel < 0) {
        *s_rel += detached_shift;
        *e_rel += detached_shift;
      } else {
        *s_rel -= detached_shift;
        *e_rel -= detached_shift;
      }
    }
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

  // RANGE frame over single order key.
  auto const cur_k = kv(rows[row_idx].key);
  auto const cmp_k = [&](window_key_value const& a, window_key_value const& b) {
    return compare_window_key_value(a, b, dir, nulls);
  };

  auto const rel_pos = [](frame_bound const& b, bool is_start) -> __int128_t {
    constexpr auto inf = std::numeric_limits<__int128_t>::max();
    if (std::holds_alternative<frame_unbounded>(b)) { return is_start ? -inf : inf; }
    if (std::holds_alternative<frame_current_row>(b)) { return 0; }
    auto const& off = std::get<frame_range_offset>(b);
    return off.preceding ? -off.delta : off.delta;
  };
  bool const reversed = rel_pos(frame.start, true) > rel_pos(frame.end, false);
  if (reversed && !cur_k.is_null()) { return {}; }

  auto const to_ep = [](frame_bound const& b, bool is_start) -> framed_window_plan::range_endpoint {
    using kind = framed_window_plan::range_endpoint::kind;
    if (std::holds_alternative<frame_unbounded>(b)) { return {kind::unbounded, 0}; }
    if (std::holds_alternative<frame_current_row>(b)) { return {kind::current_row, 0}; }
    auto const& off = std::get<frame_range_offset>(b);
    return {kind::offset, off.preceding == is_start ? off.delta : -off.delta};
  };
  auto const s_ep = to_ep(frame.start, true);
  auto const e_ep = to_ep(frame.end, false);

  std::vector<std::int32_t> members;
  for (std::size_t j = grp_begin; j < grp_end; ++j) {
    auto const cand_k = kv(rows[j].key);
    if (reversed) {
      if (cand_k.is_null()) { members.push_back(rows[j].row_id); }
      continue;
    }
    if (s_ep.type != framed_window_plan::range_endpoint::kind::unbounded) {
      auto const lo_k = offset_range_endpoint_value(cur_k, s_ep, true, dir);
      if (cur_k.is_null()) {
        if (!cand_k.is_null()) { continue; }
      } else {
        if (cand_k.is_null() || cmp_k(cand_k, lo_k) < 0) { continue; }
      }
    }
    if (e_ep.type != framed_window_plan::range_endpoint::kind::unbounded) {
      auto const hi_k = offset_range_endpoint_value(cur_k, e_ep, false, dir);
      if (cur_k.is_null()) {
        if (!cand_k.is_null()) { continue; }
      } else {
        if (cand_k.is_null() || cmp_k(cand_k, hi_k) > 0) { continue; }
      }
    }
    members.push_back(rows[j].row_id);
  }
  return members;
}

}  // namespace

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
  // Partition 1 gets two slices to merge; partition 3 gets one; partition 5 gets one.
  sort_repo.add_data_batch(make_batch({{0, 1, 10}, {2, 1, 20}}), 1);
  sort_repo.add_data_batch(make_batch({{1, 1, 15}}), 1);
  sort_repo.add_data_batch(make_batch({{3, 1, 20}, {4, 1, std::nullopt}}), 3);
  sort_repo.add_data_batch(make_batch({{5, 2, 5}}), 5);

  auto merge_port  = std::make_unique<sirius_physical_operator::port>();
  merge_port->repo = &sort_repo;
  merge_port->type = MemoryBarrierType::FULL;
  merge_ptr->add_port("default", std::move(merge_port));

  // Wire ordered repository into a consumer WINDOW.
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto plan      = plan_framed_window(
    {i32, i32, i32}, {1}, key_spec.order, {{aggregate_id::count_star, 0, default_window_frame()}});
  auto out_types = types;
  out_types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
  sirius_physical_window consumer(out_types, types, 3, plan, 6, framed_cut_mode::full_key);
  cucascade::shared_data_repository ordered_repo;
  auto window_port  = std::make_unique<sirius_physical_operator::port>();
  window_port->repo = &ordered_repo;
  window_port->type = MemoryBarrierType::FULL;
  consumer.add_port("default", std::move(window_port));
  index_op.add_next_port_after_sink({&consumer, "default", {}});

  // Execute tasks out of position order and simulate a retry on position 3 before sink.
  std::vector<std::unique_ptr<operator_data>> tasks;
  while (auto task_in = merge_ptr->get_next_task_input_data()) {
    tasks.push_back(std::move(task_in));
  }
  REQUIRE(tasks.size() == 3);

  for (std::size_t idx : {2U, 0U, 1U}) {
    dynamic_cast<pipelineable_operator_data&>(*tasks[idx]).prepare_for_processing(&space, stream);
    auto merged = merge_ptr->execute(*tasks[idx], stream);
    dynamic_cast<pipelineable_operator_data&>(*merged).prepare_for_processing(&space, stream);
    if (idx == 1U) {
      // Simulate a retry overwriting descriptor at position 3 before publication.
      (void)index_op.execute(*merged, stream);
    }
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

TEST_CASE("repository claims skip unreachable gap batches and pop on the final claimant",
          "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  // Four single-group batches on ascending key:
  // pos 10: [0, 10]
  // pos 20: [50, 60]   (gap for pos 40's displaced 100..90 PRECEDING frame)
  // pos 30: [70, 80]   (sparse boundary: bbox [70, 80] overlaps [5, 15]? No; let pos 10 be [0, 12]
  //                     and pos 15 be [8, 40] where keys are {8, 40} so [10, 20] trims empty!)
  // pos 40: [100, 105]
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  window_order const order{{1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
  window_frame const displaced{
    frame_unit::range, frame_range_offset{90, true}, frame_range_offset{85, true}};
  auto const plan = plan_framed_window({i32, i32}, {}, order, {{aggregate_id::sum, 0, displaced}});

  auto const kv = [&](std::int32_t v) -> window_key_tuple { return {{i32, v}}; };
  std::vector<window_range_descriptor> const descs{
    {10, 2, 64, kv(0), kv(12)},     // batch 0: overlaps [10, 20]
    {15, 2, 64, kv(8), kv(40)},     // batch 1: bbox [8, 40] overlaps [10, 20], even if sparse!
    {25, 2, 64, kv(50), kv(60)},    // batch 2: wholly in the gap for cursor 3 ([100, 105])
    {40, 2, 64, kv(100), kv(105)},  // batch 3: cursor wants [10, 20] -> claims {0, 1, 3}, skips 2!
  };

  window_repository_claims claims(descs, plan);
  REQUIRE(claims.num_primaries() == 4);
  // Cursor 3 ([100, 105]) needs keys [10, 20]: claims batches 0, 1, and itself (3), NOT batch 2!
  CHECK(std::vector<std::size_t>(claims.claimed_batches_for(3).begin(),
                                 claims.claimed_batches_for(3).end()) ==
        std::vector<std::size_t>{0, 1, 3});
  // Batch 2 is claimed ONLY by its own primary task 2.
  CHECK(claims.initial_claim_count(2) == 1);
  // Batches 0 and 1 are claimed by themselves and by cursor 3.
  CHECK(claims.initial_claim_count(0) == 2);
  CHECK(claims.initial_claim_count(1) == 2);

  cucascade::shared_data_repository repo;
  for (auto const& d : descs) {
    auto b = sirius::make_data_batch(
      make_test_table({{1, 0, 1}, {2, 0, 2}}, /*partitioned=*/false, stream, mr),
      space,
      stream,
      sirius::telemetry::batch_telemetry_info{});
    repo.add_data_batch_at_position(b, d.position);
  }
  REQUIRE(repo.total_size() == 4);

  // Claim primary 0: batch 0 still has 1 remaining claim (from primary 3), so pos 10 stays!
  auto c0 = claims.claim_next(repo);
  REQUIRE(c0.has_value());
  CHECK(c0->neighbours.empty());
  CHECK(repo.get_data_batch_by_position(10) != nullptr);

  // Claim primary 1: pos 15 stays for primary 3.
  auto c1 = claims.claim_next(repo);
  REQUIRE(c1.has_value());
  CHECK(repo.get_data_batch_by_position(15) != nullptr);

  // Claim primary 2: batch 2 had only 1 claim, so pos 25 is popped immediately!
  auto c2 = claims.claim_next(repo);
  REQUIRE(c2.has_value());
  CHECK(repo.get_data_batch_by_position(25) == nullptr);

  // Claim primary 3: pops pos 10, pos 15, and pos 40, leaving the repository completely empty!
  auto c3 = claims.claim_next(repo);
  REQUIRE(c3.has_value());
  REQUIRE(c3->neighbours.size() == 2);
  CHECK(c3->neighbours[0].first == 0);
  CHECK(c3->neighbours[1].first == 1);
  CHECK(repo.all_empty());
  CHECK_FALSE(claims.claim_next(repo).has_value());
}

TEST_CASE("planned concatenation preserves exact frame-member row IDs across cut placements",
          "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  auto const partitioned = GENERATE(false, true);
  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  auto const detached    = GENERATE(false, true);
  CAPTURE(partitioned, descending, nulls_first, detached);

  auto const dir = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls =
    (nulls_first != descending) ? cudf::null_order::BEFORE : cudf::null_order::AFTER;

  // Build a 12-row dataset with sparse keys, duplicate peer runs, NULL order keys, and (when
  // partitioned) NULL and multi-group partitions so cuts hit mixed-group cursors and peer runs.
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

  // Sibling frames: unbounded, bounded, peer-only, offset RANGE (including displaced and reversed),
  // and ROWS (bounded, displaced preceding/following, and reversed).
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

  // Check both multi-sibling union plans and isolated displaced frames (so gap skipping is tested
  // without a wider sibling filling the gap, as well as with siblings filling it).
  std::vector<std::vector<window_frame>> const frame_bundles{
    frames,
    {{frame_unit::range, frame_range_offset{35, true}, frame_range_offset{20, true}}},
    {{frame_unit::rows, frame_row_offset{4, true}, frame_row_offset{2, true}}},
    {{frame_unit::rows, frame_row_offset{2, false}, frame_row_offset{4, false}}},
  };

  auto uncut_device   = make_test_table(rows, partitioned, stream, mr);
  std::size_t const n = rows.size();

  // Enumerate cut placements: single batch, all 1-cut splits, and representative 2-cut and 3-cut
  // splits (including 1-row batches, peer-splitting cuts, and mixed-group batches).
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
        // Leave intentional position gaps (`b * 3 + 1`) to exercise sparse range positions.
        index.record({b * 3 + 1, view.num_rows(), 64, std::move(fk), std::move(lk)});
      }
      index.finalize();
      auto const descs = index.descriptors();
      REQUIRE(descs.size() == num_batches);

      for (std::size_t primary = 0; primary < num_batches; ++primary) {
        auto [segments, cursor_seg] = build_cursor_segments(descs, primary);
        auto const planned = plan_window_interval(std::move(segments), cursor_seg, plan, detached);

        std::vector<window_resolved_slice> resolved_slices;
        for (auto const b : planned.claimed_batches) {
          auto per_batch =
            resolve_batch_slices_on_device(planned, plan, b, batch_views[b], stream, mr);
          resolved_slices.insert(resolved_slices.end(), per_batch.begin(), per_batch.end());
        }
        auto const resolved =
          finalize_resolved_window_slices(planned, descs, plan, std::move(resolved_slices));

        // Assemble the host rows of the planned concatenation and verify strict source order.
        std::vector<test_row> concat_rows;
        std::vector<cudf::table_view> concat_views;
        for (auto const& s : resolved.slices) {
          auto const global_begin = cuts[s.batch_index] + s.begin_row;
          auto const global_end   = cuts[s.batch_index] + s.end_row;
          for (auto r = global_begin; r < global_end; ++r) {
            concat_rows.push_back(rows[static_cast<std::size_t>(r)]);
          }
          concat_views.push_back(
            cudf::slice(batch_views[s.batch_index], {s.begin_row, s.end_row}, stream).front());
        }
        for (std::size_t i = 1; i < concat_rows.size(); ++i) {
          REQUIRE(concat_rows[i - 1].row_id < concat_rows[i].row_id);
        }
        REQUIRE(resolved.cursor_rows == cuts[primary + 1] - cuts[primary]);

        // Compare exact ordered frame-member row IDs for every cursor row and every sibling frame.
        for (cudf::size_type c_row = 0; c_row < resolved.cursor_rows; ++c_row) {
          auto const uncut_idx  = static_cast<std::size_t>(cuts[primary] + c_row);
          auto const concat_idx = static_cast<std::size_t>(resolved.cursor_offset + c_row);
          REQUIRE(concat_rows[concat_idx].row_id == rows[uncut_idx].row_id);

          for (std::size_t f_idx = 0; f_idx < plan.frames.size(); ++f_idx) {
            auto const expected_members = reference_frame_members(
              rows, uncut_idx, partitioned, dir, nulls, plan.frames[f_idx].definition);
            auto const actual_members =
              reference_frame_members(concat_rows,
                                      concat_idx,
                                      partitioned,
                                      dir,
                                      nulls,
                                      plan.frames[f_idx].definition,
                                      resolved.detached_row_shifts[f_idx]);
            REQUIRE(actual_members == expected_members);
          }
        }

        // Also run the GPU framed evaluator on the concatenated slices and verify exact match!
        auto concat_table  = cudf::concatenate(concat_views, stream, mr);
        auto adjusted_plan = apply_detached_row_shifts(plan, resolved.detached_row_shifts);
        auto concat_eval = evaluate_framed_window(adjusted_plan, concat_table->view(), stream, mr);
        for (cudf::size_type out_col = 0; out_col < uncut_eval->num_columns(); ++out_col) {
          auto expected_slice =
            cudf::slice(
              uncut_eval->view().column(out_col), {cuts[primary], cuts[primary + 1]}, stream)
              .front();
          auto actual_slice =
            cudf::slice(concat_eval->view().column(out_col),
                        {resolved.cursor_offset, resolved.cursor_offset + resolved.cursor_rows},
                        stream)
              .front();
          stream.sync();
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
  "full-key framed window subdivides oversized cursors and fails irreducible one-row cursors",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  // Schema: [row_id (payload), group, order_key, arg (hidden)].
  std::vector<test_row> const rows{
    {10, 1, 1},
    {20, 1, 2},
    {30, 1, 2},
    {40, 1, 2},
    {50, 1, 3},
    {60, 1, 4},
    {70, 2, 1},
    {80, 2, 2},
    {90, 2, 2},
    {100, 2, 5},
  };
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  window_order const order{{2}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}};
  std::vector<framed_aggregate> const aggs{
    {aggregate_id::sum,
     0,
     {frame_unit::rows, frame_row_offset{2, true}, frame_row_offset{1, false}}},
    {aggregate_id::count_star, 0, {frame_unit::range, frame_unbounded{}, frame_current_row{}}},
    {aggregate_id::max,
     0,
     {frame_unit::rows, frame_row_offset{2, true}, frame_row_offset{1, true}}},
  };
  auto const plan = plan_framed_window({i32, i32, i32}, {1}, order, aggs);

  auto uncut_table = make_test_table(rows, /*partitioned=*/true, stream, mr);
  auto expected    = evaluate_framed_window(plan, uncut_table->view(), stream, mr);

  duckdb::vector<sirius::logical_type> const prepared{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::INTEGER)};
  duckdb::vector<sirius::logical_type> const outputs{
    sirius::logical_type::make(sirius::type_id::INTEGER),
    sirius::logical_type::make(sirius::type_id::HUGEINT),
    sirius::logical_type::make(sirius::type_id::BIGINT),
    sirius::logical_type::make(sirius::type_id::INTEGER)};

  auto run_split_window = [&](std::optional<std::size_t> max_concat_rows,
                              std::optional<std::size_t> max_cursor_bytes,
                              std::size_t& out_subdivisions) {
    sirius_physical_window window(
      outputs, prepared, /*input_width=*/1, plan, rows.size(), framed_cut_mode::full_key);
    window.set_max_concatenated_rows_for_testing(max_concat_rows);
    window.set_max_cursor_bytes_for_testing(max_cursor_bytes);

    window_key_spec const key_spec{{1}, order};
    sirius_physical_window_index index_op(
      prepared, rows.size(), key_spec, {}, window.range_index());
    cucascade::shared_data_repository ordered_repo;
    auto port  = std::make_unique<sirius_physical_operator::port>();
    port->repo = &ordered_repo;
    port->type = MemoryBarrierType::FULL;
    window.add_port("default", std::move(port));
    index_op.add_next_port_after_sink({&window, "default", {}});

    // Cut inside both group 1's peer run of key=2 and group 2's peer run of key=2: [0..3), [3..8),
    // [8..10).
    std::vector<cudf::size_type> const cuts{0, 3, 8, 10};
    for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
      auto slice_view = cudf::slice(uncut_table->view(), {cuts[b], cuts[b + 1]}, stream).front();
      auto batch = sirius::make_data_batch(std::make_unique<cudf::table>(slice_view, stream, mr),
                                           space,
                                           stream,
                                           sirius::telemetry::batch_telemetry_info{});
      pipelineable_operator_data in({batch}, b * 2);
      in.prepare_for_processing(&space, stream);
      auto indexed = index_op.execute(in, stream);
      index_op.sink(*indexed, stream);
    }

    std::vector<cudf::table_view> emitted_views;
    std::vector<cucascade::read_only_data_batch> keep_alive;
    while (auto task_in = window.get_next_task_input_data()) {
      dynamic_cast<pipelineable_operator_data&>(*task_in).prepare_for_processing(&space, stream);
      auto task_out = window.execute(*task_in, stream);
      auto ro_list  = dynamic_cast<pipelineable_operator_data&>(*task_out).get_read_only_batches();
      for (auto& ro : ro_list) {
        emitted_views.push_back(sirius::get_cudf_table_view(ro));
        keep_alive.push_back(std::move(ro));
      }
    }
    REQUIRE(ordered_repo.all_empty());
    out_subdivisions = window.subdivision_count();
    return cudf::concatenate(emitted_views, stream, mr);
  };

  SECTION("row-limit cap subdivides multi-row cursors and matches uncut output in order")
  {
    // Middle batch [3..8) has 5 cursor rows plus ghosts from both [0..3) and [8..10), exceeding a
    // 7-row concatenated cap until subdivided; every 1-row/2-row sub-cursor fits within 7 rows!
    std::size_t subdivisions = 0;
    auto combined            = run_split_window(/*max_concat_rows=*/7, std::nullopt, subdivisions);
    CHECK(subdivisions > 0);
    REQUIRE(combined->num_rows() == static_cast<cudf::size_type>(rows.size()));
    CHECK(sirius::test::operator_utils::copy_column_to_host<std::int32_t>(
            combined->view().column(0), stream) ==
          std::vector<std::int32_t>{10, 20, 30, 40, 50, 60, 70, 80, 90, 100});
    CHECK(sirius::test::operator_utils::copy_column_to_host<__int128_t>(combined->view().column(1),
                                                                        stream) ==
          sirius::test::operator_utils::copy_column_to_host<__int128_t>(expected->view().column(0),
                                                                        stream));
    CHECK(sirius::test::operator_utils::copy_column_to_host<std::int64_t>(
            combined->view().column(2), stream) ==
          sirius::test::operator_utils::copy_column_to_host<std::int64_t>(
            expected->view().column(1), stream));
  }

  SECTION("irreducible one-row cursor exceeding row limit fails with capacity error")
  {
    // Group 1 has 6 rows total and the RANGE UNBOUNDED PRECEDING frame at row 5 reads all 6 rows,
    // so a concatenated row cap of 3 cannot even evaluate a 1-row cursor.
    std::size_t subdivisions = 0;
    CHECK_THROWS_WITH(run_split_window(/*max_concat_rows=*/3, std::nullopt, subdivisions),
                      Catch::Matchers::ContainsSubstring("one-row cursor exceeds cuDF row limit"));
  }

  SECTION("irreducible one-row cursor exceeding memory budget fails with capacity error")
  {
    std::size_t subdivisions = 0;
    CHECK_THROWS_WITH(
      run_split_window(std::nullopt, /*max_cursor_bytes=*/16, subdivisions),
      Catch::Matchers::ContainsSubstring("one-row cursor exceeds GPU memory capacity"));
  }
}

TEST_CASE(
  "offset RANGE and detached windows handle saturated endpoints, non-adjacent batches and "
  "partial-gap siblings",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  auto const descending  = GENERATE(false, true);
  auto const nulls_first = GENERATE(false, true);
  CAPTURE(descending, nulls_first);

  auto const dir = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  auto const nulls =
    (nulls_first != descending) ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const kv  = [&](std::optional<std::int32_t> v) -> window_key_value {
    if (!v) { return {i32, std::monostate{}}; }
    return {i32, static_cast<__int128_t>(*v)};
  };

  SECTION("saturated endpoints near INT32 limits match uncut evaluation across cuts")
  {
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
    };
    auto const plan       = plan_framed_window({i32, i32}, {}, order, aggs);
    auto const uncut      = make_test_table(rows, /*partitioned=*/false, stream, mr);
    auto const uncut_eval = evaluate_framed_window(plan, uncut->view(), stream, mr);

    std::vector<cudf::size_type> const cuts{0, 2, 4, 6};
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
    auto const descs = index.descriptors();

    for (std::size_t p = 0; p < descs.size(); ++p) {
      auto [segments, cseg] = build_cursor_segments(descs, p);
      auto const planned    = plan_window_interval(std::move(segments), cseg, plan, true);
      std::vector<window_resolved_slice> slices;
      for (auto const b : planned.claimed_batches) {
        auto bs = resolve_batch_slices_on_device(planned, plan, b, batch_views[b], stream, mr);
        slices.insert(slices.end(), bs.begin(), bs.end());
      }
      auto const resolved =
        finalize_resolved_window_slices(planned, descs, plan, std::move(slices));
      std::vector<cudf::table_view> views;
      for (auto const& s : resolved.slices) {
        views.push_back(
          cudf::slice(batch_views[s.batch_index], {s.begin_row, s.end_row}, stream).front());
      }
      auto concat = cudf::concatenate(views, stream, mr);
      auto eval   = evaluate_framed_window(
        plan, concat->view(), resolved.cursor_offset, resolved.cursor_rows, stream, mr);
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
                  eval->view().column(1), stream) ==
                sirius::test::operator_utils::copy_column_to_host<std::int64_t>(exp, stream));
        }
      }
    }
  }

  SECTION(
    "detached ROWS skips interior gap batches and shifts coordinates even when a sibling "
    "partially fills the gap")
  {
    // 5 single-group batches of 3 rows each (15 rows total):
    // batch 0: [0..3), batch 1: [3..6), batch 2: [6..9), batch 3: [9..12), batch 4: [12..15).
    // For cursor = batch 4 ([12..15), width 3):
    // - Frame 0: ROWS BETWEEN 10 PRECEDING AND 8 PRECEDING -> needs rows [2..7), touching batch 0
    //   [2..3) and batch 1 [0..3) andbatch 2 [0..1), completely skipping batch 3 ([9..12))!
    //   Wait: let's use ROWS BETWEEN 11 PRECEDING AND 9 PRECEDING -> needs rows [1..6), touching
    //   ONLY batch 0 [1..3) and batch 1 [0..3), skipping BOTH batch 2 AND batch 3 (6 omitted rows)!
    // - When paired with sibling Frame 1: ROWS BETWEEN 2 PRECEDING AND CURRENT ROW -> retains
    //   batch 3 [1..3) (2 rows), while batch 2 (3 rows) + batch 3 [0..1) (1 row) = 4 rows stay
    //   omitted, so detached_row_shifts[0] == 4!
    std::vector<test_row> rows;
    for (int i = 0; i < 15; ++i) {
      rows.push_back({100 + i, 1, descending ? (150 - i * 10) : (i * 10)});
    }
    window_order const order{{2}, {dir}, {nulls}};
    window_frame const detached_f{
      frame_unit::rows, frame_row_offset{11, true}, frame_row_offset{9, true}};
    window_frame const partial_sibling{
      frame_unit::rows, frame_row_offset{2, true}, frame_current_row{}};

    auto uncut = make_test_table(rows, /*partitioned=*/true, stream, mr);
    std::vector<cudf::size_type> const cuts{0, 3, 6, 9, 12, 15};
    window_range_index index;
    std::vector<cudf::table_view> batch_views;
    std::array<cudf::size_type, 2> const key_cols{1, 2};
    for (std::size_t b = 0; b + 1 < cuts.size(); ++b) {
      auto v = cudf::slice(uncut->view(), {cuts[b], cuts[b + 1]}, stream).front();
      batch_views.push_back(v);
      auto [fk, lk] = extract_endpoint_keys(v, key_cols, 0, v.num_rows(), stream, mr);
      index.record({b, v.num_rows(), 64, std::move(fk), std::move(lk)});
    }
    index.finalize();
    auto const descs = index.descriptors();

    // Case 1: isolated detached ROWS skips batches 2 and 3 completely (shift H = 6).
    {
      auto const plan =
        plan_framed_window({i32, i32, i32}, {1}, order, {{aggregate_id::sum, 0, detached_f}});
      auto [segments, cseg] = build_cursor_segments(descs, 4);
      auto const planned    = plan_window_interval(std::move(segments), cseg, plan, true);
      CHECK(planned.claimed_batches == std::vector<std::size_t>{0, 1, 4});
      std::vector<window_resolved_slice> slices;
      for (auto const b : planned.claimed_batches) {
        auto bs = resolve_batch_slices_on_device(planned, plan, b, batch_views[b], stream, mr);
        slices.insert(slices.end(), bs.begin(), bs.end());
      }
      auto const resolved =
        finalize_resolved_window_slices(planned, descs, plan, std::move(slices));
      REQUIRE(resolved.detached_row_shifts == std::vector<std::int64_t>{6});
    }

    // Case 2: paired with a sibling that retains the tail of batch 3 -> skips batch 2 + batch 3[0],
    // so shift H = 4, and GPU evaluation matches uncut output!
    {
      auto const plan = plan_framed_window(
        {i32, i32, i32},
        {1},
        order,
        {{aggregate_id::sum, 0, detached_f}, {aggregate_id::sum, 0, partial_sibling}});
      auto const uncut_eval = evaluate_framed_window(plan, uncut->view(), stream, mr);

      auto [segments, cseg] = build_cursor_segments(descs, 4);
      auto const planned    = plan_window_interval(std::move(segments), cseg, plan, true);
      CHECK(planned.claimed_batches == std::vector<std::size_t>{0, 1, 3, 4});

      std::vector<window_resolved_slice> slices;
      for (auto const b : planned.claimed_batches) {
        auto bs = resolve_batch_slices_on_device(planned, plan, b, batch_views[b], stream, mr);
        slices.insert(slices.end(), bs.begin(), bs.end());
      }
      auto const resolved =
        finalize_resolved_window_slices(planned, descs, plan, std::move(slices));
      REQUIRE(resolved.detached_row_shifts == std::vector<std::int64_t>{4, 0});

      std::vector<cudf::table_view> views;
      for (auto const& s : resolved.slices) {
        views.push_back(
          cudf::slice(batch_views[s.batch_index], {s.begin_row, s.end_row}, stream).front());
      }
      auto concat   = cudf::concatenate(views, stream, mr);
      auto adjusted = apply_detached_row_shifts(plan, resolved.detached_row_shifts);
      auto eval     = evaluate_framed_window(
        adjusted, concat->view(), resolved.cursor_offset, resolved.cursor_rows, stream, mr);

      for (cudf::size_type c = 0; c < 2; ++c) {
        auto exp = cudf::slice(uncut_eval->view().column(c), {12, 15}, stream).front();
        CHECK(sirius::test::operator_utils::copy_column_to_host<__int128_t>(eval->view().column(c),
                                                                            stream) ==
              sirius::test::operator_utils::copy_column_to_host<__int128_t>(exp, stream));
      }
    }
  }
}
