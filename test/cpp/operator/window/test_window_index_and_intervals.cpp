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
#include <limits>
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
      if (cur_k.is_null()) {
        if (!cand_k.is_null()) { continue; }
      } else {
        auto const lo_k = offset_range_endpoint_value(cur_k, s_ep, true, dir);
        if (!lo_k || cand_k.is_null() || cmp_k(cand_k, *lo_k) < 0) { continue; }
      }
    }
    if (e_ep.type != framed_window_plan::range_endpoint::kind::unbounded) {
      if (cur_k.is_null()) {
        if (!cand_k.is_null()) { continue; }
      } else {
        auto const hi_k = offset_range_endpoint_value(cur_k, e_ep, false, dir);
        if (!hi_k || cand_k.is_null() || cmp_k(cand_k, *hi_k) > 0) { continue; }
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
  stream.sync();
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
  "offset RANGE endpoints handle saturation and inward domain overflow without fencepost ghosts",
  "[window][window_index][gpu]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto& space  = *manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  auto mr      = sirius::test::operator_utils::get_resource_ref(space);
  auto stream  = space.acquire_stream();

  auto const i8  = cudf::data_type{cudf::type_id::INT8};
  auto const i32 = cudf::data_type{cudf::type_id::INT32};

  SECTION("inward displaced saturation returns nullopt instead of including extreme boundary key")
  {
    using ep = framed_window_plan::range_endpoint;
    // ASCENDING INT8: `10 FOLLOWING` as start (`delta = -10`) from 125 overflows past 127 -> empty.
    CHECK_FALSE(offset_range_endpoint_value(
                  {i8, __int128_t{125}}, ep{ep::kind::offset, -10}, true, cudf::order::ASCENDING)
                  .has_value());
    // ASCENDING INT8: `10 PRECEDING` as end (`delta = -10`) from -125 overflows past -128 -> empty.
    CHECK_FALSE(offset_range_endpoint_value(
                  {i8, __int128_t{-125}}, ep{ep::kind::offset, -10}, false, cudf::order::ASCENDING)
                  .has_value());
    // Outward saturation still clamps to domain limit so boundary keys are included.
    auto const outward_lo = offset_range_endpoint_value(
      {i8, __int128_t{-125}}, ep{ep::kind::offset, 10}, true, cudf::order::ASCENDING);
    REQUIRE(outward_lo.has_value());
    CHECK(std::get<__int128_t>(outward_lo->value) == -128);

    // Batch 0 = [-128, -128], Batch 1 = [-125, -120] under `RANGE BETWEEN 20 PRECEDING AND 10
    // PRECEDING`? Wait: for -120, -120 - 10 = -130 < -128, so even -120 overflows inward and must
    // NOT request batch 0!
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
        stream.sync();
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
    using ep              = framed_window_plan::range_endpoint;
    auto const dt_type    = cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    auto const ts_type    = cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
    constexpr auto d_inf  = static_cast<__int128_t>(std::numeric_limits<std::int32_t>::max());
    constexpr auto ts_inf = static_cast<__int128_t>(std::numeric_limits<std::int64_t>::max());

    for (auto const dir : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
      for (auto const delta : {__int128_t{-10}, __int128_t{0}, __int128_t{10}}) {
        for (auto const is_start : {false, true}) {
          CHECK(offset_range_endpoint_value(
                  {dt_type, d_inf}, ep{ep::kind::offset, delta}, is_start, dir) ==
                std::optional<window_key_value>{{dt_type, d_inf}});
          CHECK(offset_range_endpoint_value(
                  {dt_type, -d_inf}, ep{ep::kind::offset, delta}, is_start, dir) ==
                std::optional<window_key_value>{{dt_type, -d_inf}});
          CHECK(offset_range_endpoint_value(
                  {ts_type, ts_inf}, ep{ep::kind::offset, delta}, is_start, dir) ==
                std::optional<window_key_value>{{ts_type, ts_inf}});
          CHECK(offset_range_endpoint_value(
                  {ts_type, -ts_inf}, ep{ep::kind::offset, delta}, is_start, dir) ==
                std::optional<window_key_value>{{ts_type, -ts_inf}});
        }
      }
    }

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
          stream.sync();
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
