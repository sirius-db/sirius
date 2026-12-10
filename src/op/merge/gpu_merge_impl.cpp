/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/merge/gpu_merge_impl.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/batch_properties.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "log/logging.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/aggregate/carried_columns.hpp"
#include "op/aggregate/stddev.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/groupby.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
#include <numeric>
#include <string>
#include <utility>

namespace sirius {
namespace op {

namespace {

/// Reorders @p views, partials with one key column, by their first key. The first keys are
/// gathered into one small column, ordered on the device, and the order is read back with a
/// single synchronization. Ties keep their input order. Returns false and leaves @p views
/// untouched when a partial is empty or its key has nulls.
bool order_partials_by_first_key(std::vector<cudf::table_view>& views,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"sirius::merge::order_partials_by_first_key"};
  std::vector<cudf::column_view> first_rows;
  first_rows.reserve(views.size());
  for (auto const& view : views) {
    if (view.num_rows() == 0 || view.column(0).has_nulls()) { return false; }
    first_rows.push_back(cudf::slice(view.column(0), {0, 1}, stream)[0]);
  }
  auto const first_keys = cudf::concatenate(first_rows, stream, mr);
  auto const order      = cudf::stable_sorted_order(cudf::table_view({first_keys->view()}),
                                                    {cudf::order::ASCENDING},
                                                    {cudf::null_order::AFTER},
                                               stream,
                                               mr);
  std::vector<cudf::size_type> host_order(views.size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(host_order.data(),
                                order->view().data<cudf::size_type>(),
                                host_order.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  std::vector<cudf::table_view> ordered;
  ordered.reserve(views.size());
  for (auto const idx : host_order) {
    ordered.push_back(views[idx]);
  }
  views = std::move(ordered);
  return true;
}

/// Merges the grouped partials @p input_cudf_table_views; see
/// gpu_merge_impl::merge_grouped_aggregate. @p sorted_output, if given, is set when the result is
/// in ascending order of its single key.
std::unique_ptr<cudf::table> merge_grouped_views(
  std::vector<cudf::table_view> input_cudf_table_views,
  int num_group_cols,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  int num_carried,
  const carried_row_order& carried_order,
  const std::vector<bool>& is_wide_integer_sum,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  bool* sorted_output = nullptr)
{
  if (sorted_output != nullptr) { *sorted_output = false; }
  auto const layout = grouped_aggregate_layout{static_cast<std::size_t>(num_group_cols),
                                               aggregates.size(),
                                               static_cast<std::size_t>(num_carried)};
  if (static_cast<std::size_t>(input_cudf_table_views[0].num_columns()) != layout.num_columns()) {
    throw std::runtime_error(
      "`num columns = num_group_cols + num aggregates + num_carried` not true in "
      "`merge_grouped_aggregate()`");
  }
  if (std::ranges::any_of(carried_order.positions, [&](cudf::size_type position) {
        return position < 0 || position >= num_carried;
      })) {
    throw std::runtime_error(
      "`carried_order` names a column outside the carried columns in "
      "`merge_grouped_aggregate()`");
  }
  // Partials of sorted input batches are themselves sorted, and with a table pinned in key order
  // they cover consecutive key ranges. When the hash partitions upstream kept their input order
  // (they do for sorted input), ordering the partials by their first key then makes the
  // concatenation sorted, so the merge can use cuDF's sorted-keys path. The order is verified
  // after concatenation, so any other input keeps the hash path.
  auto const first_key_type   = input_cudf_table_views[0].column(0).type();
  bool const try_sorted_merge = num_group_cols == 1 && cudf::is_fixed_width(first_key_type) &&
                                !cudf::is_floating_point(first_key_type);
  if (try_sorted_merge) { order_partials_by_first_key(input_cudf_table_views, stream, mr); }

  // A wide integer SUM's partials are INT64, or DECIMAL128 where the batch could overflow INT64.
  // Concatenation needs one type per column, so once any batch carries DECIMAL128 the INT64
  // partials of that column are widened as well. The casts touch partial rows only.
  std::vector<cudf::size_type> wide_sum_cols;
  for (size_t i = 0; i < is_wide_integer_sum.size() && i < aggregates.size(); ++i) {
    if (is_wide_integer_sum[i]) {
      wide_sum_cols.push_back(static_cast<cudf::size_type>(layout.partial_column(i)));
    }
  }
  std::vector<std::unique_ptr<cudf::column>> widened_partials;
  for (auto const col_id : wide_sum_cols) {
    auto const has_wide = [&](cudf::table_view const& view) {
      return view.column(col_id).type() == wide_integer_sum_type();
    };
    if (std::ranges::none_of(input_cudf_table_views, has_wide)) { continue; }
    for (auto& view : input_cudf_table_views) {
      if (has_wide(view)) { continue; }
      widened_partials.push_back(
        cudf::cast(view.column(col_id), wide_integer_sum_type(), stream, mr));
      std::vector<cudf::column_view> columns(view.begin(), view.end());
      columns[col_id] = widened_partials.back()->view();
      view            = cudf::table_view(columns);
    }
  }
  auto concatenated = [&] {
    nvtx_scoped_range nvtx_range{"sirius::merge::concatenate_partials"};
    return cudf::concatenate(input_cudf_table_views, stream, mr);
  }();
  widened_partials.clear();

  // INT64 partials of a wide integer SUM are merged in INT64 only while their total magnitude
  // proves no group can overflow; otherwise the column is merged over DECIMAL128.
  std::vector<std::unique_ptr<cudf::column>> widened_inputs(aggregates.size());
  for (auto const col_id : wide_sum_cols) {
    auto const col = concatenated->view().column(col_id);
    if (col.type().id() == cudf::type_id::INT64 && partial_sums_may_overflow(col, stream, mr)) {
      widened_inputs[col_id - num_group_cols] =
        cudf::cast(col, wide_integer_sum_type(), stream, mr);
    }
  }

  // cudf::distinct keeps an arbitrary row, which only an unordered list may take.
  if (aggregates.empty() && num_carried > 0 && num_group_cols > 0 && carried_order.empty()) {
    auto deduped =
      detail::aggregate_carried_columns_only(concatenated->view(), num_group_cols, stream, mr);
    SIRIUS_LOG_DEBUG(
      "merge_grouped_agg: one row per key via cudf::distinct ({} batches, {} rows in, {} rows out)",
      input_cudf_table_views.size(),
      concatenated->num_rows(),
      deduped->num_rows());
    return deduped;
  }

  // Dictionary-encode STRING group keys when:
  //  1. Average string length >= 4 bytes (short strings hash nearly as fast as
  //     int32, so the encode/decode overhead is not worthwhile), AND
  //  2. NDV / row_count < 10% (high-cardinality columns produce huge
  //     dictionaries that negate the hashing benefit).
  // The avg_len check is O(1) (single offset read) and gates the more
  // expensive HLL-based NDV estimate.
  constexpr double dict_encode_min_avg_len = 8.0;
  constexpr double dict_encode_max_ratio   = 0.10;
  std::vector<std::unique_ptr<cudf::column>> encoded_key_owners;
  std::vector<cudf::column_view> group_cols;
  group_cols.reserve(num_group_cols);
  for (int c = 0; c < num_group_cols; ++c) {
    auto col = concatenated->get_column(c).view();
    if (col.type().id() == cudf::type_id::STRING && col.size() > 0) {
      cudf::strings_column_view scv(col);
      auto avg_len = static_cast<double>(scv.chars_size(stream)) / col.size();
      if (avg_len >= dict_encode_min_avg_len) {
        cudf::approx_distinct_count adc(cudf::table_view({col}),
                                        12,
                                        cudf::null_policy::EXCLUDE,
                                        cudf::nan_policy::NAN_IS_VALID,
                                        stream);
        auto ndv     = adc.estimate(stream);
        double ratio = static_cast<double>(ndv) / col.size();
        if (ratio < dict_encode_max_ratio) {
          auto encoded =
            cudf::dictionary::encode(col, cudf::data_type{cudf::type_id::INT32}, stream, mr);
          group_cols.push_back(encoded->view());
          encoded_key_owners.push_back(std::move(encoded));
          SIRIUS_LOG_DEBUG(
            "merge_grouped_agg: dict-encoding key col {} (avg_len={:.1f}, ndv={}, rows={})",
            c,
            avg_len,
            ndv,
            col.size());
        } else {
          group_cols.push_back(col);
          SIRIUS_LOG_DEBUG(
            "merge_grouped_agg: skipping dict-encode for key col {} "
            "(avg_len={:.1f}, ndv={}, rows={}, ratio={:.4f})",
            c,
            avg_len,
            ndv,
            col.size(),
            ratio);
        }
      } else {
        group_cols.push_back(col);
        SIRIUS_LOG_DEBUG(
          "merge_grouped_agg: skipping dict-encode for key col {} (avg_len={:.1f} < 4.0)",
          c,
          avg_len);
      }
    } else {
      group_cols.push_back(col);
    }
  }
  bool const keys_sorted =
    try_sorted_merge && group_cols.size() == 1 && keys_ascending(group_cols[0], stream);
  SIRIUS_LOG_DEBUG("merge_grouped_agg: sorted-key check tried={} rows={} batches={} sorted={}",
                   try_sorted_merge,
                   concatenated->num_rows(),
                   input_cudf_table_views.size(),
                   keys_sorted);
  std::vector<cudf::order> const key_order(group_cols.size(), cudf::order::ASCENDING);
  std::vector<cudf::null_order> const key_null_order(group_cols.size(), cudf::null_order::AFTER);
  cudf::groupby::groupby grpby_obj(cudf::table_view(group_cols),
                                   cudf::null_policy::INCLUDE,
                                   keys_sorted ? cudf::sorted::YES : cudf::sorted::NO,
                                   key_order,
                                   key_null_order);
  std::vector<cudf::groupby::aggregation_request> requests;
  for (size_t i = 0; i < aggregates.size(); ++i) {
    auto const aggregate_col_id = static_cast<cudf::size_type>(layout.partial_column(i));
    cudf::groupby::aggregation_request request;
    request.values = widened_inputs[i] ? widened_inputs[i]->view()
                                       : concatenated->get_column(aggregate_col_id).view();
    switch (aggregates[i]) {
      case cudf::aggregation::Kind::MIN: {
        request.aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case cudf::aggregation::Kind::MAX: {
        request.aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case cudf::aggregation::Kind::SUM:
      case cudf::aggregation::Kind::COUNT_ALL:
      case cudf::aggregation::Kind::COUNT_VALID: {
        request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case cudf::aggregation::Kind::M2: {
        request.aggregations.push_back(
          cudf::make_merge_m2_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case cudf::aggregation::Kind::COLLECT_SET: {
        // Intermediate column is a LIST produced by local COLLECT_SET. MERGE_SETS unions the
        // per-partition lists and drops duplicates, producing a deduplicated LIST per group.
        request.aggregations.push_back(
          cudf::make_merge_sets_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case cudf::aggregation::Kind::COLLECT_LIST: {
        request.aggregations.push_back(
          cudf::make_merge_lists_aggregation<cudf::groupby_aggregation>());
        break;
      }
      default:
        throw std::runtime_error(
          "Unsupported cudf aggregate kind in `merge_grouped_aggregate()`: " +
          std::to_string(static_cast<int>(aggregates[i])));
    }
    requests.push_back(std::move(request));
  }

  std::vector<cudf::size_type> carried(static_cast<std::size_t>(num_carried));
  std::iota(carried.begin(), carried.end(), static_cast<cudf::size_type>(layout.carried_column(0)));
  std::optional<detail::carried_row_selector> row_selector;
  if (num_carried > 0) {
    row_selector = detail::append_carried_row_selector(
      requests, concatenated->view().select(carried), carried_order, stream, mr);
  }

  // Call cudf groupby and populate output columns
  auto groupby_result = [&] {
    nvtx_scoped_range nvtx_range{"sirius::merge::groupby_partials"};
    return grpby_obj.aggregate(requests, stream, mr);
  }();
  // The sorted path emits groups in input order.
  if (sorted_output != nullptr) { *sorted_output = keys_sorted; }
  auto output_cols = groupby_result.first->release();

  // Decode dictionary-encoded group key columns back to STRING
  for (size_t i = 0; i < static_cast<size_t>(num_group_cols); i++) {
    if (output_cols[i]->type().id() == cudf::type_id::DICTIONARY32) {
      cudf::dictionary_column_view dict_view(output_cols[i]->view());
      output_cols[i] = cudf::dictionary::decode(dict_view, stream, mr);
    }
  }

  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    output_cols.push_back(std::move(groupby_result.second[i].results[0]));
  }

  if (row_selector) {
    // Every carried column of a partial row came from one input row, so gathering them all by one
    // selector keeps them from one row.
    auto carried_columns = detail::gather_carried_columns(
      concatenated->view().select(carried),
      *row_selector,
      groupby_result.second[row_selector->request_idx].results.front()->view(),
      stream,
      mr);
    SIRIUS_LOG_DEBUG(
      "merge_grouped_agg: gathered {} carried column(s) by {} ({} batches, {} rows in, {} groups)",
      num_carried,
      carried_order.empty()
        ? std::string{"MIN row position"}
        : std::format("MIN rank under {} order key(s)", carried_order.positions.size()),
      input_cudf_table_views.size(),
      concatenated->num_rows(),
      carried_columns.front()->size());
    for (auto& column : carried_columns) {
      output_cols.push_back(std::move(column));
    }
  }

  return std::make_unique<cudf::table>(std::move(output_cols));
}

/// The values of the null-free fixed-width, non-floating-point column @p keys on the host, as the
/// integers they are stored as. One copy and one synchronization.
std::optional<std::vector<__int128_t>> host_integer_keys(cudf::column_view const& keys,
                                                         ::cuda::stream_ref stream)
{
  auto const width = cudf::size_of(keys.type());
  if (width != 1 && width != 2 && width != 4 && width != 8 && width != 16) { return std::nullopt; }
  auto const id = keys.type().id();
  bool const is_signed =
    !(id == cudf::type_id::UINT8 || id == cudf::type_id::UINT16 || id == cudf::type_id::UINT32 ||
      id == cudf::type_id::UINT64 || id == cudf::type_id::BOOL8);
  std::vector<std::byte> bytes(static_cast<std::size_t>(keys.size()) * width);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(bytes.data(),
                    keys.head<std::byte>() + static_cast<std::size_t>(keys.offset()) * width,
                    bytes.size(),
                    cudaMemcpyDeviceToHost,
                    stream.get()));
  stream.sync();
  std::vector<__int128_t> values(static_cast<std::size_t>(keys.size()));
  auto decode = [&]<typename S, typename U>() {
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (is_signed) {
        S v;
        std::memcpy(&v, bytes.data() + i * width, sizeof(S));
        values[i] = static_cast<__int128_t>(v);
      } else {
        U v;
        std::memcpy(&v, bytes.data() + i * width, sizeof(U));
        values[i] = static_cast<__int128_t>(v);
      }
    }
  };
  switch (width) {
    case 1: decode.template operator()<std::int8_t, std::uint8_t>(); break;
    case 2: decode.template operator()<std::int16_t, std::uint16_t>(); break;
    case 4: decode.template operator()<std::int32_t, std::uint32_t>(); break;
    case 8: decode.template operator()<std::int64_t, std::uint64_t>(); break;
    default: decode.template operator()<__int128_t, __int128_t>(); break;
  }
  return values;
}

/**
 * @brief Merges partials that are each sorted on a unique first key without regrouping them.
 *
 * Ordered by first key, partials whose key ranges are disjoint or meet at one key need only the
 * rows of each meeting key merged: the output is each partial's interior rows, in order, with the
 * merged meeting rows between them. Returns null, having emitted nothing, when the input does not
 * qualify, so the caller merges as usual.
 */
std::shared_ptr<cucascade::data_batch> boundary_merge(
  const std::vector<cucascade::read_only_data_batch>& input,
  const std::vector<cudf::table_view>& views,
  int num_group_cols,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  int num_carried,
  const carried_row_order& carried_order,
  const std::vector<bool>& is_wide_integer_sum,
  data::batch_properties_policy policy,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  nvtx_scoped_range nvtx_range{"sirius::merge::boundary_merge"};
  if (num_group_cols < 1 || views.empty()) { return nullptr; }
  auto const key_type = views[0].column(0).type();
  if (!cudf::is_fixed_width(key_type) || cudf::is_floating_point(key_type)) { return nullptr; }
  std::optional<data::value_bounds> stream_bounds;
  bool all_stream_bounds = true;
  std::vector<std::size_t> nonempty;
  for (std::size_t i = 0; i < input.size(); ++i) {
    auto const ordering = data::ordering_of(input[i]);
    if (!ordering || ordering->keys.front() != 0 || !ordering->leading_unique) { return nullptr; }
    if (!cudf::have_same_types(views[i], views[0])) { return nullptr; }
    if (policy.verify) { data::verify_properties(views[i], *ordering, "merge input", stream); }
    if (ordering->stream_bounds) {
      stream_bounds =
        stream_bounds
          ? data::value_bounds{std::min(stream_bounds->min, ordering->stream_bounds->min),
                               std::max(stream_bounds->max, ordering->stream_bounds->max)}
          : *ordering->stream_bounds;
    } else {
      all_stream_bounds = false;
    }
    if (views[i].num_rows() > 0) { nonempty.push_back(i); }
  }
  if (nonempty.empty()) { return nullptr; }
  auto mr = memory_space.get_default_allocator();

  // First and last key of every partial, read back together.
  std::vector<cudf::column_view> ends;
  ends.reserve(2 * nonempty.size());
  for (auto const i : nonempty) {
    auto const rows = views[i].num_rows();
    ends.push_back(cudf::slice(views[i].column(0), {0, 1}, stream)[0]);
    ends.push_back(cudf::slice(views[i].column(0), {rows - 1, rows}, stream)[0]);
  }
  auto const ends_col = cudf::concatenate(ends, stream, mr);
  auto const host     = host_integer_keys(ends_col->view(), stream);
  if (!host) { return nullptr; }
  struct span_t {
    std::size_t view;
    __int128_t first;
    __int128_t last;
  };
  std::vector<span_t> spans;
  spans.reserve(nonempty.size());
  for (std::size_t k = 0; k < nonempty.size(); ++k) {
    spans.push_back({nonempty[k], (*host)[2 * k], (*host)[2 * k + 1]});
  }
  // A partial holding only its first key sorts before others that start there.
  std::ranges::stable_sort(spans, [](span_t const& a, span_t const& b) {
    return a.first != b.first ? a.first < b.first : a.last < b.last;
  });
  for (std::size_t k = 0; k + 1 < spans.size(); ++k) {
    if (spans[k].last > spans[k + 1].first) { return nullptr; }
  }

  // Walk the partials in key order. A meeting key's rows collect into one group, closed once a
  // partial holds a larger key; its merged row takes the group's place in the output.
  constexpr std::size_t merged_piece = static_cast<std::size_t>(-1);
  std::vector<cudf::table_view> pieces;
  std::vector<std::size_t> piece_group;  // merged_piece marks a slice of a partial
  std::vector<cudf::table_view> boundary_rows;
  std::size_t groups = 0;
  bool group_open    = false;
  for (std::size_t k = 0; k < spans.size(); ++k) {
    auto const& view        = views[spans[k].view];
    auto const rows         = view.num_rows();
    bool const touches_prev = k > 0 && spans[k].first == spans[k - 1].last;
    bool const touches_next = k + 1 < spans.size() && spans[k].last == spans[k + 1].first;
    auto const row          = [&](cudf::size_type r) { return cudf::slice(view, {r, r + 1})[0]; };
    if (touches_prev) {
      boundary_rows.push_back(row(0));
      if (rows == 1 && touches_next) { continue; }
      pieces.push_back({});
      piece_group.push_back(groups++);
      group_open = false;
    }
    cudf::size_type const begin = touches_prev ? 1 : 0;
    cudf::size_type const end   = std::max(begin, touches_next ? rows - 1 : rows);
    if (begin < end) {
      pieces.push_back(cudf::slice(view, {begin, end})[0]);
      piece_group.push_back(merged_piece);
    }
    if (touches_next) {
      boundary_rows.push_back(row(rows - 1));
      group_open = true;
    }
  }
  if (group_open) { return nullptr; }

  std::unique_ptr<cudf::table> merged;
  if (groups > 0) {
    bool merged_sorted = false;
    merged             = merge_grouped_views(boundary_rows,
                                 num_group_cols,
                                 aggregates,
                                 num_carried,
                                 carried_order,
                                 is_wide_integer_sum,
                                 stream,
                                 mr,
                                 &merged_sorted);
    if (std::cmp_not_equal(merged->num_rows(), groups) ||
        !cudf::have_same_types(merged->view(), views[0])) {
      return nullptr;
    }
    // One row per meeting key; a hash merge (several key columns) returns them in any order.
    if (!merged_sorted) {
      merged = cudf::sort_by_key(merged->view(),
                                 cudf::table_view({merged->view().column(0)}),
                                 {cudf::order::ASCENDING},
                                 {cudf::null_order::AFTER},
                                 stream,
                                 mr);
    }
    for (std::size_t p = 0; p < pieces.size(); ++p) {
      if (piece_group[p] == merged_piece) { continue; }
      auto const g = static_cast<cudf::size_type>(piece_group[p]);
      pieces[p]    = cudf::slice(merged->view(), {g, g + 1})[0];
    }
  }
  SIRIUS_LOG_DEBUG("merge_grouped_agg: boundary merge partials={} meeting_keys={} boundary_rows={}",
                   spans.size(),
                   groups,
                   boundary_rows.size());
  auto output = [&] {
    nvtx_scoped_range concat_range{"sirius::merge::concatenate_partials"};
    return pieces.empty() ? cudf::empty_like(views[0]) : cudf::concatenate(pieces, stream, mr);
  }();
  auto ordering            = std::make_shared<data::batch_properties>();
  ordering->keys           = {0};
  ordering->leading_unique = true;
  ordering->bounds         = data::value_bounds{spans.front().first, spans.back().last};
  if (all_stream_bounds) { ordering->stream_bounds = stream_bounds; }
  if (policy.verify) { data::verify_properties(output->view(), *ordering, "merge output", stream); }
  auto batch = make_data_batch(std::move(output), memory_space, stream, telemetry_info);
  data::attach_properties(batch, std::move(ordering));
  return batch;
}

}  // namespace

std::shared_ptr<cucascade::data_batch> gpu_merge_impl::concat(
  const std::vector<cucascade::read_only_data_batch>& input,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (input.size() < 2) {
    throw std::runtime_error("`input` in `concat()` should at least contain two data batches");
  }

  // Pull input cudf tables and merge.
  std::vector<cudf::table_view> input_cudf_table_views;
  input_cudf_table_views.reserve(input.size());
  for (const auto& batch : input) {
    input_cudf_table_views.push_back(get_cudf_table_view(batch));
  }
  auto output_cudf_table = concatenate_carriers(
    std::move(input_cudf_table_views), stream, memory_space.get_default_allocator());

  // Create output data batch.
  return make_data_batch(std::move(output_cudf_table), memory_space, stream, telemetry_info);
}

std::shared_ptr<cucascade::data_batch> gpu_merge_impl::merge_ungrouped_aggregate(
  const std::vector<cucascade::read_only_data_batch>& input,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<std::optional<cudf::size_type>>& merge_nth_index,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  const std::vector<std::optional<cudf::size_type>>& first_row_counts)
{
  // Sanity check.
  if (input.size() < 2) {
    throw std::runtime_error(
      "`input` in `merge_ungrouped_aggregate()` should at least contain two data batches");
  }
  if (merge_nth_index.size() != aggregates.size()) {
    throw std::runtime_error(
      "`merge_nth_index` must have the same size as `aggregates` in `merge_ungrouped_aggregate()`");
  }

  if (!first_row_counts.empty() && first_row_counts.size() != aggregates.size())
    throw std::invalid_argument("FIRST row-count mapping must match aggregate columns");

  // Pull input cudf tables and concatenate.
  std::vector<cudf::table_view> input_cudf_table_views;
  input_cudf_table_views.reserve(input.size());
  for (const auto& batch : input) {
    input_cudf_table_views.push_back(get_cudf_table_view(batch));
  }
  if (input_cudf_table_views[0].num_columns() != static_cast<cudf::size_type>(aggregates.size())) {
    throw std::runtime_error(
      "mismatch between num columns and num aggregates in `merge_ungrouped_aggregate()`");
  }
  auto concatenated =
    cudf::concatenate(input_cudf_table_views, stream, memory_space.get_default_allocator());

  // Aggregate on the concatenated table
  std::vector<std::unique_ptr<cudf::column>> output_cudf_cols;
  for (size_t c = 0; c < aggregates.size(); ++c) {
    if (aggregates[c] == cudf::aggregation::Kind::M2) {
      output_cudf_cols.push_back(merge_stddev_states(
        concatenated->get_column(c).view(), stream, memory_space.get_default_allocator()));
      continue;
    }
    std::unique_ptr<cudf::reduce_aggregation> reduce_aggregation = nullptr;
    cudf::data_type output_type = concatenated->get_column(c).type();
    switch (aggregates[c]) {
      case cudf::aggregation::Kind::MIN: {
        reduce_aggregation = cudf::make_min_aggregation<cudf::reduce_aggregation>();
        break;
      }
      case cudf::aggregation::Kind::MAX: {
        reduce_aggregation = cudf::make_max_aggregation<cudf::reduce_aggregation>();
        break;
      }
      case cudf::aggregation::Kind::SUM: {
        switch (output_type.id()) {
          case cudf::type_id::INT8:
          case cudf::type_id::INT16:
          case cudf::type_id::INT32: {
            output_type = cudf::data_type(cudf::type_id::INT64);
            break;
          }
          case cudf::type_id::UINT8:
          case cudf::type_id::UINT16:
          case cudf::type_id::UINT32: {
            output_type = cudf::data_type(cudf::type_id::UINT64);
            break;
          }
          default: break;
        }
        reduce_aggregation = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
        break;
      }
      case cudf::aggregation::Kind::COUNT_ALL:
      case cudf::aggregation::Kind::COUNT_VALID: {
        output_type        = cudf::data_type(cudf::type_id::INT64);
        reduce_aggregation = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
        break;
      }
      case cudf::aggregation::Kind::MERGE_SETS: {
        reduce_aggregation = cudf::make_merge_sets_aggregation<cudf::reduce_aggregation>(
          cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL);
        break;
      }
      case cudf::aggregation::Kind::MERGE_LISTS: {
        reduce_aggregation = cudf::make_merge_lists_aggregation<cudf::reduce_aggregation>();
        break;
      }
      case cudf::aggregation::Kind::NTH_ELEMENT: {
        if (!merge_nth_index[c].has_value()) {
          throw std::runtime_error(
            "NTH_ELEMENT aggregate requires a value in `merge_nth_index` in "
            "`merge_ungrouped_aggregate()`");
        }
        reduce_aggregation = cudf::make_nth_element_aggregation<cudf::reduce_aggregation>(
          *merge_nth_index[c], cudf::null_policy::INCLUDE);
        break;
      }
      default:
        throw std::runtime_error(
          "Unsupported cudf aggregate kind in `merge_ungrouped_aggregate()`: " +
          std::to_string(static_cast<int>(aggregates[c])));
    }
    auto values = concatenated->get_column(c).view();
    std::unique_ptr<cudf::table> nonempty_partials;
    if (!first_row_counts.empty() && first_row_counts[c]) {
      auto count_index = *first_row_counts[c];
      if (aggregates[c] != cudf::aggregation::Kind::NTH_ELEMENT || count_index < 0 ||
          count_index >= concatenated->num_columns())
        throw std::invalid_argument("Invalid FIRST row-count column");
      cudf::numeric_scalar<int64_t> zero(0, true, stream, memory_space.get_default_allocator());
      auto keep         = cudf::binary_operation(concatenated->get_column(count_index).view(),
                                         zero,
                                         cudf::binary_operator::GREATER,
                                         cudf::data_type{cudf::type_id::BOOL8},
                                         stream,
                                         memory_space.get_default_allocator());
      nonempty_partials = sirius::apply_retention_mask(
        cudf::table_view{{values}}, keep->view(), stream, memory_space.get_default_allocator());
      values = nonempty_partials->view().column(0);
    }
    auto output_scalar = cudf::reduce(
      values, *reduce_aggregation, output_type, stream, memory_space.get_default_allocator());
    output_cudf_cols.push_back(cudf::make_column_from_scalar(
      *output_scalar, 1, stream, memory_space.get_default_allocator()));
  }
  auto output_cudf_table = std::make_unique<cudf::table>(std::move(output_cudf_cols));

  // Create output data batch.
  return make_data_batch(std::move(output_cudf_table), memory_space, stream, telemetry_info);
}

std::shared_ptr<cucascade::data_batch> gpu_merge_impl::merge_grouped_aggregate(
  const std::vector<cucascade::read_only_data_batch>& input,
  int num_group_cols,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  int num_carried,
  const carried_row_order& carried_order,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  const std::vector<bool>& is_wide_integer_sum,
  data::batch_properties_policy ordering_policy)
{
  // Sanity check.
  if (input.size() < 2) {
    throw std::runtime_error(
      "`input` in `merge_grouped_aggregate()` should at least contain two data batches");
  }

  auto mr = memory_space.get_default_allocator();
  std::vector<cudf::table_view> views;
  views.reserve(input.size());
  for (const auto& batch : input) {
    views.push_back(get_cudf_table_view(batch));
  }
  if (ordering_policy.enabled) {
    if (auto merged = boundary_merge(input,
                                     views,
                                     num_group_cols,
                                     aggregates,
                                     num_carried,
                                     carried_order,
                                     is_wide_integer_sum,
                                     ordering_policy,
                                     stream,
                                     memory_space,
                                     telemetry_info)) {
      return merged;
    }
  }
  bool sorted_output = false;
  auto output_table  = merge_grouped_views(std::move(views),
                                          num_group_cols,
                                          aggregates,
                                          num_carried,
                                          carried_order,
                                          is_wide_integer_sum,
                                          stream,
                                          mr,
                                          &sorted_output);
  data::batch_properties_ptr ordering;
  if (ordering_policy.enabled && sorted_output) {
    auto sorted            = std::make_shared<data::batch_properties>();
    sorted->keys           = {0};
    sorted->leading_unique = true;
    ordering               = std::move(sorted);
  }
  auto batch = make_data_batch(std::move(output_table), memory_space, stream, telemetry_info);
  data::attach_properties(batch, std::move(ordering));
  return batch;
}

std::shared_ptr<cucascade::data_batch> gpu_merge_impl::merge_order_by(
  const std::vector<cucascade::read_only_data_batch>& input,
  const std::vector<int>& order_key_idx,
  const std::vector<cudf::order>& column_order,
  const std::vector<cudf::null_order>& null_precedence,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (input.size() < 2) {
    throw std::runtime_error(
      "`input` in `merge_order_by()` should at least contain two data batches");
  }
  if (order_key_idx.size() != column_order.size() ||
      order_key_idx.size() != null_precedence.size()) {
    throw std::runtime_error(
      "mismatch between the sizes of `order_key_idx`, `column_order`, and "
      "`null_precedence` in `merge_order_by()`");
  }

  // Pull input cudf tables and merge.
  std::vector<cudf::table_view> input_tables;
  input_tables.reserve(input.size());
  for (const auto& batch : input) {
    input_tables.push_back(get_cudf_table_view(batch));
  }
  auto output_table = cudf::merge(input_tables,
                                  order_key_idx,
                                  column_order,
                                  null_precedence,
                                  stream,
                                  memory_space.get_default_allocator());

  // Create the output data batch
  return make_data_batch(std::move(output_table), memory_space, stream, telemetry_info);
}

}  // namespace op
}  // namespace sirius
