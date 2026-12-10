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

#include "op/aggregate/gpu_aggregate_impl.hpp"

#include "data/batch_properties.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "log/logging.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/aggregate/carried_columns.hpp"
#include "op/aggregate/group_key_labels.hpp"
#include "op/aggregate/low_cardinality_groupby.hpp"
#include "op/aggregate/stddev.hpp"
#include "op/aggregate/wide_integer_sum.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/groupby.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_set>

namespace sirius {
namespace op {

template <typename Base = cudf::aggregation>
std::unique_ptr<Base> get_local_aggregation(cudf::aggregation::Kind kind)
{
  switch (kind) {
    case cudf::aggregation::Kind::MIN: return cudf::make_min_aggregation<Base>();
    case cudf::aggregation::Kind::MAX: return cudf::make_max_aggregation<Base>();
    case cudf::aggregation::Kind::COUNT_ALL:
      return cudf::make_count_aggregation<Base>(cudf::null_policy::INCLUDE);
    case cudf::aggregation::Kind::COUNT_VALID:
      return cudf::make_count_aggregation<Base>(cudf::null_policy::EXCLUDE);
    case cudf::aggregation::Kind::SUM: return cudf::make_sum_aggregation<Base>();
    default:
      throw std::runtime_error("Unsupported cudf aggregate kind in `get_local_aggregation()`: " +
                               std::to_string(static_cast<int>(kind)));
  }
}

std::shared_ptr<cucascade::data_batch> gpu_aggregate_impl::local_ungrouped_aggregate(
  const cucascade::read_only_data_batch& input,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<int>& aggregate_idx,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  if (aggregates.size() != aggregate_idx.size()) {
    throw std::runtime_error(
      "mismatch between the size of `aggregates` and `aggregate_idx` in "
      "`local_ungrouped_aggregate()`");
  }
  std::vector<std::unique_ptr<cudf::column>> output_cols;
  auto input_table = get_cudf_table_view(input);
  for (size_t i = 0; i < aggregates.size(); ++i) {
    const auto& input_col       = input_table.column(aggregate_idx[i]);
    auto reduce_aggregation     = get_local_aggregation<cudf::reduce_aggregation>(aggregates[i]);
    cudf::data_type output_type = input_col.type();
    switch (aggregates[i]) {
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
          case cudf::type_id::DECIMAL64:
            if (input_col.type().id() == cudf::type_id::DECIMAL64) {
              output_type = cudf::data_type(cudf::type_id::DECIMAL128, output_type.scale());
            }
            break;
          case cudf::type_id::DECIMAL32:
            if (input_col.type().id() == cudf::type_id::DECIMAL32) {
              output_type = cudf::data_type(cudf::type_id::DECIMAL64, output_type.scale());
            }
            break;
          default: break;
        }
        break;
      }
      case cudf::aggregation::Kind::COUNT_ALL:
      case cudf::aggregation::Kind::COUNT_VALID: {
        output_type = cudf::data_type(cudf::type_id::INT64);
        break;
      }
      default: break;
    }
    auto output_scalar = cudf::reduce(
      input_col, *reduce_aggregation, output_type, stream, memory_space.get_default_allocator());
    output_cols.push_back(cudf::make_column_from_scalar(
      *output_scalar, 1, stream, memory_space.get_default_allocator()));
  }
  auto output_table = std::make_unique<cudf::table>(std::move(output_cols));

  return make_data_batch(std::move(output_table), memory_space, stream, telemetry_info);
}

namespace {

/// The strings of the INT32 dictionary @p codes of a key, whose distinct values are @p strings.
/// Rows that are NULL in @p codes are NULL in the result.
std::unique_ptr<cudf::column> decode_key_codes(cudf::column_view const& codes,
                                               cudf::column_view const& strings,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  if (codes.size() == 0) { return cudf::make_empty_column(strings.type()); }
  cudf::column_view const code_values(
    codes.type(), codes.size(), codes.head(), nullptr, 0, codes.offset());
  cudf::column_view const dictionary(cudf::data_type{cudf::type_id::DICTIONARY32},
                                     codes.size(),
                                     nullptr,
                                     codes.null_mask(),
                                     codes.null_count(),
                                     codes.offset(),
                                     {code_values, strings});
  return cudf::dictionary::decode(cudf::dictionary_column_view(dictionary), stream, mr);
}

/// Aggregate @p input_table grouped by the `group_idx` columns. Returns the table
/// `[keys..., aggregates..., carried...]`. See `gpu_aggregate_impl::local_grouped_aggregate()` for
/// the parameters.
///
/// A STRING key whose batch is dictionary-encoded is grouped on its INT32 codes. Without
/// @p encoded_keys, its result column is decoded back to STRING. With @p encoded_keys, the result
/// column holds the codes, and `(*encoded_keys)[i]` is the STRING column of the distinct strings of
/// key `i` that the codes index (null for a key that is not encoded); see decode_key_codes().
std::unique_ptr<cudf::table> grouped_aggregate_table(
  cudf::table_view input_table,
  const std::vector<int>& group_idx,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<int>& aggregate_idx,
  const std::vector<std::vector<int>>& aggregate_struct_col_indices,
  const std::vector<int>& carried_idx,
  const carried_row_order& carried_order,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const std::vector<std::optional<std::uint64_t>>& aggregate_input_max_abs = {},
  const std::vector<bool>& aggregate_is_wide_integer_sum                   = {},
  bool split_wide_integer_sums                                             = false,
  bool enable_low_cardinality_groupby                                      = true,
  std::vector<std::unique_ptr<cudf::column>>* encoded_keys                 = nullptr,
  bool keys_grouped                                                        = false,
  bool* sorted_output                                                      = nullptr)
{
  if (sorted_output != nullptr) { *sorted_output = false; }
  // Sanity check
  if (aggregates.size() != aggregate_idx.size()) {
    throw std::runtime_error(
      "mismatch between the size of `aggregates` and `aggregate_idx` in "
      "`local_grouped_aggregate()`");
  }

  const bool has_struct_col_indices = !aggregate_struct_col_indices.empty();

  auto mr = memory_space.get_default_allocator();

  // A zero-row dictionary carrier may have no children for cuDF to read; its empty strings stand
  // in for it.
  std::unique_ptr<cudf::column> empty_strings;
  if (input_table.num_rows() == 0) {
    std::vector<cudf::column_view> columns(input_table.begin(), input_table.end());
    for (auto& column : columns) {
      if (column.type().id() != cudf::type_id::DICTIONARY32) { continue; }
      if (!empty_strings) { empty_strings = cudf::make_empty_column(cudf::type_id::STRING); }
      column = empty_strings->view();
    }
    input_table = cudf::table_view(columns);
  }

  if (!carried_idx.empty()) {
    // Nothing checks these plan-time indices against a batch's width before this point.
    auto const require_in_range = [&](int idx) {
      if (idx < 0 || idx >= input_table.num_columns()) {
        throw std::runtime_error("local_grouped_aggregate: column " + std::to_string(idx) +
                                 " is out of range for a batch of " +
                                 std::to_string(input_table.num_columns()) + " columns");
      }
    };
    std::ranges::for_each(group_idx, require_in_range);
    std::ranges::for_each(carried_idx, require_in_range);
  }
  for (auto const position : carried_order.positions) {
    if (position < 0 || static_cast<std::size_t>(position) >= carried_idx.size()) {
      throw std::runtime_error("local_grouped_aggregate: order position " +
                               std::to_string(position) + " is out of range for " +
                               std::to_string(carried_idx.size()) + " carried columns");
    }
  }

  // cudf::distinct keeps an arbitrary row, which only an unordered list may take.
  if (aggregates.empty() && !carried_idx.empty() && !group_idx.empty() && carried_order.empty()) {
    std::vector<cudf::size_type> selected(group_idx.begin(), group_idx.end());
    selected.insert(selected.end(), carried_idx.begin(), carried_idx.end());
    auto deduped = detail::aggregate_carried_columns_only(
      input_table.select(selected), static_cast<cudf::size_type>(group_idx.size()), stream, mr);
    SIRIUS_LOG_DEBUG(
      "local_grouped_agg: one row per key via cudf::distinct ({} rows in, {} rows out)",
      input_table.num_rows(),
      deduped->num_rows());
    return deduped;
  }

  // With enable_low_cardinality_groupby: batches with a handful of groups, such as TPC-H
  // Q1, use a dedicated kernel instead of cuDF's hash group-by. It returns nullptr when the batch
  // does not qualify, and the general path below runs unchanged.
  bool const any_struct_aggregate =
    std::any_of(aggregate_struct_col_indices.begin(),
                aggregate_struct_col_indices.end(),
                [](std::vector<int> const& struct_cols) { return !struct_cols.empty(); });
  if (carried_idx.empty() && enable_low_cardinality_groupby && !any_struct_aggregate) {
    if (auto result = try_low_cardinality_groupby(
          input_table, group_idx, aggregates, aggregate_idx, stream, mr)) {
      SIRIUS_LOG_DEBUG("local_grouped_agg: low-cardinality path rows={} groups={}",
                       input_table.num_rows(),
                       result->num_rows());
      return result;
    }
  }

  // COLLECT_SET uses cuDF's sorted groupby. Dense INT32 labels let that sort take its
  // single-column radix path while preserving the original keys' lexicographic order. A
  // single null-free fixed-width key is already radix-sortable; single nullable or
  // variable-width keys and non-nested multi-column keys may benefit from labels.
  constexpr cudf::size_type label_encode_min_rows = 1 << 20;
  constexpr double label_encode_max_group_ratio   = 0.01;

  auto const key_is_radix_sortable = [](cudf::column_view const& col) {
    return !col.has_nulls() && cudf::is_fixed_width(col.type());
  };

  bool const has_collect_set =
    std::any_of(aggregates.begin(), aggregates.end(), [](cudf::aggregation::Kind k) {
      return k == cudf::aggregation::Kind::COLLECT_SET;
    });
  bool const keys_already_radix =
    group_idx.size() == 1 && key_is_radix_sortable(input_table.column(group_idx[0]));
  bool const any_nested_key = std::any_of(group_idx.begin(), group_idx.end(), [&](int idx) {
    return cudf::is_nested(input_table.column(idx).type());
  });

  std::unique_ptr<cudf::table> label_key_values;  // distinct key rows, in sorted order
  std::unique_ptr<cudf::column> label_col;        // per-row index into `label_key_values`

  if (has_collect_set && !group_idx.empty() && !keys_already_radix && !any_nested_key &&
      input_table.num_rows() >= label_encode_min_rows) {
    try {
      std::vector<cudf::column_view> raw_key_cols;
      raw_key_cols.reserve(group_idx.size());
      for (int idx : group_idx) {
        raw_key_cols.push_back(input_table.column(idx));
      }
      auto const keys_view = cudf::table_view(raw_key_cols);
      cudf::approx_distinct_count adc(
        keys_view, 12, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID, stream);
      auto const ndv     = adc.estimate(stream);
      double const ratio = static_cast<double>(ndv) / input_table.num_rows();
      if (ratio >= label_encode_max_group_ratio) {
        SIRIUS_LOG_DEBUG(
          "local_grouped_agg: skipping group-key label encoding, group "
          "cardinality too high (ndv={}, rows={}, ratio={:.4f})",
          ndv,
          input_table.num_rows(),
          ratio);
      } else {
        auto key_labels  = detail::make_group_key_labels(keys_view, stream, mr);
        label_key_values = std::move(key_labels.sorted_unique_keys);
        label_col        = std::move(key_labels.labels);
        SIRIUS_LOG_DEBUG(
          "local_grouped_agg: label-encoded {} group key column(s) into a single radix-sortable "
          "key for the COLLECT_SET sort path (rows={}, ndv={}, groups={})",
          group_idx.size(),
          input_table.num_rows(),
          ndv,
          label_key_values->num_rows());
      }
    } catch (const std::bad_alloc&) {
      // Preserve the task's reservation retry and downgrade path.
      throw;
    } catch (const cudf::cuda_error&) {
      // Do not continue on a potentially invalid CUDA context.
      throw;
    } catch (const rmm::cuda_error&) {
      // RMM CUDA errors carry the same invalid-context risk as cuDF CUDA errors.
      throw;
    } catch (const std::exception& e) {
      label_key_values.reset();
      label_col.reset();
      SIRIUS_LOG_DEBUG(
        "local_grouped_agg: group-key label encoding failed ({}), "
        "falling back to multi-column keys",
        e.what());
    }
  }
  bool const use_label_keys = label_col != nullptr;

  // Dictionary-encode STRING group keys when:
  //  1. Average string length >= 4 bytes (short strings hash nearly as fast as
  //     int32, so the encode/decode overhead is not worthwhile), AND
  //  2. NDV / row_count < 10% (high-cardinality columns produce huge
  //     dictionaries that negate the hashing benefit).
  // The avg_len check is O(1) (single offset read) and gates the more
  // expensive HLL-based NDV estimate.
  constexpr double dict_encode_min_avg_len = 8.0;
  constexpr double dict_encode_max_ratio   = 0.10;
  // The DICTIONARY32 column of each encoded key, by key position; the group-by runs on its codes.
  // After the group-by, only its keys child (the distinct strings) is kept.
  std::vector<std::unique_ptr<cudf::column>> encoded_key_owners(group_idx.size());
  std::vector<std::optional<cudf::column_view>> encoded_key_strings(group_idx.size());
  std::vector<cudf::column_view> group_cols;
  group_cols.reserve(group_idx.size());
  // A dictionary carrier key groups on its INT32 codes, which cuDF hashes far faster than a
  // dictionary column; the output codes are decoded against the carrier's keys below.
  std::vector<std::optional<cudf::column_view>> carrier_keys(group_idx.size());
  for (int idx : group_idx) {
    if (use_label_keys) { break; }
    auto col = input_table.column(idx);
    if (col.type().id() == cudf::type_id::DICTIONARY32) {
      cudf::dictionary_column_view const dictionary(col);
      carrier_keys[group_cols.size()] = dictionary.keys();
      group_cols.push_back(dictionary.get_indices_annotated());
      continue;
    }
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
          // Group on the INT32 codes, with the key's nulls. cuDF hashes and compares a
          // DICTIONARY32 key through its strings, so only the codes give integer hashing.
          cudf::dictionary_column_view const dictionary(encoded->view());
          encoded_key_strings[group_cols.size()] = dictionary.keys();
          encoded_key_owners[group_cols.size()]  = std::move(encoded);
          group_cols.push_back(dictionary.get_indices_annotated());
          SIRIUS_LOG_DEBUG(
            "local_grouped_agg: dict-encoding key col {} (avg_len={:.1f}, ndv={}, rows={})",
            idx,
            avg_len,
            ndv,
            col.size());
        } else {
          group_cols.push_back(col);
          SIRIUS_LOG_DEBUG(
            "local_grouped_agg: skipping dict-encode for key col {} "
            "(avg_len={:.1f}, ndv={}, rows={}, ratio={:.4f})",
            idx,
            avg_len,
            ndv,
            col.size(),
            ratio);
        }
      } else {
        group_cols.push_back(col);
        SIRIUS_LOG_DEBUG(
          "local_grouped_agg: skipping dict-encode for key col {} (avg_len={:.1f} < 4.0)",
          idx,
          avg_len);
      }
    } else {
      group_cols.push_back(col);
    }
  }
  if (use_label_keys) { group_cols.push_back(label_col->view()); }

  // When a batch's single fixed-width, null-free key column is already in ascending order, as for
  // lineitem grouped by l_orderkey from a table pinned in key order, let cuDF use its sorted-keys
  // path. That replaces hashing and global atomics with run detection and segmented reductions.
  // The order is verified per batch, so unsorted batches keep the hash path.
  // A batch whose ordering (enable_batch_properties) puts equal keys next to each other needs no
  // check: cuDF's sorted path finds groups by comparing neighbouring rows for equality, which
  // dictionary codes and labels preserve.
  bool keys_sorted = false;
  if (keys_grouped && !has_collect_set && !use_label_keys) {
    keys_sorted = true;
  } else if (!has_collect_set && group_cols.size() == 1 && key_is_radix_sortable(group_cols[0]) &&
             !cudf::is_dictionary(group_cols[0].type()) && !encoded_key_strings[0]) {
    keys_sorted = keys_ascending(group_cols[0], stream);
    SIRIUS_LOG_DEBUG(
      "local_grouped_agg: sorted-key check rows={} sorted={}", input_table.num_rows(), keys_sorted);
  }

  // Make aggregation requests, group aggregations on the same column in the single request.
  // For multi-column COLLECT_SET, a synthetic negative key -(i+1) is used so that each such
  // aggregate gets its own request with a freshly synthesized struct column.
  // A SUM over a DECIMAL32 or DECIMAL64 column that could overflow the input width in this batch
  // (see sums_to_widen) is computed over the column widened to the next decimal type. It uses the
  // key column index + widened_sum_key_offset, which keeps it in a request of its own. Every other
  // decimal SUM runs at the input width and its result is widened below. A wide integer SUM over
  // INT64 is gated the same way. When widened and @p split_wide_integer_sums is set, it is not
  // summed over DECIMAL128: its high and low 32-bit halves are summed in INT64 instead
  // (split_int64_halves), the low half in a request of its own appended after the others, and the
  // halves are combined into the exact DECIMAL128 sum below. Both use native 64-bit atomics, where
  // a DECIMAL128 SUM contends on cuDF's 128-bit compare-and-swap loop when few groups share many
  // rows; with very many groups the second atomic costs more than it saves, so the caller only sets
  // the flag when few groups are expected. One proven safe stays INT64 end to
  // end, so its per-group result is not widened and the merge decides for itself (see
  // gpu_merge_impl::merge_grouped_aggregate). A wide SUM over INT32 cannot overflow INT64 within
  // one batch (fewer than 2^31 rows of magnitude at most 2^31) and is never a candidate.
  auto const widened_sum_key_offset = input_table.num_columns();
  std::unordered_set<int> widened_sum_cols;
  {
    std::vector<sum_candidate> candidates;
    for (size_t i = 0; i < aggregates.size(); ++i) {
      bool const is_struct = has_struct_col_indices && !aggregate_struct_col_indices[i].empty();
      // Only SUM is gated: MIN, MAX and COUNT cannot overflow, and PRODUCT / SUM_OF_SQUARES are
      // not reachable (get_local_aggregation rejects them).
      if (is_struct || aggregates[i] != cudf::aggregation::Kind::SUM) { continue; }
      auto const col_id   = aggregate_idx[i];
      auto const col_type = input_table.column(col_id).type();
      bool const is_wide_integer_sum =
        i < aggregate_is_wide_integer_sum.size() && aggregate_is_wide_integer_sum[i];
      if (!widened_decimal_sum_type(col_type) &&
          !(is_wide_integer_sum && col_type.id() == cudf::type_id::INT64)) {
        continue;
      }
      candidates.push_back(
        {col_id, i < aggregate_input_max_abs.size() ? aggregate_input_max_abs[i] : std::nullopt});
    }
    if (!candidates.empty()) {
      widened_sum_cols = sums_to_widen(input_table, candidates, stream, mr);
    }
  }
  // A SUM over a DECIMAL128 column whose values in this batch provably keep every partial sum
  // within 64 bits (see decimal_sums_to_narrow) is computed over the column narrowed to DECIMAL64,
  // which cuDF aggregates much faster, and its result is widened back below. It uses the key column
  // index + narrowed_sum_key_offset, which keeps it in a request of its own.
  auto const narrowed_sum_key_offset = 2 * input_table.num_columns();
  std::unordered_set<int> narrowed_sum_cols;
  {
    std::vector<sum_candidate> candidates;
    for (size_t i = 0; i < aggregates.size(); ++i) {
      bool const is_struct = has_struct_col_indices && !aggregate_struct_col_indices[i].empty();
      if (is_struct || aggregates[i] != cudf::aggregation::Kind::SUM) { continue; }
      auto const col_id = aggregate_idx[i];
      if (!narrowed_decimal_sum_type(input_table.column(col_id).type())) { continue; }
      candidates.push_back(
        {col_id, i < aggregate_input_max_abs.size() ? aggregate_input_max_abs[i] : std::nullopt});
    }
    if (!candidates.empty()) {
      narrowed_sum_cols = decimal_sums_to_narrow(input_table, candidates, stream, mr);
    }
  }
  // TODO: Deduplicate aggregation requests for compound aggregations.
  std::unordered_map<int, std::vector<std::unique_ptr<cudf::groupby_aggregation>>> input_col_to_agg;
  std::unordered_map<int, std::vector<size_t>> input_col_to_output_idx;
  std::vector<int> input_col_order;
  for (size_t i = 0; i < aggregates.size(); ++i) {
    const auto& aggregate_kind = aggregates[i];
    int aggregate_col_id;
    if (has_struct_col_indices && !aggregate_struct_col_indices[i].empty()) {
      // Multi-column COLLECT_SET: use a unique synthetic negative key for this slot.
      aggregate_col_id = -(static_cast<int>(i) + 1);
    } else {
      aggregate_col_id = aggregate_idx[i];
      if (aggregate_kind == cudf::aggregation::Kind::SUM &&
          widened_sum_cols.contains(aggregate_col_id)) {
        aggregate_col_id += widened_sum_key_offset;
      } else if (aggregate_kind == cudf::aggregation::Kind::SUM &&
                 narrowed_sum_cols.contains(aggregate_col_id)) {
        aggregate_col_id += narrowed_sum_key_offset;
      }
    }
    if (!input_col_to_agg.contains(aggregate_col_id)) {
      input_col_order.push_back(aggregate_col_id);
    }
    if (aggregate_kind == cudf::aggregation::Kind::M2) {
      auto& aggs = input_col_to_agg[aggregate_col_id];
      aggs.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
      aggs.push_back(cudf::make_mean_aggregation<cudf::groupby_aggregation>());
      aggs.push_back(cudf::make_m2_aggregation<cudf::groupby_aggregation>());
      input_col_to_output_idx[aggregate_col_id].push_back(i);
      continue;
    }
    std::unique_ptr<cudf::groupby_aggregation> groupby_aggregation;
    if (aggregate_kind == cudf::aggregation::Kind::COLLECT_SET) {
      groupby_aggregation =
        cudf::make_collect_set_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE);
    } else if (aggregate_kind == cudf::aggregation::Kind::COLLECT_LIST) {
      groupby_aggregation =
        cudf::make_collect_list_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE);
    } else {
      groupby_aggregation = get_local_aggregation<cudf::groupby_aggregation>(aggregate_kind);
    }
    input_col_to_agg[aggregate_col_id].push_back(std::move(groupby_aggregation));
    input_col_to_output_idx[aggregate_col_id].push_back(i);
  }

  // Temp struct columns for multi-col COLLECT_SET and widened SUM inputs. They back
  // `requests[i].values` and are released right after the groupby call.
  std::vector<std::unique_ptr<cudf::column>> temp_struct_cols;

  std::vector<cudf::groupby::aggregation_request> requests;
  // Widened INT64 SUM key -> its low-half column; the requests for these are appended below.
  std::vector<std::pair<int, cudf::column_view>> low_half_inputs;
  for (int aggregate_col_id : input_col_order) {
    cudf::groupby::aggregation_request request;
    if (aggregate_col_id < 0) {
      // Multi-col COLLECT_SET: synthesize a struct column from the component columns.
      // The synthetic key is -(slot_index + 1), so slot_index = -aggregate_col_id - 1.
      size_t slot_idx            = static_cast<size_t>(-aggregate_col_id - 1);
      const auto& struct_indices = aggregate_struct_col_indices[slot_idx];
      std::vector<std::unique_ptr<cudf::column>> struct_children;
      for (int col_idx : struct_indices) {
        struct_children.push_back(std::make_unique<cudf::column>(
          input_table.column(col_idx), stream, memory_space.get_default_allocator()));
      }
      auto struct_col =
        cudf::make_structs_column(input_table.num_rows(),
                                  std::move(struct_children),
                                  0,
                                  cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                  stream,
                                  memory_space.get_default_allocator());
      request.values = struct_col->view();
      temp_struct_cols.push_back(std::move(struct_col));
    } else if (aggregate_col_id >= narrowed_sum_key_offset) {
      auto const& col = input_table.column(aggregate_col_id - narrowed_sum_key_offset);
      auto narrow_col = cudf::cast(
        col, *narrowed_decimal_sum_type(col.type()), stream, memory_space.get_default_allocator());
      request.values = narrow_col->view();
      temp_struct_cols.push_back(std::move(narrow_col));
    } else if (aggregate_col_id >= widened_sum_key_offset) {
      auto const& col = input_table.column(aggregate_col_id - widened_sum_key_offset);
      if (split_wide_integer_sums && col.type().id() == cudf::type_id::INT64) {
        auto [high, low] = split_int64_halves(col, stream, memory_space.get_default_allocator());
        request.values   = high->view();
        low_half_inputs.emplace_back(aggregate_col_id, low->view());
        temp_struct_cols.push_back(std::move(high));
        temp_struct_cols.push_back(std::move(low));
      } else {
        auto widened_col = cudf::cast(
          col, *widened_sum_type(col.type()), stream, memory_space.get_default_allocator());
        request.values = widened_col->view();
        temp_struct_cols.push_back(std::move(widened_col));
      }
    } else {
      request.values = input_table.column(aggregate_col_id);
      // cuDF's hash group-by rejects dictionary values, sending the whole batch down the sort
      // path; a count reads only validity, which the codes share.
      bool const counts_only =
        std::ranges::all_of(input_col_to_agg[aggregate_col_id], [](auto const& agg) {
          return agg->kind == cudf::aggregation::Kind::COUNT_VALID ||
                 agg->kind == cudf::aggregation::Kind::COUNT_ALL;
        });
      if (request.values.type().id() == cudf::type_id::DICTIONARY32 && counts_only) {
        request.values = cudf::dictionary_column_view(request.values).get_indices_annotated();
      }
    }
    request.aggregations = std::move(input_col_to_agg[aggregate_col_id]);
    requests.push_back(std::move(request));
  }
  // The low halves follow every request in input_col_order, so the result loop below, which walks
  // input_col_order, sees only the high halves and fetches the matching low half from here.
  std::unordered_map<int, size_t> low_half_request_idx;
  for (auto const& [key, low] : low_half_inputs) {
    cudf::groupby::aggregation_request request;
    request.values = low;
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    low_half_request_idx.emplace(key, requests.size());
    requests.push_back(std::move(request));
  }

  // The selector is outside input_col_order, so the result loop skips it.
  // It survives the M2 path below, which sorts every request's values.
  std::vector<cudf::size_type> const carried(carried_idx.begin(), carried_idx.end());
  std::optional<detail::carried_row_selector> row_selector;
  if (!carried_idx.empty()) {
    row_selector = detail::append_carried_row_selector(
      requests, input_table.select(carried), carried_order, stream, mr);
  }

  // cuDF's hash M2 computes sum(x*x) - sum(x)*sum(x)/n, which can catastrophically
  // cancel for large offsets. Sort the keys and associated values explicitly so sorted::YES
  // selects the centered M2 implementation. Other aggregates retain the ordinary path.
  bool const stable_m2 =
    std::ranges::find(aggregates, cudf::aggregation::Kind::M2) != aggregates.end();
  std::unique_ptr<cudf::table> sorted_input;
  std::vector<cudf::order> key_order(group_cols.size(), cudf::order::ASCENDING);
  std::vector<cudf::null_order> key_null_order(group_cols.size(), cudf::null_order::AFTER);
  // Keys already verified ascending need no sort for the stable M2 path either.
  if (stable_m2 && !keys_sorted) {
    auto columns = group_cols;
    for (auto const& request : requests) {
      columns.push_back(request.values);
    }
    sorted_input = cudf::sort_by_key(cudf::table_view(columns),
                                     cudf::table_view(group_cols),
                                     key_order,
                                     key_null_order,
                                     stream,
                                     mr);
    for (size_t i = 0; i < group_cols.size(); ++i) {
      group_cols[i] = sorted_input->get_column(i).view();
    }
    for (size_t i = 0; i < requests.size(); ++i) {
      requests[i].values = sorted_input->get_column(group_cols.size() + i).view();
    }
  }
  cudf::groupby::groupby grpby_obj(
    cudf::table_view(group_cols),
    cudf::null_policy::INCLUDE,
    (stable_m2 || keys_sorted) ? cudf::sorted::YES : cudf::sorted::NO,
    key_order,
    key_null_order);

  // Call cudf groupby and populate output columns
  auto groupby_result = grpby_obj.aggregate(requests, stream, mr);
  // The sorted path emits groups in input order.
  if (sorted_output != nullptr) { *sorted_output = keys_sorted && !use_label_keys; }
  // Nothing reads the temporary input buffers after the groupby, so release them before the
  // allocations below. The result loop only reads type metadata from `requests[i].values`.
  temp_struct_cols.clear();
  // Likewise the codes of encoded keys, one INT32 per input row: keep only the distinct strings.
  for (std::size_t i = 0; i < encoded_key_owners.size(); ++i) {
    if (!encoded_key_owners[i]) { continue; }
    auto contents = encoded_key_owners[i]->release();
    encoded_key_owners[i] =
      std::move(contents.children[cudf::dictionary_column_view::keys_column_index]);
    encoded_key_strings[i] = encoded_key_owners[i]->view();
  }
  auto output_cols = groupby_result.first->release();

  // Expand the single label key back into the original group key columns. The groupby emits
  // one row per distinct label, so this gather runs at group cardinality, not input rows.
  if (use_label_keys) {
    auto key_table = cudf::gather(label_key_values->view(),
                                  output_cols[0]->view(),
                                  cudf::out_of_bounds_policy::DONT_CHECK,
                                  stream,
                                  mr);
    output_cols    = key_table->release();
  }
  // A dictionary carrier ends at the aggregate, so its keys leave as strings.
  for (size_t i = 0; i < carrier_keys.size(); i++) {
    if (!carrier_keys[i]) { continue; }
    output_cols[i] = decode_key_codes(output_cols[i]->view(), *carrier_keys[i], stream, mr);
  }

  // Decode dictionary-encoded group key columns back to STRING
  for (size_t i = 0; i < group_idx.size(); i++) {
    if (encoded_key_strings[i]) {
      if (!encoded_keys) {
        output_cols[i] =
          decode_key_codes(output_cols[i]->view(), *encoded_key_strings[i], stream, mr);
        // Nothing else reads the key's distinct strings.
        encoded_key_strings[i].reset();
        encoded_key_owners[i].reset();
      }
    } else if (output_cols[i]->type().id() == cudf::type_id::DICTIONARY32) {
      output_cols[i] = decode_dictionary_carrier(output_cols[i]->view(), stream, mr);
    }
  }

  auto const layout =
    grouped_aggregate_layout{group_idx.size(), aggregate_idx.size(), carried_idx.size()};
  output_cols.resize(layout.carried_column(0));
  for (size_t i = 0; i < input_col_order.size(); ++i) {
    int aggregate_col_id     = input_col_order[i];
    auto& aggregation_result = groupby_result.second[i];

    const auto& output_idx = input_col_to_output_idx[aggregate_col_id];
    size_t result_idx      = 0;
    for (size_t j = 0; j < output_idx.size(); ++j) {
      if (aggregates[output_idx[j]] == cudf::aggregation::Kind::M2) {
        auto count = std::move(aggregation_result.results[result_idx++]);
        auto mean  = std::move(aggregation_result.results[result_idx++]);
        auto m2    = std::move(aggregation_result.results[result_idx++]);
        output_cols[layout.partial_column(output_idx[j])] =
          make_stddev_state(std::move(count), std::move(mean), std::move(m2), stream, mr);
        continue;
      }
      auto const k = result_idx++;
      if (requests[i].aggregations[k]->kind == cudf::aggregation::Kind::COUNT_VALID ||
          requests[i].aggregations[k]->kind == cudf::aggregation::Kind::COUNT_ALL) {
        aggregation_result.results[k] = cudf::cast(
          aggregation_result.results[k]->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
      }
      // Widen SUM results only when aggregation ran at the original input width. Requests
      // with synthetic widened-SUM keys already produce the required wider decimal type.
      if (requests[i].aggregations[k]->kind == cudf::aggregation::Kind::SUM &&
          aggregate_col_id >= 0 && aggregate_col_id < widened_sum_key_offset) {
        if (auto widened_type = widened_decimal_sum_type(requests[i].values.type())) {
          aggregation_result.results[k] =
            cudf::cast(aggregation_result.results[k]->view(), *widened_type, stream, mr);
        }
      }
      // A split INT64 SUM summed its high half here; add the low half for the exact DECIMAL128 sum.
      if (requests[i].aggregations[k]->kind == cudf::aggregation::Kind::SUM) {
        if (auto const low = low_half_request_idx.find(aggregate_col_id);
            low != low_half_request_idx.end()) {
          aggregation_result.results[k] =
            combine_int64_halves(aggregation_result.results[k]->view(),
                                 groupby_result.second[low->second].results[0]->view(),
                                 stream,
                                 mr);
        }
      }
      // A narrowed SUM returns to the DECIMAL128 type of its input column.
      if (requests[i].aggregations[k]->kind == cudf::aggregation::Kind::SUM &&
          aggregate_col_id >= narrowed_sum_key_offset) {
        auto const original_type =
          input_table.column(aggregate_col_id - narrowed_sum_key_offset).type();
        aggregation_result.results[k] =
          cudf::cast(aggregation_result.results[k]->view(), original_type, stream, mr);
      }
      size_t output_col_id       = layout.partial_column(output_idx[j]);
      output_cols[output_col_id] = std::move(aggregation_result.results[k]);
    }
  }

  if (row_selector) {
    for (auto& column : detail::gather_carried_columns(
           input_table.select(carried),
           *row_selector,
           groupby_result.second[row_selector->request_idx].results.front()->view(),
           stream,
           mr)) {
      output_cols.push_back(std::move(column));
    }
    if (!carried_order.empty()) {
      SIRIUS_LOG_DEBUG(
        "local_grouped_agg: carried row ranked by {} order key(s) ({} rows in, {} groups)",
        carried_order.positions.size(),
        input_table.num_rows(),
        output_cols.back()->size());
    }
  }

  if (encoded_keys) { *encoded_keys = std::move(encoded_key_owners); }
  return std::make_unique<cudf::table>(std::move(output_cols));
}

/// The aggregation that combines partial results of a local aggregation of kind @p kind.
std::unique_ptr<cudf::groupby_aggregation> make_reaggregation(cudf::aggregation::Kind kind)
{
  switch (kind) {
    case cudf::aggregation::Kind::MIN:
      return cudf::make_min_aggregation<cudf::groupby_aggregation>();
    case cudf::aggregation::Kind::MAX:
      return cudf::make_max_aggregation<cudf::groupby_aggregation>();
    case cudf::aggregation::Kind::SUM:
    case cudf::aggregation::Kind::COUNT_ALL:
    case cudf::aggregation::Kind::COUNT_VALID:
      return cudf::make_sum_aggregation<cudf::groupby_aggregation>();
    case cudf::aggregation::Kind::COLLECT_SET:
      return cudf::make_merge_sets_aggregation<cudf::groupby_aggregation>();
    case cudf::aggregation::Kind::M2:
      return cudf::make_merge_m2_aggregation<cudf::groupby_aggregation>();
    default:
      throw std::runtime_error("Unsupported cudf aggregate kind for grouping sets: " +
                               std::to_string(static_cast<int>(kind)));
  }
}

/// The empty grouping set over an empty input: one row with zero counts and NULL for every
/// other finalized aggregate. Compound aggregates retain neutral partial states.
std::vector<std::unique_ptr<cudf::column>> make_empty_input_row(
  cudf::table_view aggregate_cols,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> row;
  row.reserve(aggregates.size());
  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    auto const kind = aggregates[i];
    if (kind == cudf::aggregation::Kind::COUNT_ALL ||
        kind == cudf::aggregation::Kind::COUNT_VALID) {
      row.push_back(cast_if_needed(make_constant_column<int64_t>(0, 1, stream, mr),
                                   aggregate_cols.column(i).type(),
                                   stream,
                                   mr));
    } else if (kind == cudf::aggregation::Kind::COLLECT_SET) {
      // An empty set, so that COUNT(DISTINCT) of the empty input is 0.
      auto offsets = make_constant_column<cudf::size_type>(0, 2, stream, mr);
      auto child   = cudf::empty_like(cudf::lists_column_view(aggregate_cols.column(i)).child());
      row.push_back(cudf::make_lists_column(
        1,
        std::move(offsets),
        std::move(child),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)));
    } else if (kind == cudf::aggregation::Kind::M2) {
      // MERGE_M2 ignores zero-count states. Valid children also let finalization read
      // count directly and produce NULL, without depending on the STRUCT's parent mask.
      row.push_back(make_stddev_state(make_constant_column<int64_t>(0, 1, stream, mr),
                                      make_constant_column<double>(0, 1, stream, mr),
                                      make_constant_column<double>(0, 1, stream, mr),
                                      stream,
                                      mr));
    } else {
      row.push_back(make_null_column(aggregate_cols.column(i), 1, stream, mr));
    }
  }
  return row;
}

/// Expand the partial aggregate @p partial, grouped by all @p num_keys keys, into one block of
/// rows per grouping set. See `gpu_aggregate_impl::local_grouping_sets_aggregate()`.
///
/// @p encoded_keys is empty, or has one entry per key: for a key that @p partial holds as INT32
/// codes (see grouped_aggregate_table()), the STRING column of the distinct strings they index;
/// otherwise null. Such keys are re-aggregated on their codes and decoded to STRING only in the
/// output.
std::unique_ptr<cudf::table> expand_grouping_sets(
  cudf::table_view partial,
  std::size_t num_keys,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<std::set<std::size_t>>& grouping_sets,
  const std::vector<std::vector<std::size_t>>& grouping_functions,
  const std::vector<std::unique_ptr<cudf::column>>& encoded_keys,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::optional<cudf::column_view>> key_strings(num_keys);
  for (std::size_t k = 0; k < encoded_keys.size() && k < num_keys; ++k) {
    if (encoded_keys[k]) { key_strings[k] = encoded_keys[k]->view(); }
  }

  std::vector<cudf::size_type> aggregate_col_ids(aggregates.size());
  std::iota(aggregate_col_ids.begin(), aggregate_col_ids.end(), static_cast<int>(num_keys));
  auto const partial_aggregates = partial.select(aggregate_col_ids);

  // Owners of the columns that the per-set views below reference.
  std::vector<std::vector<std::unique_ptr<cudf::column>>> owned(grouping_sets.size());
  std::vector<cudf::table_view> set_views(grouping_sets.size());
  // Each computed set in the layout of `partial`: every key (NULL where the set leaves it out)
  // followed by the aggregates. A set can be computed from any computed set whose keys contain its
  // own, because re-aggregating a re-aggregated partial is still exact.
  std::vector<std::optional<cudf::table_view>> results(grouping_sets.size());

  // Sets with more keys first, so a coarser set can start from a smaller, finer result rather
  // than the partial (each ROLLUP level from the one above it).
  std::vector<std::size_t> order(grouping_sets.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::stable_sort(order, [&](std::size_t lhs, std::size_t rhs) {
    return grouping_sets[lhs].size() > grouping_sets[rhs].size();
  });

  for (auto const set_idx : order) {
    auto const& set = grouping_sets[set_idx];
    auto& owner     = owned[set_idx];
    owner.reserve(num_keys + aggregates.size() + 1 + grouping_functions.size());
    std::vector<cudf::column_view> keys(num_keys);
    std::vector<cudf::column_view> values;
    values.reserve(aggregates.size());
    cudf::size_type num_rows = 0;

    if (set.size() == num_keys) {
      // The partial aggregate is already grouped by this set.
      for (std::size_t k = 0; k < num_keys; ++k) {
        keys[k] = partial.column(static_cast<cudf::size_type>(k));
      }
      for (auto const& col : partial_aggregates) {
        values.push_back(col);
      }
      num_rows = partial.num_rows();
    } else {
      // The smallest computed result grouped by a superset of this set's keys.
      cudf::table_view source = partial;
      for (std::size_t other = 0; other < grouping_sets.size(); ++other) {
        auto const& candidate = grouping_sets[other];
        if (results[other] && results[other]->num_rows() < source.num_rows() &&
            std::ranges::includes(candidate, set)) {
          source = *results[other];
        }
      }
      auto const source_aggregates = source.select(aggregate_col_ids);

      std::vector<cudf::column_view> set_keys;
      set_keys.reserve(set.empty() ? 1 : set.size());
      std::unique_ptr<cudf::column> constant_key;
      if (set.empty()) {
        constant_key = make_constant_column<int8_t>(0, source.num_rows(), stream, mr);
        set_keys.push_back(constant_key->view());
      }
      for (auto const k : set) {
        set_keys.push_back(source.column(static_cast<cudf::size_type>(k)));
      }
      cudf::groupby::groupby grouper(cudf::table_view(set_keys), cudf::null_policy::INCLUDE);
      std::vector<cudf::groupby::aggregation_request> requests(aggregates.size());
      for (std::size_t i = 0; i < aggregates.size(); ++i) {
        requests[i].values = source_aggregates.column(static_cast<cudf::size_type>(i));
        requests[i].aggregations.push_back(make_reaggregation(aggregates[i]));
      }
      auto [grouped_keys, grouped_results] = grouper.aggregate(requests, stream, mr);
      constant_key.reset();
      num_rows = grouped_keys->num_rows();

      if (set.empty() && num_rows == 0) {
        for (auto& col : make_empty_input_row(partial_aggregates, aggregates, stream, mr)) {
          values.push_back(col->view());
          owner.push_back(std::move(col));
        }
        num_rows = 1;
      } else {
        // Re-aggregating a COUNT with SUM widens it, so match the partial column types.
        for (std::size_t i = 0; i < grouped_results.size(); ++i) {
          auto col =
            cast_if_needed(std::move(grouped_results[i].results[0]),
                           partial_aggregates.column(static_cast<cudf::size_type>(i)).type(),
                           stream,
                           mr);
          values.push_back(col->view());
          owner.push_back(std::move(col));
        }
      }

      auto key_cols       = grouped_keys->release();
      std::size_t key_pos = set.empty() ? 1 : 0;
      for (std::size_t k = 0; k < num_keys; ++k) {
        if (set.contains(k)) {
          keys[k] = key_cols[key_pos]->view();
          owner.push_back(std::move(key_cols[key_pos++]));
        } else {
          auto nulls =
            make_null_column(partial.column(static_cast<cudf::size_type>(k)), num_rows, stream, mr);
          keys[k] = nulls->view();
          owner.push_back(std::move(nulls));
        }
      }
    }

    std::vector<cudf::column_view> result_cols(keys.begin(), keys.end());
    result_cols.insert(result_cols.end(), values.begin(), values.end());
    results[set_idx] = cudf::table_view(result_cols);

    // The output holds the strings of encoded keys; `results` keeps their codes.
    for (std::size_t k = 0; k < num_keys; ++k) {
      if (!key_strings[k]) { continue; }
      auto strings = set.contains(k) ? decode_key_codes(keys[k], *key_strings[k], stream, mr)
                                     : make_null_column(*key_strings[k], num_rows, stream, mr);
      keys[k]      = strings->view();
      owner.push_back(std::move(strings));
    }

    std::vector<cudf::column_view> cols;
    cols.reserve(num_keys + 1 + grouping_functions.size() + aggregates.size());
    cols.assign(keys.begin(), keys.end());
    auto set_id =
      make_constant_column<int32_t>(static_cast<int32_t>(set_idx), num_rows, stream, mr);
    cols.push_back(set_id->view());
    owner.push_back(std::move(set_id));
    for (auto const& function : grouping_functions) {
      // GROUPING(a, b, ...) has one bit per argument, the first argument most significant, set
      // when the argument is not in the grouping set.
      int64_t value = 0;
      for (auto const k : function) {
        value = (value << 1) | (set.contains(k) ? 0 : 1);
      }
      auto col = make_constant_column<int64_t>(value, num_rows, stream, mr);
      cols.push_back(col->view());
      owner.push_back(std::move(col));
    }
    cols.insert(cols.end(), values.begin(), values.end());
    set_views[set_idx] = cudf::table_view(cols);
  }

  return cudf::concatenate(set_views, stream, mr);
}

/// @p plan, each SUM input's plan-time magnitude bound, with the bounds of @p input's columns
/// where the plan has none.
std::vector<std::optional<std::uint64_t>> with_batch_max_abs(
  std::vector<std::optional<std::uint64_t>> const& plan,
  std::vector<int> const& aggregate_idx,
  data::batch_properties_ptr const& input)
{
  if (!input) { return plan; }
  std::vector<std::optional<std::uint64_t>> out(plan);
  out.resize(aggregate_idx.size());
  for (std::size_t i = 0; i < aggregate_idx.size(); ++i) {
    if (!out[i]) { out[i] = input->max_abs_of(aggregate_idx[i]); }
  }
  return out;
}

/// The properties of a group-by's output (`[keys..., aggregates..., carried...]`): each key
/// column's values are the input key's. A sorted-path output (@p sorted_output) has its groups in
/// input order: with @p keys_grouped the input's ordering carries over to the key columns;
/// otherwise the single key was checked ascending.
data::batch_properties_ptr grouped_output_properties(data::batch_properties const* input,
                                                     cudf::table_view const& input_view,
                                                     bool sorted_output,
                                                     bool keys_grouped,
                                                     std::vector<cudf::size_type> const& group,
                                                     cudf::table const& output)
{
  std::vector<cudf::size_type> source(static_cast<std::size_t>(output.num_columns()), -1);
  std::copy(group.begin(), group.end(), source.begin());
  data::batch_properties_ptr key_bounds;
  if (input != nullptr) {
    if (auto const bounds = data::unordered(*input)) {
      auto bounds_source = source;
      for (std::size_t k = 0; k < group.size(); ++k) {
        if (output.get_column(static_cast<cudf::size_type>(k)).type() !=
            input_view.column(group[k]).type()) {
          bounds_source[k] = -1;
        }
      }
      key_bounds = data::remap_properties(*bounds, bounds_source);
    }
  }
  if (!sorted_output) { return key_bounds; }
  if (keys_grouped && input != nullptr) {
    auto remapped = data::remap_properties(*input, source);
    if (!remapped || !remapped->ordered()) { return key_bounds; }
    auto out = std::make_shared<data::batch_properties>(*remapped);
    // One row per group; the leading key alone identifies a group when every other key is a
    // function of it.
    auto const leading  = out->keys.front();
    out->leading_unique = true;
    for (cudf::size_type k = 0; k < static_cast<cudf::size_type>(group.size()); ++k) {
      if (k != leading && std::ranges::find(out->determined, k) == out->determined.end()) {
        out->leading_unique = false;
      }
    }
    return out;
  }
  if (group.size() != 1 || output.num_columns() < 1) { return key_bounds; }
  auto const key = output.get_column(0).view();
  if (key.has_nulls() || !cudf::is_fixed_width(key.type()) || cudf::is_floating_point(key.type())) {
    return key_bounds;
  }
  auto out            = key_bounds ? std::make_shared<data::batch_properties>(*key_bounds)
                                   : std::make_shared<data::batch_properties>();
  out->keys           = {0};
  out->leading_unique = true;
  return out;
}

}  // namespace

std::shared_ptr<cucascade::data_batch> gpu_aggregate_impl::local_grouped_aggregate(
  const cucascade::read_only_data_batch& input,
  const std::vector<int>& group_idx,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<int>& aggregate_idx,
  const std::vector<std::vector<int>>& aggregate_struct_col_indices,
  const std::vector<int>& carried_idx,
  const carried_row_order& carried_order,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  const std::vector<std::optional<std::uint64_t>>& aggregate_input_max_abs,
  const std::vector<bool>& aggregate_is_wide_integer_sum,
  bool split_wide_integer_sums,
  cudf::size_type* num_groups,
  bool enable_low_cardinality_groupby,
  data::batch_properties_policy ordering_policy)
{
  auto const input_view = get_cudf_table_view(input);
  std::vector<cudf::size_type> const group(group_idx.begin(), group_idx.end());
  auto const input_properties = ordering_policy.enabled ? data::properties_of(input) : nullptr;
  auto const input_ordering =
    input_properties && input_properties->ordered() ? input_properties : nullptr;
  bool const keys_grouped = input_ordering && data::ordering_groups(*input_ordering, group);
  if (input_properties && ordering_policy.verify) {
    data::verify_properties(input_view, *input_properties, "grouped aggregate input", stream);
  }
  auto const max_abs = with_batch_max_abs(aggregate_input_max_abs, aggregate_idx, input_properties);
  bool sorted_output = false;
  auto output_table  = grouped_aggregate_table(input_view,
                                              group_idx,
                                              aggregates,
                                              aggregate_idx,
                                              aggregate_struct_col_indices,
                                              carried_idx,
                                              carried_order,
                                              stream,
                                              memory_space,
                                              max_abs,
                                              aggregate_is_wide_integer_sum,
                                              split_wide_integer_sums,
                                              enable_low_cardinality_groupby,
                                              nullptr,
                                              keys_grouped,
                                              &sorted_output);
  if (num_groups != nullptr) { *num_groups = output_table->num_rows(); }
  // The low-cardinality path gathers a dictionary carrier key as-is; the carrier ends here.
  std::vector<std::size_t> decode_keys;
  for (std::size_t key = 0; key < group_idx.size(); ++key) {
    if (output_table->get_column(static_cast<cudf::size_type>(key)).type().id() ==
        cudf::type_id::DICTIONARY32) {
      decode_keys.push_back(key);
    }
  }
  if (!decode_keys.empty()) {
    auto columns = output_table->release();
    for (auto const key : decode_keys) {
      columns[key] = decode_dictionary_carrier(
        columns[key]->view(), stream, memory_space.get_default_allocator());
    }
    output_table = std::make_unique<cudf::table>(std::move(columns));
  }
  auto output_ordering =
    ordering_policy.enabled
      ? grouped_output_properties(
          input_properties.get(), input_view, sorted_output, keys_grouped, group, *output_table)
      : nullptr;
  if (output_ordering && ordering_policy.verify) {
    data::verify_properties(
      output_table->view(), *output_ordering, "grouped aggregate output", stream);
  }
  auto batch = make_data_batch(std::move(output_table), memory_space, stream, telemetry_info);
  data::attach_properties(batch, std::move(output_ordering));
  return batch;
}

std::shared_ptr<cucascade::data_batch> gpu_aggregate_impl::local_grouping_sets_aggregate(
  const cucascade::read_only_data_batch& input,
  const std::vector<int>& group_idx,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<int>& aggregate_idx,
  const std::vector<std::vector<int>>& aggregate_struct_col_indices,
  const std::vector<std::set<std::size_t>>& grouping_sets,
  const std::vector<std::vector<std::size_t>>& grouping_functions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  const std::vector<std::optional<std::uint64_t>>& aggregate_input_max_abs,
  const std::vector<bool>& aggregate_is_wide_integer_sum,
  bool enable_low_cardinality_groupby)
{
  // Encoded STRING keys stay as codes through every re-aggregation, decoded once per set.
  std::vector<std::unique_ptr<cudf::column>> encoded_keys;
  auto partial      = grouped_aggregate_table(get_cudf_table_view(input),
                                         group_idx,
                                         aggregates,
                                         aggregate_idx,
                                         aggregate_struct_col_indices,
                                              {},
                                              {},
                                         stream,
                                         memory_space,
                                         aggregate_input_max_abs,
                                         aggregate_is_wide_integer_sum,
                                         false,
                                         enable_low_cardinality_groupby,
                                         &encoded_keys);
  auto output_table = expand_grouping_sets(partial->view(),
                                           group_idx.size(),
                                           aggregates,
                                           grouping_sets,
                                           grouping_functions,
                                           encoded_keys,
                                           stream,
                                           memory_space.get_default_allocator());
  return make_data_batch(std::move(output_table), memory_space, stream, telemetry_info);
}

}  // namespace op
}  // namespace sirius
