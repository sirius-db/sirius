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

#pragma once

#include "scan/test_utils.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <helper/type_conversions.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <op/sirius_physical_concat.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_operator.hpp>
#include <op/sirius_physical_partition.hpp>
#include <pipeline/sirius_pipeline.hpp>
#include <sirius_config.hpp>
#include <utils/utils.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace sirius::test::operator_utils {

using data_repository_mgr = cucascade::data_repository_manager;
inline std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> initialize_memory_manager(
  std::size_t n_gpus = 1)
{
  // Reset converter registry to avoid cross-test leakage
  sirius::converter_registry::reset_for_testing();

  cucascade::memory::reservation_manager_configurator builder;

  // Configure a modest GPU space
  const size_t gpu_capacity  = 512ull << 20;  // 512MB
  const double limit_ratio   = 0.75;
  const size_t host_capacity = 1ull << 30;  // 1GB

  builder.set_number_of_gpus(n_gpus)
    .set_gpu_usage_limit(gpu_capacity / n_gpus)
    .set_reservation_fraction_per_gpu(limit_ratio)
    .set_per_numa_region_capacity(host_capacity / n_gpus)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(std::move(space_configs));

  // Initialize converters used by data representations
  sirius::converter_registry::initialize();
  return manager;
}

/// @brief Process-wide memory manager shared by get_default_gpu_space / get_default_host_space.
inline sirius::memory::sirius_memory_reservation_manager& get_default_memory_manager()
{
  static auto manager = initialize_memory_manager();
  return *manager;
}

inline cucascade::memory::memory_space* get_default_gpu_space()
{
  return get_default_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
}

/// @brief Host space of the shared manager (host id 0, else the first host space; may be null).
inline cucascade::memory::memory_space* get_default_host_space()
{
  auto& manager = get_default_memory_manager();
  const cucascade::memory::memory_space* host =
    manager.get_memory_space(cucascade::memory::Tier::HOST, 0);
  if (host == nullptr) {
    auto host_spaces = manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (!host_spaces.empty()) { host = host_spaces.front(); }
  }
  return const_cast<cucascade::memory::memory_space*>(host);
}
inline rmm::device_async_resource_ref get_resource_ref(cucascade::memory::memory_space& space)
{
  return space.get_default_allocator();
}

inline rmm::cuda_stream_view default_stream() { return cudf::get_default_stream(); }

/**
 * @brief Horizontally concatenate multiple data_batch objects into a single data_batch.
 *
 * Takes multiple data_batch objects and combines their columns horizontally (side by side)
 * into a single data_batch with all columns.
 *
 * @param batches Vector of data_batch pointers to concatenate
 * @param space Memory space for the new batch
 * @return std::shared_ptr<cucascade::data_batch> New batch with all columns combined
 */
inline std::shared_ptr<cucascade::data_batch> concatenate_batches_horizontal(
  const std::vector<std::shared_ptr<cucascade::data_batch>>& batches,
  cucascade::memory::memory_space& space)
{
  if (batches.empty()) { throw std::runtime_error("Cannot concatenate empty batch list"); }

  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  // Collect all columns from all batches
  std::vector<std::unique_ptr<cudf::column>> all_columns;

  for (const auto& batch : batches) {
    auto table_view = sirius::get_cudf_table_view(*batch);

    // Release and collect each column from this table
    for (cudf::size_type i = 0; i < table_view.num_columns(); ++i) {
      // We need to make a copy of each column since we can't move from the const table_view
      all_columns.push_back(std::make_unique<cudf::column>(table_view.column(i), stream, mr));
    }
  }

  // Create new table from all collected columns
  auto concatenated_table = std::make_unique<cudf::table>(std::move(all_columns));

  // Create and return new data_batch
  auto gpu_repr = std::make_unique<cucascade::gpu_table_representation>(
    std::move(concatenated_table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

template <typename T>
inline std::vector<T> copy_column_to_host(const cudf::column_view& col)
{
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<int8_t> tmp(col.size());
    if (col.size() > 0) {
      cudaMemcpy(
        tmp.data(), col.data<int8_t>(), sizeof(int8_t) * col.size(), cudaMemcpyDeviceToHost);
    }
    std::vector<bool> host(col.size());
    for (size_t i = 0; i < col.size(); ++i) {
      host[i] = tmp[i] != 0;
    }
    return host;
  } else if constexpr (std::is_same_v<T, std::string>) {
    std::vector<std::string> host;
    if (col.size() == 0) { return host; }
    cudf::strings_column_view str_col(col);
    // The offsets child is not sliced with the parent: row i of a sliced column is
    // offsets[offset() + i]. Offsets may be INT32 or INT64 (large strings).
    auto const offsets     = sirius::scan_test_utils::copy_string_offsets(str_col.offsets());
    auto const first       = offsets[col.offset()];
    auto const chars_bytes = offsets[col.offset() + col.size()] - first;
    std::vector<char> chars(static_cast<std::size_t>(chars_bytes));
    if (!chars.empty()) {
      cudaMemcpy(chars.data(),
                 str_col.chars_begin(cudf::get_default_stream()) + first,
                 chars.size(),
                 cudaMemcpyDeviceToHost);
    }
    host.reserve(col.size());
    for (cudf::size_type i = 0; i < col.size(); ++i) {
      host.emplace_back(chars.data() + (offsets[col.offset() + i] - first),
                        chars.data() + (offsets[col.offset() + i + 1] - first));
    }
    return host;
  } else {
    std::vector<T> host(col.size());
    if (col.size() > 0) {
      cudaMemcpy(host.data(), col.data<T>(), sizeof(T) * col.size(), cudaMemcpyDeviceToHost);
    }
    return host;
  }
}

/// @brief Copy a column's per-row validity to host (true == valid). All-true if no null mask.
inline std::vector<bool> copy_validity_to_host(const cudf::column_view& col)
{
  std::vector<bool> host(col.size(), true);
  if (col.size() == 0 || col.null_mask() == nullptr) { return host; }
  auto const total_bits = col.offset() + col.size();
  auto const num_words  = static_cast<std::size_t>((total_bits + 31) / 32);
  std::vector<cudf::bitmask_type> words(num_words);
  cudaMemcpy(
    words.data(), col.null_mask(), num_words * sizeof(cudf::bitmask_type), cudaMemcpyDeviceToHost);
  for (cudf::size_type i = 0; i < col.size(); ++i) {
    auto const bit = i + col.offset();
    host[i]        = (words[bit / 32] >> (bit % 32)) & 1u;
  }
  return host;
}

template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_numeric_batch(
  cucascade::memory::memory_space& space, const std::vector<T>& values, cudf::type_id type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_numeric_column(
    cudf::data_type{type_id}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<int8_t> tmp(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      tmp[i] = static_cast<int8_t>(values[i]);
    }
    cudaMemcpy(col->mutable_view().data<int8_t>(),
               tmp.data(),
               sizeof(int8_t) * tmp.size(),
               cudaMemcpyHostToDevice);
  } else {
    cudaMemcpy(col->mutable_view().data<T>(),
               values.data(),
               sizeof(T) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

/// @brief Single numeric column batch where @p valids[i]==false makes row i NULL.
template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_numeric_batch_with_nulls(
  cucascade::memory::memory_space& space,
  const std::vector<T>& values,
  const std::vector<bool>& valids,
  cudf::type_id type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto null_mask = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mask_ptr = static_cast<cudf::bitmask_type*>(null_mask.data());
  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < size; ++i) {
    if (!valids[i]) {
      cudf::set_null_mask(mask_ptr, i, i + 1, false, stream);
      ++null_count;
    }
  }

  auto col = cudf::make_numeric_column(
    cudf::data_type{type_id}, size, std::move(null_mask), null_count, stream, mr);
  if (size > 0) {
    cudaMemcpy(col->mutable_view().data<T>(),
               values.data(),
               sizeof(T) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::unique_ptr<cudf::column> make_string_column(const std::vector<std::string>& values,
                                                        rmm::cuda_stream_view stream,
                                                        rmm::device_async_resource_ref mr)
{
  auto const strings_count = static_cast<cudf::size_type>(values.size());

  // Build offsets and chars on host
  std::vector<cudf::size_type> offsets(strings_count + 1, 0);
  cudf::size_type total_chars = 0;
  for (cudf::size_type i = 0; i < strings_count; ++i) {
    offsets[i + 1] = offsets[i] + static_cast<cudf::size_type>(values[i].size());
    total_chars    = offsets[i + 1];
  }
  std::vector<char> chars(static_cast<std::size_t>(total_chars));
  cudf::size_type cursor = 0;
  for (cudf::size_type i = 0; i < strings_count; ++i) {
    auto const& s = values[i];
    std::memcpy(chars.data() + cursor, s.data(), s.size());
    cursor += static_cast<cudf::size_type>(s.size());
  }

  // Offsets column
  auto offsets_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                               static_cast<cudf::size_type>(offsets.size()),
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
  cudaMemcpyAsync(offsets_col->mutable_view().data<cudf::size_type>(),
                  offsets.data(),
                  offsets.size() * sizeof(cudf::size_type),
                  cudaMemcpyHostToDevice,
                  stream.value());

  // Chars buffer
  rmm::device_buffer chars_buf(total_chars, stream, mr);
  if (total_chars > 0) {
    cudaMemcpyAsync(chars_buf.data(),
                    chars.data(),
                    chars.size() * sizeof(char),
                    cudaMemcpyHostToDevice,
                    stream.value());
  }

  return cudf::make_strings_column(strings_count,
                                   std::move(offsets_col),
                                   std::move(chars_buf),
                                   0,
                                   rmm::device_buffer{0, stream, mr});
}

inline std::shared_ptr<cucascade::data_batch> make_string_batch(
  cucascade::memory::memory_space& space, const std::vector<std::string>& values)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_string_column(values, stream, mr));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<cucascade::data_batch> make_decimal64_batch(
  cucascade::memory::memory_space& space, const std::vector<int64_t>& values, int32_t scale)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, scale},
                                           size,
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  cudaMemcpy(col->mutable_view().data<int64_t>(),
             values.data(),
             sizeof(int64_t) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

template <typename T>
inline std::shared_ptr<cucascade::data_batch> make_timestamp_batch(
  cucascade::memory::memory_space& space, const std::vector<T>& values, cudf::type_id ts_type_id)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_timestamp_column(
    cudf::data_type{ts_type_id}, size, cudf::mask_state::UNALLOCATED, stream, mr);

  // TIMESTAMP_DAYS uses 32-bit underlying storage; others use 64-bit
  if (ts_type_id == cudf::type_id::TIMESTAMP_DAYS) {
    cudaMemcpy(col->mutable_view().data<int32_t>(),
               values.data(),
               sizeof(int32_t) * values.size(),
               cudaMemcpyHostToDevice);
  } else {
    cudaMemcpy(col->mutable_view().data<int64_t>(),
               values.data(),
               sizeof(int64_t) * values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

template <typename TFirst, typename TSecond>
inline std::shared_ptr<cucascade::data_batch> make_two_column_batch(
  cucascade::memory::memory_space& space,
  const std::vector<TFirst>& col0_values,
  const std::vector<TSecond>& col1_values,
  cudf::type_id col1_type_id,
  std::optional<int32_t> decimal_scale      = std::nullopt,
  std::optional<cudf::type_id> col0_type_id = std::nullopt)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();

  // Column 0: INT64 filter column
  auto col0 =
    cudf::make_numeric_column(cudf::data_type{col0_type_id.value_or(cudf::type_id::INT64)},
                              static_cast<cudf::size_type>(col0_values.size()),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  cudaMemcpy(col0->mutable_view().data<TFirst>(),
             col0_values.data(),
             sizeof(TFirst) * col0_values.size(),
             cudaMemcpyHostToDevice);

  std::unique_ptr<cudf::column> col1;
  if constexpr (std::is_same_v<TSecond, bool>) {
    std::vector<int8_t> tmp(col1_values.size());
    for (size_t i = 0; i < col1_values.size(); ++i) {
      tmp[i] = static_cast<int8_t>(col1_values[i]);
    }
    col1 = cudf::make_numeric_column(cudf::data_type{col1_type_id},
                                     static_cast<cudf::size_type>(col1_values.size()),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
    cudaMemcpy(col1->mutable_view().data<int8_t>(),
               tmp.data(),
               sizeof(int8_t) * tmp.size(),
               cudaMemcpyHostToDevice);
  } else if constexpr (std::is_same_v<TSecond, std::string>) {
    col1 = make_string_column(col1_values, stream, mr);
  } else if (col1_type_id == cudf::type_id::TIMESTAMP_DAYS ||
             col1_type_id == cudf::type_id::TIMESTAMP_MICROSECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_MILLISECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_SECONDS ||
             col1_type_id == cudf::type_id::TIMESTAMP_NANOSECONDS) {
    col1 = cudf::make_timestamp_column(cudf::data_type{col1_type_id},
                                       static_cast<cudf::size_type>(col1_values.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       mr);
    if (col1_type_id == cudf::type_id::TIMESTAMP_DAYS) {
      cudaMemcpy(col1->mutable_view().data<int32_t>(),
                 col1_values.data(),
                 sizeof(int32_t) * col1_values.size(),
                 cudaMemcpyHostToDevice);
    } else {
      cudaMemcpy(col1->mutable_view().data<int64_t>(),
                 col1_values.data(),
                 sizeof(int64_t) * col1_values.size(),
                 cudaMemcpyHostToDevice);
    }
  } else if (col1_type_id == cudf::type_id::DECIMAL32 || col1_type_id == cudf::type_id::DECIMAL64 ||
             col1_type_id == cudf::type_id::DECIMAL128) {
    auto data_type = cudf::data_type{col1_type_id, decimal_scale.value_or(0)};
    col1           = cudf::make_fixed_point_column(data_type,
                                         static_cast<cudf::size_type>(col1_values.size()),
                                         cudf::mask_state::UNALLOCATED,
                                         stream,
                                         mr);
    cudaMemcpy(col1->mutable_view().data<int64_t>(),
               col1_values.data(),
               sizeof(int64_t) * col1_values.size(),
               cudaMemcpyHostToDevice);
  } else {
    col1 = cudf::make_numeric_column(cudf::data_type{col1_type_id},
                                     static_cast<cudf::size_type>(col1_values.size()),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
    cudaMemcpy(col1->mutable_view().data<TSecond>(),
               col1_values.data(),
               sizeof(TSecond) * col1_values.size(),
               cudaMemcpyHostToDevice);
  }

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col0));
  cols.push_back(std::move(col1));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream);
  auto batch_id = ::sirius::get_next_batch_id();
  return cucascade::data_batch::make(batch_id, std::move(gpu_repr));
}

//===----------------------------------------------------------------------===//
// Bare operator-tree fixtures (no pipelines are built)
//===----------------------------------------------------------------------===//

/// @brief Depth-first, root-first numbering of a bare operator tree, standing in for
/// pipeline::assign_operator_ids in fixtures that never build pipelines. Operator code reads
/// get_operator_id(), which rejects the unassigned sentinel.
inline void number_operator_tree(sirius::op::sirius_physical_operator& op, size_t& next_id)
{
  op.operator_id = next_id++;
  for (auto& child : op.children) {
    if (child) { number_operator_tree(*child, next_id); }
  }
}

/// @brief Logical type list holding a single INTEGER.
inline duckdb::vector<sirius::logical_type> int32_types()
{
  return sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
}

/// @brief A childless single-INTEGER PROJECTION, used as a join child or pipeline producer.
inline duckdb::unique_ptr<sirius::op::sirius_physical_operator> make_int32_projection(
  duckdb::idx_t estimated_cardinality = 0)
{
  return duckdb::make_uniq<sirius::op::sirius_physical_operator>(
    sirius::op::SiriusPhysicalOperatorType::PROJECTION, int32_types(), estimated_cardinality);
}

/**
 * @brief Owns the LogicalComparisonJoin and the hash join built from it. The logical join must
 * outlive the hash join, which stores its types by reference.
 */
struct int_hash_join_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius::op::sirius_physical_hash_join> hash_join;
};

/**
 * @brief A numbered hash join with one INTEGER equality condition on column 0 of both sides; both
 * children are single-INTEGER projections.
 *
 * @param join_type Join type (INNER, LEFT, RIGHT, ...).
 * @param output_types Logical output types of the join.
 * @param hash_partition_bytes Partition sizing bytes handed to the hash join.
 */
inline int_hash_join_fixture make_int_equi_hash_join(
  duckdb::JoinType join_type,
  duckdb::vector<duckdb::LogicalType> output_types = {duckdb::LogicalType::INTEGER},
  uint64_t hash_partition_bytes                    = sirius::config::DEFAULT_HASH_PARTITION_BYTES)
{
  int_hash_join_fixture fixture;
  fixture.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  fixture.logical_join->types = std::move(output_types);

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond;
  cond.left  = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.right = duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0);
  cond.comparison = duckdb::ExpressionType::COMPARE_EQUAL;
  conditions.push_back(std::move(cond));

  fixture.hash_join = duckdb::make_uniq<sirius::op::sirius_physical_hash_join>(
    *fixture.logical_join,
    make_int32_projection(),
    make_int32_projection(),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    duckdb::vector<duckdb::idx_t>{},  // left_projection_map (empty = all)
    duckdb::vector<duckdb::idx_t>{},  // right_projection_map (empty = all)
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),  // delim_types
    1000,                                                            // estimated_cardinality
    nullptr,                                                         // pushdown_info
    sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    sirius::op::dynamic_filter_publish_plan{},
    hash_partition_bytes);

  size_t next_id = 0;
  number_operator_tree(*fixture.hash_join, next_id);
  return fixture;
}

/// @brief A pipeline whose is_pipeline_finished() is set by the test (thread-safe).
class finishable_mock_pipeline : public sirius::pipeline::sirius_pipeline {
 public:
  explicit finishable_mock_pipeline(const sirius::pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx)
  {
  }

  void set_finished(bool finished) { _finished.store(finished); }

  bool is_pipeline_finished() const override { return _finished.load(); }

 private:
  std::atomic<bool> _finished{false};
};

//===----------------------------------------------------------------------===//
// Small batch helpers
//===----------------------------------------------------------------------===//

/// @brief Single INT32 column batch holding `rows` consecutive values starting at `start`.
inline std::shared_ptr<cucascade::data_batch> make_int32_batch(
  cucascade::memory::memory_space& space, std::size_t rows, int32_t start)
{
  std::vector<int32_t> values(rows);
  std::iota(values.begin(), values.end(), start);
  return make_numeric_batch<int32_t>(space, values, cudf::type_id::INT32);
}

/// @brief In-memory size of a batch's current representation.
inline uint64_t batch_bytes(const std::shared_ptr<cucascade::data_batch>& batch)
{
  return static_cast<uint64_t>(batch->to_read_only().get_data()->get_size_in_bytes());
}

// INT32 batch row counts for size-threshold tests: a small batch, a batch whose size is the
// target (see target_batch_bytes), and one above it.
constexpr std::size_t small_batch_rows  = 100;
constexpr std::size_t target_batch_rows = 1000;
constexpr std::size_t big_batch_rows    = 2000;

/// @brief Size in bytes of a target_batch_rows INT32 batch in `space`.
inline uint64_t target_batch_bytes(cucascade::memory::memory_space& space)
{
  return batch_bytes(make_int32_batch(space, target_batch_rows, 0));
}

/// @brief The batches of an operator's pipelineable input/output (throws on another data kind).
inline const std::vector<std::shared_ptr<cucascade::data_batch>>& out_batches(
  const sirius::op::operator_data& data)
{
  return dynamic_cast<const sirius::op::pipelineable_operator_data&>(data).get_data_batches();
}

//===----------------------------------------------------------------------===//
// Sibling build/probe PARTITION fixture
//===----------------------------------------------------------------------===//

/// A CONCAT target far above every batch used in the tests, so nothing is "sized" and only the
/// bound under test limits a group.
constexpr uint64_t pc_large_target = uint64_t{1} << 30;

using pc_pipeline_ptr = duckdb::shared_ptr<sirius::pipeline::sirius_pipeline>;
// Qualified: the legacy duckdb::MemoryBarrierType would be ambiguous under `using namespace
// duckdb`.
using pc_barrier = sirius::op::MemoryBarrierType;

/// @brief Attach an input port with `repo` (not owned) to `op`.
inline void pc_attach_port(sirius::op::sirius_physical_operator& op,
                           std::string_view port_id,
                           cucascade::shared_data_repository& repo,
                           pc_barrier type     = pc_barrier::FULL,
                           pc_pipeline_ptr src = nullptr)
{
  auto port           = std::make_unique<sirius::op::sirius_physical_operator::port>();
  port->type          = type;
  port->repo          = &repo;
  port->src_pipeline  = std::move(src);
  port->dest_pipeline = nullptr;
  op.add_port(port_id, std::move(port));
}

/// @brief A PARTITION whose COALESCE group row bound is `row_limit` instead of
/// max_coalesce_group_rows, so the row bound is reachable with small batches.
class pc_row_limited_partition : public sirius::op::sirius_physical_partition {
 public:
  template <typename... Args>
  explicit pc_row_limited_partition(uint64_t row_limit, Args&&... args)
    : sirius_physical_partition(std::forward<Args>(args)...), _row_limit(row_limit)
  {
  }

 protected:
  [[nodiscard]] uint64_t coalesce_group_row_limit() const noexcept override { return _row_limit; }

 private:
  uint64_t _row_limit;
};

struct pc_pair_options {
  duckdb::JoinType join_type    = duckdb::JoinType::INNER;
  bool enable_coalesce          = true;
  uint64_t concat_target_bytes  = pc_large_target;
  uint64_t hash_partition_bytes = sirius::config::DEFAULT_HASH_PARTITION_BYTES;
  pc_barrier probe_port_type    = pc_barrier::FULL;
  bool probe_pipeline           = false;
  bool probe_pipeline_finished  = false;
  /// When false, neither partition is followed by a CONCAT (no next_port_after_sink).
  bool with_concats = true;
  /// When set, the probe is a pc_row_limited_partition with this COALESCE row bound.
  std::optional<uint64_t> probe_row_limit;
};

/**
 * @brief Sibling-linked build/probe PARTITIONs of one hash join, each followed by its own CONCAT
 * (unless `with_concats` is false), with "default" input repos on both partitions and the join's
 * "build"/"default" repos. The probe side drives the partition count: a probe-side sizing input
 * takes the plain natural count (no broadcast / BUILD_PROBE), so a small hash_partition_bytes
 * reliably yields n >= 2 on one GPU. Heap-allocate it: the operators keep pointers into it.
 */
struct pc_partition_pair {
  int_hash_join_fixture fixture;
  std::unique_ptr<sirius::op::sirius_physical_concat> build_concat;
  std::unique_ptr<sirius::op::sirius_physical_concat> probe_concat;
  std::unique_ptr<sirius::op::sirius_physical_partition> build;
  std::unique_ptr<sirius::op::sirius_physical_partition> probe;
  std::unique_ptr<cucascade::shared_data_repository> build_repo;
  std::unique_ptr<cucascade::shared_data_repository> probe_repo;
  std::unique_ptr<cucascade::shared_data_repository> join_build_repo;
  std::unique_ptr<cucascade::shared_data_repository> join_default_repo;
  duckdb::shared_ptr<finishable_mock_pipeline> pipeline;
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> producer;
  sirius::pipeline::sirius_pipeline_build_state build_state;

  explicit pc_partition_pair(const pc_pair_options& opts)
  {
    using sirius::op::sirius_physical_concat;
    using sirius::op::sirius_physical_partition;
    fixture = make_int_equi_hash_join(
      opts.join_type, {duckdb::LogicalType::INTEGER}, opts.hash_partition_bytes);
    build = std::make_unique<sirius_physical_partition>(
      int32_types(), 1000, fixture.hash_join.get(), true, nullptr, opts.enable_coalesce);
    if (opts.probe_row_limit.has_value()) {
      probe = std::make_unique<pc_row_limited_partition>(*opts.probe_row_limit,
                                                         int32_types(),
                                                         std::size_t{1000},
                                                         fixture.hash_join.get(),
                                                         false,
                                                         nullptr,
                                                         opts.enable_coalesce);
    } else {
      probe = std::make_unique<sirius_physical_partition>(
        int32_types(), 1000, fixture.hash_join.get(), false, nullptr, opts.enable_coalesce);
    }
    // These hang off the join by pointer, not as children: number them past the join tree's ids.
    size_t next_id = 100;
    if (opts.with_concats) {
      build_concat = std::make_unique<sirius_physical_concat>(
        int32_types(), 1000, fixture.hash_join.get(), true, opts.concat_target_bytes);
      probe_concat = std::make_unique<sirius_physical_concat>(
        int32_types(), 1000, fixture.hash_join.get(), false, opts.concat_target_bytes);
      number_operator_tree(*build_concat, next_id);
      number_operator_tree(*probe_concat, next_id);
    }
    number_operator_tree(*build, next_id);
    number_operator_tree(*probe, next_id);

    build->set_sibling_partition_op(probe.get());
    probe->set_sibling_partition_op(build.get());
    build->set_drives_partition_count(false);
    probe->set_drives_partition_count(true);
    if (opts.with_concats) {
      build->add_next_port_after_sink({build_concat.get(), "input"});
      probe->add_next_port_after_sink({probe_concat.get(), "input"});
    }

    build_repo        = std::make_unique<cucascade::shared_data_repository>();
    probe_repo        = std::make_unique<cucascade::shared_data_repository>();
    join_build_repo   = std::make_unique<cucascade::shared_data_repository>();
    join_default_repo = std::make_unique<cucascade::shared_data_repository>();

    pc_pipeline_ptr src;
    if (opts.probe_pipeline) {
      const sirius::pipeline::pipeline_build_context build_ctx{nullptr, true};
      pipeline = duckdb::make_shared_ptr<finishable_mock_pipeline>(build_ctx);
      pipeline->set_finished(opts.probe_pipeline_finished);
      producer = make_int32_projection();
      build_state.add_pipeline_operator(*pipeline, *producer);
      src = pipeline;
    }
    pc_attach_port(*build, "default", *build_repo);
    pc_attach_port(*probe, "default", *probe_repo, opts.probe_port_type, src);
    pc_attach_port(*fixture.hash_join, "build", *join_build_repo);
    pc_attach_port(*fixture.hash_join, "default", *join_default_repo);
  }

  pc_partition_pair(const pc_partition_pair&)            = delete;
  pc_partition_pair& operator=(const pc_partition_pair&) = delete;
};

}  // namespace sirius::test::operator_utils
