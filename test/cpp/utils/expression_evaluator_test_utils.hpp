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

/**
 * @file expression_evaluator_test_utils.hpp
 * @brief Set-up, input builders, and result comparison shared by the `sirius::expression_evaluator`
 * test suites.
 *
 * The AST node builders and the device-to-host copy helpers these build on live in
 * `expression_evaluator/ast_test_support.hpp`.
 */

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <expression/ast/constant.hpp>
#include <expression/ast/node.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/ast_test_support.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/logical_type.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <utils/utils.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace sirius::expr_test {

using cucascade::data_batch;
using cucascade::gpu_table_representation;
using cucascade::memory::memory_space;
using cucascade::memory::reservation_manager_configurator;
using cucascade::memory::Tier;
using memory_mgr = ::sirius::memory::sirius_memory_reservation_manager;

inline std::unique_ptr<memory_mgr> initialize_memory_manager()
{
  ::sirius::converter_registry::reset_for_testing();
  reservation_manager_configurator builder;
  auto constexpr gpu_capacity  = 256ull << 20;  // 256MB
  auto constexpr host_capacity = 512ull << 20;  // 512MB
  auto constexpr limit_ratio   = 0.75;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(gpu_capacity)
    .set_reservation_fraction_per_gpu(limit_ratio)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(limit_ratio);
  auto configs = builder.build();
  auto manager = std::make_unique<memory_mgr>(std::move(configs));
  ::sirius::converter_registry::initialize();
  return manager;
}

inline memory_space* get_default_gpu_space()
{
  static auto manager = initialize_memory_manager();
  return const_cast<memory_space*>(manager->get_memory_space(Tier::GPU, 0));
}

inline rmm::device_async_resource_ref get_resource_ref(memory_space& space)
{
  return space.get_default_allocator();
}

inline std::shared_ptr<data_batch> make_input_batch(
  memory_space& space,
  const std::vector<cudf::data_type>& column_types,
  const std::vector<std::optional<std::pair<int, int>>>& ranges)
{
  auto mr    = get_resource_ref(space);
  auto table = ::sirius::create_cudf_table_with_random_data(
    128, column_types, ranges, cudf::get_default_stream(), mr);
  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_int32_batch_with_nulls(memory_space& space,
                                                               const std::vector<int32_t>& values,
                                                               const std::vector<bool>& valids)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto null_mask = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mask_ptr = reinterpret_cast<cudf::bitmask_type*>(null_mask.data());

  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < size; ++i) {
    if (!valids[i]) {
      cudf::set_null_mask(mask_ptr, i, i + 1, false, stream);
      ++null_count;
    }
  }

  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, size, std::move(null_mask), null_count, stream, mr);
  cudaMemcpy(col->mutable_view().data<int32_t>(),
             values.data(),
             sizeof(int32_t) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_two_int32_batch_with_nulls(
  memory_space& space,
  const std::vector<int32_t>& values_a,
  const std::vector<bool>& valids_a,
  const std::vector<int32_t>& values_b,
  const std::vector<bool>& valids_b)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values_a.size());

  auto make_col = [&](const std::vector<int32_t>& values, const std::vector<bool>& valids) {
    auto null_mask = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
    auto* mask_ptr = reinterpret_cast<cudf::bitmask_type*>(null_mask.data());
    cudf::size_type null_count = 0;
    for (cudf::size_type i = 0; i < size; ++i) {
      if (!valids[i]) {
        cudf::set_null_mask(mask_ptr, i, i + 1, false, stream);
        ++null_count;
      }
    }
    auto col = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, size, std::move(null_mask), null_count, stream, mr);
    cudaMemcpy(col->mutable_view().data<int32_t>(),
               values.data(),
               sizeof(int32_t) * values.size(),
               cudaMemcpyHostToDevice);
    return col;
  };

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_col(values_a, valids_a));
  cols.push_back(make_col(values_b, valids_b));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_decimal64_batch(memory_space& space,
                                                        int8_t scale,
                                                        const std::vector<int64_t>& values)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -scale},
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
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_decimal64_two_col_batch(
  memory_space& space,
  int8_t scale,
  const std::vector<int64_t>& values_a,
  const std::vector<int64_t>& values_b)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values_a.size());

  auto make_col = [&](const std::vector<int64_t>& values) {
    auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -scale},
                                             size,
                                             cudf::mask_state::UNALLOCATED,
                                             stream,
                                             mr);
    cudaMemcpy(col->mutable_view().data<int64_t>(),
               values.data(),
               sizeof(int64_t) * values.size(),
               cudaMemcpyHostToDevice);
    return col;
  };

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_col(values_a));
  cols.push_back(make_col(values_b));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_decimal32_batch(memory_space& space,
                                                        int8_t scale,
                                                        const std::vector<int32_t>& values)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL32, -scale},
                                           size,
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  cudaMemcpy(col->mutable_view().data<int32_t>(),
             values.data(),
             sizeof(int32_t) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

inline std::shared_ptr<data_batch> make_decimal128_batch(memory_space& space,
                                                         int8_t scale,
                                                         const std::vector<__int128_t>& values)
{
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());

  auto col = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL128, -scale},
                                           size,
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  cudaMemcpy(col->mutable_view().data<__int128_t>(),
             values.data(),
             sizeof(__int128_t) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

// A column of type `carrier` holding `values`. make_input_batch's generator stops at
// INT32, INT64, and STRING; the narrow-domain paths need carriers strictly narrower than the
// reference's declared type, and a reference pair needs two of them side by side.
template <typename T>
std::unique_ptr<cudf::column> make_carrier_column(memory_space& space,
                                                  cudf::data_type carrier,
                                                  const std::vector<T>& values)
{
  auto stream = cudf::get_default_stream();
  auto col    = cudf::make_numeric_column(carrier,
                                       static_cast<cudf::size_type>(values.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       get_resource_ref(space));
  cudaMemcpy(col->mutable_view().data<T>(),
             values.data(),
             sizeof(T) * values.size(),
             cudaMemcpyHostToDevice);
  return col;
}

inline std::shared_ptr<data_batch> make_batch_from_columns(
  memory_space& space, std::vector<std::unique_ptr<cudf::column>> columns)
{
  auto table = std::make_unique<cudf::table>(std::move(columns));
  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  return data_batch::make(::sirius::get_next_batch_id(), std::move(gpu_repr));
}

using exp_executor      = ::sirius::expression_evaluator;
using exp_strategy_enum = ::sirius::expression_evaluator_strategy;
auto constexpr MAT      = exp_strategy_enum::MATERIALIZE;

inline sirius::expression_query_policy const nvrtc_policy{exp_strategy_enum::NVRTC_JIT};
inline sirius::expression_query_policy const materialize_policy{exp_strategy_enum::MATERIALIZE};

// Convenience: pack a single node into the projection driver's vector.
inline std::vector<std::unique_ptr<ast_node>> one(std::unique_ptr<ast_node> n)
{
  std::vector<std::unique_ptr<ast_node>> v;
  v.push_back(std::move(n));
  return v;
}

// DATE literals. The shared builders in ast_test_support.hpp stop at the literal kinds its GPU
// suites materialize.
inline sirius::ast::constant date_literal(int32_t days)
{
  return sirius::ast::constant{sirius::value{sirius::date_value{days}},
                               logical_type::make(type_id::DATE)};
}

inline std::unique_ptr<ast_node> make_date_const(int32_t days)
{
  return std::make_unique<ast_node>(date_literal(days));
}

// Build a single-column INT32 input batch [0..127] and return its table view.
struct int32_batch {
  std::shared_ptr<data_batch> batch;
  cudf::table_view view;
};

inline int32_batch make_int32_input(memory_space& space)
{
  auto batch =
    make_input_batch(space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});
  auto ro       = batch->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  return {batch, in_repr.get_table_view()};
}

inline std::unique_ptr<cudf::table> run_native_ast(memory_space& space,
                                                   sirius::ast::node const* expr_ptr,
                                                   cudf::table_view tv,
                                                   exp_strategy_enum strategy = MAT)
{
  exp_executor executor(expr_ptr,
                        get_resource_ref(space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{strategy});
  return executor.evaluate(tv);
}

// A fixed-width column of @p type whose rows are @p rows; std::nullopt is a NULL row whose payload
// is @p null_payload, so a test can hide a value the evaluator must ignore beneath a NULL.
template <typename Rep>
std::unique_ptr<cudf::column> make_nullable_rep_column(memory_space& space,
                                                       cudf::data_type type,
                                                       std::vector<std::optional<Rep>> const& rows,
                                                       Rep null_payload)
{
  auto stream = cudf::get_default_stream();
  auto col    = cudf::make_fixed_width_column(type,
                                           static_cast<cudf::size_type>(rows.size()),
                                           cudf::mask_state::ALL_VALID,
                                           stream,
                                           get_resource_ref(space));
  std::vector<Rep> payload;
  cudf::size_type null_count = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    payload.push_back(rows[i].value_or(null_payload));
    if (!rows[i]) {
      auto const row = static_cast<cudf::size_type>(i);
      cudf::set_null_mask(col->mutable_view().null_mask(), row, row + 1, false, stream);
      ++null_count;
    }
  }
  col->set_null_count(null_count);
  REQUIRE(cudaMemcpy(col->mutable_view().head<Rep>(),
                     payload.data(),
                     payload.size() * sizeof(Rep),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return col;
}

// Compares validity and, for valid rows, the payload bytes (fixed width), the text (strings) or
// each child column (structs).
inline void expect_columns_equal(cudf::column_view const& actual, cudf::column_view const& expected)
{
  REQUIRE(actual.type() == expected.type());
  REQUIRE(actual.size() == expected.size());
  CHECK(actual.null_count() == expected.null_count());
  auto const av = copy_valids_to_host(actual);
  auto const ev = copy_valids_to_host(expected);
  REQUIRE(av == ev);
  if (actual.type().id() == cudf::type_id::STRUCT) {
    REQUIRE(actual.num_children() == expected.num_children());
    for (cudf::size_type child = 0; child < actual.num_children(); ++child) {
      CAPTURE(child);
      expect_columns_equal(actual.child(child), expected.child(child));
    }
    return;
  }
  if (actual.type().id() == cudf::type_id::STRING) {
    auto const as = copy_string_column_to_host(actual);
    auto const es = copy_string_column_to_host(expected);
    for (std::size_t r = 0; r < as.size(); ++r) {
      if (av[r]) { CHECK(as[r] == es[r]); }
    }
    return;
  }
  auto const width = cudf::size_of(actual.type());
  auto const bytes = [&](cudf::column_view const& col) {
    std::vector<std::uint8_t> host(static_cast<std::size_t>(col.size()) * width);
    if (!host.empty()) {
      REQUIRE(cudaMemcpy(host.data(),
                         static_cast<std::uint8_t const*>(col.head()) +
                           static_cast<std::size_t>(col.offset()) * width,
                         host.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    return host;
  };
  auto const ab          = bytes(actual);
  auto const eb          = bytes(expected);
  std::size_t mismatches = 0;
  for (std::size_t r = 0; r < av.size(); ++r) {
    if (!av[r]) { continue; }
    if (!std::equal(ab.begin() + r * width, ab.begin() + (r + 1) * width, eb.begin() + r * width)) {
      ++mismatches;
    }
  }
  CHECK(mismatches == 0);
}

inline void expect_tables_equal(cudf::table_view const& actual, cudf::table_view const& expected)
{
  REQUIRE(actual.num_columns() == expected.num_columns());
  REQUIRE(actual.num_rows() == expected.num_rows());
  for (cudf::size_type c = 0; c < actual.num_columns(); ++c) {
    CAPTURE(c);
    expect_columns_equal(actual.column(c), expected.column(c));
  }
}

}  // namespace sirius::expr_test
