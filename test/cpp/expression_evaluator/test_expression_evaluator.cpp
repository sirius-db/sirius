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

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/utils.hpp>

// sirius
#include "cudf/compute_column_compat.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <expression/ast/between.hpp>
#include <expression/ast/case_expr.hpp>
#include <expression/ast/cast.hpp>
#include <expression/ast/coalesce.hpp>
#include <expression/ast/comparison.hpp>
#include <expression/ast/conjunction.hpp>
#include <expression/ast/constant.hpp>
#include <expression/ast/constant_range.hpp>
#include <expression/ast/function_call.hpp>
#include <expression/ast/in_list.hpp>
#include <expression/ast/node.hpp>
#include <expression/ast/unary_op.hpp>
#include <expression/function_id.hpp>
#include <expression/join_condition.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/logical_type.hpp>
#include <helper/numeric_narrowing.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime_api.h>

// standard library
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::expr_test;
using memory_mgr = ::sirius::memory::sirius_memory_reservation_manager;

namespace {

std::unique_ptr<memory_mgr> initialize_memory_manager()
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

memory_space* get_default_gpu_space()
{
  static auto manager = initialize_memory_manager();
  return const_cast<memory_space*>(manager->get_memory_space(Tier::GPU, 0));
}

rmm::device_async_resource_ref get_resource_ref(memory_space& space)
{
  return space.get_default_allocator();
}

std::shared_ptr<data_batch> make_input_batch(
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

std::shared_ptr<data_batch> make_int32_batch_with_nulls(memory_space& space,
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

std::shared_ptr<data_batch> make_two_int32_batch_with_nulls(memory_space& space,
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

std::shared_ptr<data_batch> make_decimal64_batch(memory_space& space,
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

std::shared_ptr<data_batch> make_decimal64_two_col_batch(memory_space& space,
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

std::shared_ptr<data_batch> make_decimal32_batch(memory_space& space,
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

std::shared_ptr<data_batch> make_decimal128_batch(memory_space& space,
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

std::shared_ptr<data_batch> make_batch_from_columns(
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

// Strategy tag types for TEMPLATE_TEST_CASE: each test instantiates against all three strategies
// so MATERIALIZE, AST_INTERPRET, and AST_JIT all get coverage from the same assertions.
struct mat_strategy {
  static constexpr auto value = exp_strategy_enum::MATERIALIZE;
};
struct ast_interpret_strategy {
  static constexpr auto value = exp_strategy_enum::AST_INTERPRET;
};
struct ast_jit_strategy {
  static constexpr auto value = exp_strategy_enum::AST_JIT;
};

// Native sirius::ast::node construction helpers (make_ref / make_int_const / ...)
// and GPU->host copy helpers live in ast_test_support.hpp, shared across the
// expression_evaluator test suites.

using sirius::logical_type;
using sirius::type_id;

// Shorthand: build executor, run evaluate(), return output table view and input table view.
struct exec_result {
  std::shared_ptr<data_batch> input;
  std::shared_ptr<data_batch> output;
  cudf::table_view input_view;
  cudf::table_view output_view;
};

exec_result run_execute(memory_space& space,
                        std::shared_ptr<data_batch> const& input_batch,
                        std::vector<std::unique_ptr<ast_node>> nodes,
                        exp_strategy_enum strategy = MAT)
{
  duckdb::vector<std::unique_ptr<ast_node>> ast_nodes;
  for (auto& n : nodes) {
    ast_nodes.push_back(std::move(n));
  }
  exp_executor executor(ast_nodes,
                        get_resource_ref(space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{strategy});
  auto input_ro     = input_batch->to_read_only();
  auto& in_repr     = input_ro.get_data()->cast<gpu_table_representation>();
  auto output_table = executor.evaluate(in_repr.get_table_view());
  REQUIRE(output_table != nullptr);
  auto output_batch = sirius::make_data_batch(std::move(output_table),
                                              *input_ro.get_memory_space(),
                                              cudf::get_default_stream(),
                                              sirius::telemetry::batch_telemetry_info{});
  auto output_ro    = output_batch->to_read_only();
  auto& out_repr    = output_ro.get_data()->cast<gpu_table_representation>();
  return {input_batch, output_batch, in_repr.get_table_view(), out_repr.get_table_view()};
}

exec_result run_select(memory_space& space,
                       std::shared_ptr<data_batch> const& input_batch,
                       std::unique_ptr<ast_node> node,
                       exp_strategy_enum strategy = MAT,
                       bool like_swar_fastpath    = true)
{
  exp_executor executor(*node,
                        get_resource_ref(space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{strategy},
                        2,
                        like_swar_fastpath);
  auto input_ro     = input_batch->to_read_only();
  auto& in_repr     = input_ro.get_data()->cast<gpu_table_representation>();
  auto output_table = executor.select(in_repr.get_table_view());
  REQUIRE(output_table != nullptr);
  auto output_batch = sirius::make_data_batch(std::move(output_table),
                                              *input_ro.get_memory_space(),
                                              cudf::get_default_stream(),
                                              sirius::telemetry::batch_telemetry_info{});
  auto output_ro    = output_batch->to_read_only();
  auto& out_repr    = output_ro.get_data()->cast<gpu_table_representation>();
  return {input_batch, output_batch, in_repr.get_table_view(), out_repr.get_table_view()};
}

// Convenience: pack a single node into the projection driver's vector.
std::vector<std::unique_ptr<ast_node>> one(std::unique_ptr<ast_node> n)
{
  std::vector<std::unique_ptr<ast_node>> v;
  v.push_back(std::move(n));
  return v;
}

// DATE literals. The shared builders in ast_test_support.hpp stop at the literal kinds its GPU
// suites materialize; only the narrow-domain eligibility tests below need a date.
sirius::ast::constant date_literal(int32_t days)
{
  return sirius::ast::constant{sirius::value{sirius::date_value{days}},
                               logical_type::make(type_id::DATE)};
}

std::unique_ptr<ast_node> make_date_const(int32_t days)
{
  return std::make_unique<ast_node>(date_literal(days));
}
}  // namespace

TEST_CASE("restored numeric references are memoized per evaluate call",
          "[expression_evaluator][compressed_materialization]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Both constants sit outside the INT32 carrier so the narrow-domain comparison path declines
  // and both comparisons consume the restored (INT64) reference — exercising the memo.
  constexpr int64_t below_int32 = -5'000'000'000;
  constexpr int64_t above_int32 = 5'000'000'000;
  auto const bigint_type        = logical_type::make(type_id::BIGINT);
  std::vector<std::unique_ptr<ast_node>> comparisons;
  comparisons.push_back(make_cmp(
    sirius::comparison_type::gt, make_ref_typed(0, bigint_type), make_bigint_const(below_int32)));
  comparisons.push_back(make_cmp(
    sirius::comparison_type::lt, make_ref_typed(0, bigint_type), make_bigint_const(above_int32)));
  auto predicate = make_conj(sirius::ast::conjunction::kind::op_and, std::move(comparisons));

  // Deliberately use the active default strategy: the cache must work whether the configured
  // executor is materializing operators or building a cuDF AST.
  exp_executor executor(*predicate, get_resource_ref(*space));

  auto evaluate_and_check = [&](std::pair<int, int> range) {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::INT32}}, {std::optional<std::pair<int, int>>{range}});
    auto input_ro   = input->to_read_only();
    auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    auto output = executor.evaluate(input_view);
    REQUIRE(output != nullptr);
    REQUIRE(output->num_columns() == 1);
    REQUIRE(executor.restored_reference_cast_count_for_testing() == 1);
    REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 0);

    auto const input_values  = copy_column_to_host<int32_t>(input_view.column(0));
    auto const output_values = copy_bool_column_to_host(output->view().column(0));
    REQUIRE(output_values.size() == input_values.size());
    for (std::size_t i = 0; i < input_values.size(); ++i) {
      auto const value = static_cast<int64_t>(input_values[i]);
      REQUIRE(output_values[i] == ((value > below_int32 && value < above_int32) ? 1U : 0U));
    }
  };

  evaluate_and_check({-10, 30});
  // A second input must trigger one fresh restoration, not reuse a view into the first input.
  evaluate_and_check({10, 50});
}

TEST_CASE("narrow-domain comparisons evaluate on the narrowed carrier without restoration",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const bigint_type = logical_type::make(type_id::BIGINT);
  std::vector<std::unique_ptr<ast_node>> comparisons;
  comparisons.push_back(
    make_cmp(sirius::comparison_type::gt, make_ref_typed(0, bigint_type), make_bigint_const(5)));
  comparisons.push_back(
    make_cmp(sirius::comparison_type::lt, make_ref_typed(0, bigint_type), make_bigint_const(20)));
  auto predicate = make_conj(sirius::ast::conjunction::kind::op_and, std::move(comparisons));

  exp_executor executor(*predicate, get_resource_ref(*space));

  auto evaluate_and_check = [&](std::pair<int, int> range) {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::INT32}}, {std::optional<std::pair<int, int>>{range}});
    auto input_ro   = input->to_read_only();
    auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    auto output = executor.evaluate(input_view);
    REQUIRE(output != nullptr);
    REQUIRE(output->num_columns() == 1);
    // Both constants fit the INT32 carrier: no restoration cast, both comparisons narrow.
    REQUIRE(executor.restored_reference_cast_count_for_testing() == 0);
    REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 2);

    auto const input_values  = copy_column_to_host<int32_t>(input_view.column(0));
    auto const output_values = copy_bool_column_to_host(output->view().column(0));
    REQUIRE(output_values.size() == input_values.size());
    for (std::size_t i = 0; i < input_values.size(); ++i) {
      auto const value = static_cast<int64_t>(input_values[i]);
      REQUIRE(output_values[i] == ((value > 5 && value < 20) ? 1U : 0U));
    }
  };

  evaluate_and_check({-10, 30});
  evaluate_and_check({10, 50});
}

TEST_CASE("narrow-domain comparison engages on the MATERIALIZE binary-op path",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // A lone comparison lowers to one cuDF AST op, below the default min_ast_size of two, so the
  // executor takes the binary-op path even under an AST strategy.
  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto predicate =
    make_cmp(sirius::comparison_type::lt, make_ref_typed(0, bigint_type), make_bigint_const(15));

  exp_executor executor(*predicate, get_resource_ref(*space));

  auto input      = make_input_batch(*space,
                                     {cudf::data_type{cudf::type_id::INT32}},
                                     {std::optional<std::pair<int, int>>{{-10, 30}}});
  auto input_ro   = input->to_read_only();
  auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto output = executor.evaluate(input_view);
  REQUIRE(output != nullptr);
  REQUIRE(executor.restored_reference_cast_count_for_testing() == 0);
  REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 1);

  auto const input_values  = copy_column_to_host<int32_t>(input_view.column(0));
  auto const output_values = copy_bool_column_to_host(output->view().column(0));
  for (std::size_t i = 0; i < input_values.size(); ++i) {
    REQUIRE(output_values[i] == ((static_cast<int64_t>(input_values[i]) < 15) ? 1U : 0U));
  }
}

TEST_CASE("narrow-domain comparison falls back when the constant does not fit the carrier",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // INT16 carrier, BIGINT declared type, constant beyond int16 range: restore path required.
  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto predicate         = make_cmp(
    sirius::comparison_type::lt, make_ref_typed(0, bigint_type), make_bigint_const(100'000));

  exp_executor executor(*predicate, get_resource_ref(*space));

  std::vector<int16_t> const values{-100, -1, 0, 1, 100, 32'000};
  auto mr  = get_resource_ref(*space);
  auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT16},
                                       static_cast<cudf::size_type>(values.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       cudf::get_default_stream(),
                                       mr);
  cudaMemcpy(col->mutable_view().data<int16_t>(),
             values.data(),
             sizeof(int16_t) * values.size(),
             cudaMemcpyHostToDevice);
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(col));
  auto table    = std::make_unique<cudf::table>(std::move(cols));
  auto gpu_repr = std::make_unique<gpu_table_representation>(
    std::move(table), *space, cudf::get_default_stream());
  auto input      = data_batch::make(::sirius::get_next_batch_id(), std::move(gpu_repr));
  auto input_ro   = input->to_read_only();
  auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto output = executor.evaluate(input_view);
  REQUIRE(output != nullptr);
  REQUIRE(executor.restored_reference_cast_count_for_testing() == 1);
  REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 0);

  auto const output_values = copy_bool_column_to_host(output->view().column(0));
  for (auto const value : output_values) {
    REQUIRE(value == 1U);  // every int16 value is < 100'000
  }
}

TEST_CASE("narrow-domain DECIMAL comparison requires a matching scale",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const decimal_type = logical_type::make_decimal(15, 2);
  std::vector<int32_t> const raw{100, 2399, 2400, 2401, 90'000};

  auto evaluate_with_constant = [&](std::unique_ptr<ast_node> constant) {
    auto predicate =
      make_cmp(sirius::comparison_type::lt, make_ref_typed(0, decimal_type), std::move(constant));
    exp_executor executor(*predicate, get_resource_ref(*space));
    auto input      = make_decimal32_batch(*space, /*scale=*/2, raw);
    auto input_ro   = input->to_read_only();
    auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();
    auto output     = executor.evaluate(input_view);
    REQUIRE(output != nullptr);
    return std::pair{executor.restored_reference_cast_count_for_testing(),
                     executor.narrow_domain_comparison_count_for_testing()};
  };

  // Same scale, unscaled value fits the DECIMAL32 carrier: narrow path, no restoration.
  {
    auto const [restored, narrow] = evaluate_with_constant(make_dec64_const(2400, 15, 2));
    REQUIRE(restored == 0);
    REQUIRE(narrow == 1);
  }
  // Different scale: numerically comparable only after restoration — narrow path must decline.
  {
    auto const [restored, narrow] = evaluate_with_constant(make_dec64_const(24000, 15, 3));
    REQUIRE(restored == 1);
    REQUIRE(narrow == 0);
  }
}

TEST_CASE("narrow-domain DECIMAL comparison matches restored results",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const decimal_type = logical_type::make_decimal(15, 2);
  std::vector<int32_t> const raw{100, 2399, 2400, 2401, 90'000};

  auto predicate = make_cmp(
    sirius::comparison_type::lt, make_ref_typed(0, decimal_type), make_dec64_const(2400, 15, 2));
  exp_executor executor(*predicate, get_resource_ref(*space));

  auto input      = make_decimal32_batch(*space, /*scale=*/2, raw);
  auto input_ro   = input->to_read_only();
  auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();
  auto output     = executor.evaluate(input_view);
  REQUIRE(output != nullptr);
  REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 1);

  auto const output_values = copy_bool_column_to_host(output->view().column(0));
  REQUIRE(output_values.size() == raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    REQUIRE(output_values[i] == ((raw[i] < 2400) ? 1U : 0U));
  }
}

TEST_CASE("narrow-domain BETWEEN evaluates on the narrowed carrier",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto predicate = std::make_unique<ast_node>(sirius::ast::between{make_ref_typed(0, bigint_type),
                                                                   make_bigint_const(5),
                                                                   make_bigint_const(20),
                                                                   /*lower_inclusive=*/true,
                                                                   /*upper_inclusive=*/false});

  exp_executor executor(*predicate, get_resource_ref(*space));

  auto input      = make_input_batch(*space,
                                     {cudf::data_type{cudf::type_id::INT32}},
                                     {std::optional<std::pair<int, int>>{{-10, 30}}});
  auto input_ro   = input->to_read_only();
  auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto output = executor.evaluate(input_view);
  REQUIRE(output != nullptr);
  REQUIRE(executor.restored_reference_cast_count_for_testing() == 0);
  REQUIRE(executor.narrow_domain_comparison_count_for_testing() == 1);

  auto const input_values  = copy_column_to_host<int32_t>(input_view.column(0));
  auto const output_values = copy_bool_column_to_host(output->view().column(0));
  for (std::size_t i = 0; i < input_values.size(); ++i) {
    auto const value = static_cast<int64_t>(input_values[i]);
    REQUIRE(output_values[i] == ((value >= 5 && value < 20) ? 1U : 0U));
  }
}

TEST_CASE("narrow-domain reference pairs evaluate on their shared carrier",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto const date_type   = logical_type::make(type_id::DATE);
  auto const int8        = cudf::data_type{cudf::type_id::INT8};
  auto const int16       = cudf::data_type{cudf::type_id::INT16};

  // Epoch days spanning 1969-12-02 to 1998-12-31, so the same two columns serve the DATE sections.
  std::vector<int16_t> const left_values{-30, 0, 209, 8035, 10'591, 10'591};
  std::vector<int16_t> const right_values{-30, 5, 208, 10'591, 8035, 10'591};

  struct evaluation {
    std::size_t restored_casts;
    std::size_t narrow_comparisons;
    std::vector<uint8_t> values;
    std::vector<bool> valids;
  };

  auto evaluate_predicate = [&](std::vector<std::unique_ptr<cudf::column>> columns,
                                std::unique_ptr<ast_node> predicate) {
    exp_executor executor(*predicate, get_resource_ref(*space));
    auto input      = make_batch_from_columns(*space, std::move(columns));
    auto input_ro   = input->to_read_only();
    auto input_view = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();
    auto output     = executor.evaluate(input_view);
    REQUIRE(output != nullptr);
    REQUIRE(output->num_columns() == 1);
    return evaluation{executor.restored_reference_cast_count_for_testing(),
                      executor.narrow_domain_comparison_count_for_testing(),
                      copy_bool_column_to_host(output->view().column(0)),
                      copy_valids_to_host(output->view().column(0))};
  };

  // Two INT16 carriers holding `left_values` and `right_values`.
  auto narrow_pair_columns = [&] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_carrier_column(*space, int16, left_values));
    columns.push_back(make_carrier_column(*space, int16, right_values));
    return columns;
  };

  auto require_less_than = [&](evaluation const& result) {
    REQUIRE(result.values.size() == left_values.size());
    for (std::size_t i = 0; i < left_values.size(); ++i) {
      REQUIRE(result.valids[i]);
      REQUIRE(result.values[i] == ((left_values[i] < right_values[i]) ? 1U : 0U));
    }
  };

  SECTION("two BIGINT references on one carrier compare narrow, neither side restored")
  {
    auto const result = evaluate_predicate(narrow_pair_columns(),
                                           make_cmp(sirius::comparison_type::lt,
                                                    make_ref_typed(0, bigint_type),
                                                    make_ref_typed(1, bigint_type)));
    REQUIRE(result.narrow_comparisons == 1);
    REQUIRE(result.restored_casts == 0);
    require_less_than(result);
  }

  SECTION("two BIGINT references on different carriers restore both sides")
  {
    // The positive case's twin: only the left carrier changes, and the pair stops engaging because
    // the evaluator will not widen the narrower side to meet the other.
    std::vector<int8_t> const left_int8{-30, 0, 100, 120, -128, 127};
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_carrier_column(*space, int8, left_int8));
    columns.push_back(make_carrier_column(*space, int16, right_values));

    auto const result = evaluate_predicate(std::move(columns),
                                           make_cmp(sirius::comparison_type::lt,
                                                    make_ref_typed(0, bigint_type),
                                                    make_ref_typed(1, bigint_type)));
    REQUIRE(result.narrow_comparisons == 0);
    REQUIRE(result.restored_casts == 2);
    for (std::size_t i = 0; i < left_int8.size(); ++i) {
      REQUIRE(result.values[i] == ((left_int8[i] < right_values[i]) ? 1U : 0U));
    }
  }

  SECTION("two DATE references on one carrier compare narrow, neither side restored")
  {
    auto const result = evaluate_predicate(
      narrow_pair_columns(),
      make_cmp(
        sirius::comparison_type::lt, make_ref_typed(0, date_type), make_ref_typed(1, date_type)));
    REQUIRE(result.narrow_comparisons == 1);
    REQUIRE(result.restored_casts == 0);
    require_less_than(result);
  }

  SECTION("a DATE reference and a DATE literal compare narrow")
  {
    constexpr int32_t last_day_1998 = 10'591;
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_carrier_column(*space, int16, left_values));

    auto const result = evaluate_predicate(
      std::move(columns),
      make_cmp(
        sirius::comparison_type::lt, make_ref_typed(0, date_type), make_date_const(last_day_1998)));
    REQUIRE(result.narrow_comparisons == 1);
    REQUIRE(result.restored_casts == 0);
    for (std::size_t i = 0; i < left_values.size(); ++i) {
      REQUIRE(result.valids[i]);
      REQUIRE(result.values[i] == ((left_values[i] < last_day_1998) ? 1U : 0U));
    }
  }

  SECTION("a DATE reference against a typed NULL yields NULL at the narrow width")
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(make_carrier_column(*space, int16, left_values));

    auto const result = evaluate_predicate(
      std::move(columns),
      make_cmp(
        sirius::comparison_type::lt, make_ref_typed(0, date_type), make_null_const(date_type)));
    REQUIRE(result.narrow_comparisons == 1);
    REQUIRE(result.restored_casts == 0);
    REQUIRE(result.valids.size() == left_values.size());
    for (auto const valid : result.valids) {
      REQUIRE_FALSE(valid);
    }
  }
}

// ---------------------------------------------------------------------------
// Narrow-domain eligibility predicates (sirius::ast, host-only)
//
// The evaluator reaches these through narrow_domain_carrier and
// narrow_domain_reference_pair_carrier; the narrowing policy reaches the same predicates with the
// planned carrier instead of the batch's. Testing them directly pins the shapes that are awkward
// to build as batches -- mistyped payloads, decimal scale mismatches, unsigned families.
// ---------------------------------------------------------------------------

TEST_CASE("constant_range - a DATE literal folds to its epoch-day signed range",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto const last_day_1998 = sirius::ast::constant_numeric_range(date_literal(10'591));
  REQUIRE(last_day_1998.has_value());
  REQUIRE(last_day_1998->domain == sirius::numeric_range_domain::SIGNED_INTEGER);
  REQUIRE(static_cast<int64_t>(last_day_1998->minimum) == 10'591);
  REQUIRE(static_cast<int64_t>(last_day_1998->maximum) == 10'591);

  auto const pre_epoch = sirius::ast::constant_numeric_range(date_literal(-1));
  REQUIRE(pre_epoch.has_value());
  REQUIRE(static_cast<int64_t>(pre_epoch->minimum) == -1);
  REQUIRE(static_cast<int64_t>(pre_epoch->maximum) == -1);

  // A payload alternative disagreeing with the declared type folds to nothing rather than
  // reinterpreting whichever alternative happens to be present.
  auto const mistyped =
    sirius::ast::constant{sirius::value{int32_t{10'591}}, logical_type::make(type_id::DATE)};
  REQUIRE_FALSE(sirius::ast::constant_numeric_range(mistyped).has_value());

  // DATE is the only temporal type admitted; a sub-day literal has no narrow domain to fold into.
  auto const timestamp = sirius::ast::constant{sirius::value{sirius::timestamp_us_value{1}},
                                               logical_type::make(type_id::TIMESTAMP)};
  REQUIRE_FALSE(sirius::ast::constant_numeric_range(timestamp).has_value());

  // A typed NULL carries no value to fold; constant_representable_in_carrier admits it instead.
  auto const null_date = sirius::ast::constant{sirius::value{}, logical_type::make(type_id::DATE)};
  REQUIRE_FALSE(sirius::ast::constant_numeric_range(null_date).has_value());
}

TEST_CASE("constant_range - a DATE literal is representable only inside the carrier",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  auto const int8_carrier   = cudf::data_type{cudf::type_id::INT8};
  auto const int16_carrier  = cudf::data_type{cudf::type_id::INT16};
  auto const uint16_carrier = cudf::data_type{cudf::type_id::UINT16};

  REQUIRE(sirius::ast::constant_representable_in_carrier(int16_carrier, date_literal(10'591)));
  REQUIRE(sirius::ast::constant_representable_in_carrier(int8_carrier, date_literal(100)));

  // Out of the carrier's range the literal is rejected, never truncated into it.
  REQUIRE_FALSE(sirius::ast::constant_representable_in_carrier(int8_carrier, date_literal(10'591)));
  REQUIRE_FALSE(
    sirius::ast::constant_representable_in_carrier(int16_carrier, date_literal(40'000)));

  // Epoch days are signed, so an unsigned carrier is a different family even for a positive day.
  REQUIRE_FALSE(sirius::ast::constant_representable_in_carrier(uint16_carrier, date_literal(100)));

  // Only a validity bit is materialized, so a typed NULL fits even the narrowest carrier.
  auto const null_date = sirius::ast::constant{sirius::value{}, logical_type::make(type_id::DATE)};
  REQUIRE(sirius::ast::constant_representable_in_carrier(int8_carrier, null_date));
}

TEST_CASE("narrow_domain_carrier_eligible - epoch days never pair with a plain integer literal",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  using sirius::ast::narrow_domain_carrier_eligible;

  auto const date_type     = logical_type::make(type_id::DATE);
  auto const integer_type  = logical_type::make(type_id::INTEGER);
  auto const int16_carrier = cudf::data_type{cudf::type_id::INT16};
  auto const date_carrier  = cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};

  auto const date_const    = make_date_const(10'000);
  auto const integer_const = make_int_const(10'000);

  SECTION("a literal of the column's own domain engages")
  {
    REQUIRE(narrow_domain_carrier_eligible(date_type, int16_carrier, {date_const.get()}));
    REQUIRE(narrow_domain_carrier_eligible(integer_type, int16_carrier, {integer_const.get()}));
  }

  SECTION("a literal of the other domain declines in both directions")
  {
    // Both operands land in the same INT16 carrier, where epoch days and plain integers are
    // indistinguishable, so agreement at the narrow width would be a coincidence of the values.
    REQUIRE_FALSE(narrow_domain_carrier_eligible(date_type, int16_carrier, {integer_const.get()}));
    REQUIRE_FALSE(narrow_domain_carrier_eligible(integer_type, int16_carrier, {date_const.get()}));
  }

  SECTION("a typed NULL is admitted whatever domain it declares")
  {
    // Only the validity bit is materialized, so no carrier width can misread the literal and its
    // declared type does not matter. Declining here would cost a DATE column the narrow path an
    // integer column keeps for the very same predicate.
    auto const null_date    = make_null_const(date_type);
    auto const null_integer = make_null_const(integer_type);
    REQUIRE(narrow_domain_carrier_eligible(date_type, int16_carrier, {null_date.get()}));
    REQUIRE(narrow_domain_carrier_eligible(date_type, int16_carrier, {null_integer.get()}));
    REQUIRE(narrow_domain_carrier_eligible(integer_type, int16_carrier, {null_date.get()}));
  }

  SECTION("a DATE literal outside the carrier declines")
  {
    auto const far_date = make_date_const(40'000);
    REQUIRE_FALSE(narrow_domain_carrier_eligible(date_type, int16_carrier, {far_date.get()}));
  }

  SECTION("a natively carried DATE column declines")
  {
    REQUIRE_FALSE(narrow_domain_carrier_eligible(date_type, date_carrier, {date_const.get()}));
  }

  SECTION("a missing or non-constant operand declines")
  {
    auto const reference = make_ref_typed(0, date_type);
    REQUIRE_FALSE(narrow_domain_carrier_eligible(date_type, int16_carrier, {nullptr}));
    REQUIRE_FALSE(narrow_domain_carrier_eligible(date_type, int16_carrier, {reference.get()}));
  }
}

TEST_CASE("narrow_domain_reference_pair_eligible - one shared carrier and one shared domain",
          "[expression_evaluator][compressed_materialization][narrow_domain]")
{
  using sirius::ast::narrow_domain_reference_pair_eligible;

  auto const date_type      = logical_type::make(type_id::DATE);
  auto const smallint_type  = logical_type::make(type_id::SMALLINT);
  auto const integer_type   = logical_type::make(type_id::INTEGER);
  auto const bigint_type    = logical_type::make(type_id::BIGINT);
  auto const uinteger_type  = logical_type::make(type_id::UINTEGER);
  auto const double_type    = logical_type::make(type_id::DOUBLE);
  auto const timestamp_type = logical_type::make(type_id::TIMESTAMP);
  auto const decimal_2      = logical_type::make_decimal(18, 2);
  auto const decimal_3      = logical_type::make_decimal(18, 3);

  auto const int8_carrier   = cudf::data_type{cudf::type_id::INT8};
  auto const int16_carrier  = cudf::data_type{cudf::type_id::INT16};
  auto const int32_carrier  = cudf::data_type{cudf::type_id::INT32};
  auto const uint16_carrier = cudf::data_type{cudf::type_id::UINT16};
  auto const dec32_scale_2  = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  auto const dec32_scale_3  = cudf::data_type{cudf::type_id::DECIMAL32, -3};

  SECTION("both sides narrowed onto one carrier engage")
  {
    REQUIRE(narrow_domain_reference_pair_eligible(
      integer_type, int16_carrier, integer_type, int16_carrier));
    REQUIRE(
      narrow_domain_reference_pair_eligible(date_type, int16_carrier, date_type, int16_carrier));
    REQUIRE(
      narrow_domain_reference_pair_eligible(decimal_2, dec32_scale_2, decimal_2, dec32_scale_2));
    // Unequal logical widths still compare exactly: narrowing preserves values and applies no
    // offset, so the shared carrier is the whole contract.
    REQUIRE(narrow_domain_reference_pair_eligible(
      bigint_type, int16_carrier, integer_type, int16_carrier));
  }

  SECTION("different carriers decline even within one domain")
  {
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      integer_type, int8_carrier, integer_type, int16_carrier));
    // Scale belongs to the carrier, so a scale mismatch never reaches a width comparison.
    REQUIRE_FALSE(
      narrow_domain_reference_pair_eligible(decimal_2, dec32_scale_2, decimal_3, dec32_scale_3));
  }

  SECTION("a side that is not carried narrow declines")
  {
    // SMALLINT natively materializes as INT16, so an INT16 column of it is native, not narrowed.
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      smallint_type, int16_carrier, integer_type, int16_carrier));
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      integer_type, int32_carrier, integer_type, int32_carrier));
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      double_type, int16_carrier, integer_type, int16_carrier));
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      timestamp_type, int16_carrier, integer_type, int16_carrier));
  }

  SECTION("epoch days and plain integers decline at one carrier, in both orders")
  {
    REQUIRE_FALSE(
      narrow_domain_reference_pair_eligible(date_type, int16_carrier, integer_type, int16_carrier));
    REQUIRE_FALSE(
      narrow_domain_reference_pair_eligible(integer_type, int16_carrier, date_type, int16_carrier));
  }

  SECTION("crossing the signedness family declines")
  {
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      uinteger_type, uint16_carrier, integer_type, int16_carrier));
    // Even at one carrier: INT16 is not a narrowing of UINT32, so the unsigned side is not carried.
    REQUIRE_FALSE(narrow_domain_reference_pair_eligible(
      uinteger_type, int16_carrier, integer_type, int16_carrier));
  }
}

// ---------------------------------------------------------------------------
// evaluate() — reference, constant, comparison (basic smoke test per type)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate projects references, constants, and comparisons",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  SECTION("INT32")
  {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});

    std::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_ref(0));
    exprs.push_back(make_int_const(42));
    exprs.push_back(make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(50)));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, std::move(exprs), strategy);
    REQUIRE(ov.num_columns() == 3);
    REQUIRE(ov.num_rows() == iv.num_rows());

    auto in0  = copy_column_to_host<int32_t>(iv.column(0));
    auto out0 = copy_column_to_host<int32_t>(ov.column(0));
    REQUIRE(out0 == in0);

    std::vector<int32_t> expected_const(iv.num_rows(), 42);
    REQUIRE(copy_column_to_host<int32_t>(ov.column(1)) == expected_const);

    std::vector<uint8_t> expected_cmp;
    for (auto v : in0) {
      expected_cmp.push_back(v > 50 ? 1U : 0U);
    }
    REQUIRE(copy_bool_column_to_host(ov.column(2)) == expected_cmp);
  }

  SECTION("DECIMAL64")
  {
    uint8_t const scale = 5;
    std::vector<int64_t> raw(128);
    std::iota(raw.begin(), raw.end(), 0);
    auto input = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw);

    std::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_ref(0));
    exprs.push_back(make_dec64_const(42, 18, scale));
    exprs.push_back(
      make_cmp(sirius::comparison_type::lt, make_ref(0), make_dec64_const(64, 18, scale)));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, std::move(exprs), strategy);
    REQUIRE(ov.num_columns() == 3);
    REQUIRE(ov.num_rows() == iv.num_rows());

    auto in0 = copy_column_to_host<int64_t>(iv.column(0));
    REQUIRE(copy_column_to_host<int64_t>(ov.column(0)) == in0);

    std::vector<int64_t> expected_const(iv.num_rows(), 42);
    REQUIRE(copy_column_to_host<int64_t>(ov.column(1)) == expected_const);

    std::vector<uint8_t> expected_cmp;
    for (auto v : in0) {
      expected_cmp.push_back(v < 64 ? 1U : 0U);
    }
    REQUIRE(copy_bool_column_to_host(ov.column(2)) == expected_cmp);
  }

  SECTION("STRING")
  {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::STRING}}, {std::pair<int, int>{1, 5}});

    std::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_ref(0));
    exprs.push_back(make_str_const("hello"));
    exprs.push_back(make_cmp(sirius::comparison_type::equal, make_ref(0), make_str_const("str_3")));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, std::move(exprs), strategy);
    REQUIRE(ov.num_columns() == 3);
    REQUIRE(ov.num_rows() == iv.num_rows());

    auto in0 = copy_string_column_to_host(iv.column(0));
    REQUIRE(copy_string_column_to_host(ov.column(0)) == in0);

    std::vector<std::string> expected_const(iv.num_rows(), "hello");
    REQUIRE(copy_string_column_to_host(ov.column(1)) == expected_const);

    std::vector<uint8_t> expected_cmp;
    for (auto const& v : in0) {
      expected_cmp.push_back(v == "str_3" ? 1U : 0U);
    }
    REQUIRE(copy_bool_column_to_host(ov.column(2)) == expected_cmp);
  }
}

TEMPLATE_TEST_CASE("evaluate casts scalar constants including HUGEINT and NULL",
                   "[expression_evaluator][scalar_cast]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const hugeint = logical_type::make(type_id::HUGEINT);
  auto const bigint  = logical_type::make(type_id::BIGINT);
  auto const integer = logical_type::make(type_id::INTEGER);

  for (auto const row_count : {0, 1, 7}) {
    CAPTURE(row_count);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                                row_count,
                                                cudf::mask_state::UNALLOCATED,
                                                cudf::get_default_stream(),
                                                get_resource_ref(*space)));
    auto input = std::make_unique<cudf::table>(std::move(columns));

    std::vector<std::unique_ptr<ast_node>> nodes;
    nodes.push_back(make_cast(make_int_const(-42), hugeint, false));
    // The outer AST cast consumes the materialized HUGEINT cast as a temporary column.
    nodes.push_back(make_cast(make_cast(make_int_const(1), hugeint, false), bigint, false));
    nodes.push_back(make_cast(make_null_const(integer), hugeint, false));
    nodes.push_back(make_cast(make_cast(make_null_const(integer), hugeint, false), bigint, false));
    nodes.push_back(make_cast(make_int_const(42), logical_type::make(type_id::DOUBLE), false));
    std::vector<ast_node const*> expressions;
    for (auto const& node : nodes) {
      expressions.push_back(node.get());
    }
    exp_executor executor(expressions,
                          get_resource_ref(*space),
                          cudf::get_default_stream(),
                          sirius::expression_query_policy{TestType::value},
                          1);
    auto output     = executor.evaluate(input->view());
    auto const view = output->view();
    REQUIRE(view.num_rows() == row_count);
    REQUIRE(view.num_columns() == 5);
    // HUGEINT is carried as DECIMAL128 with scale 0.
    for (int i : {0, 2}) {
      REQUIRE(view.column(i).type() == cudf::data_type{cudf::type_id::DECIMAL128, 0});
    }
    for (int i : {1, 3}) {
      REQUIRE(view.column(i).type() == cudf::data_type{cudf::type_id::INT64});
    }
    REQUIRE(copy_column_to_host<__int128_t>(view.column(0)) ==
            std::vector<__int128_t>(row_count, -42));
    REQUIRE(copy_column_to_host<int64_t>(view.column(1)) == std::vector<int64_t>(row_count, 1));
    REQUIRE(view.column(0).null_count() == 0);
    REQUIRE(view.column(1).null_count() == 0);
    REQUIRE(view.column(2).null_count() == row_count);
    REQUIRE(view.column(3).null_count() == row_count);
    REQUIRE(view.column(4).type() == cudf::data_type{cudf::type_id::FLOAT64});
    REQUIRE(copy_column_to_host<double>(view.column(4)) == std::vector<double>(row_count, 42.0));
  }
}

// ---------------------------------------------------------------------------
// select() — basic filter + edge cases
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select filters rows and handles edge cases",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  SECTION("basic INT32 filter")
  {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 9}});

    auto expr = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(5));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
    std::vector<int32_t> expected;
    for (auto v : in_vals) {
      if (v > 5) { expected.push_back(v); }
    }
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
  }

  SECTION("empty result")
  {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 9}});

    auto expr = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(1000));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    REQUIRE(ov.num_rows() == 0);
    REQUIRE(ov.num_columns() == iv.num_columns());
  }

  SECTION("DECIMAL64 filter")
  {
    uint8_t const scale = 2;
    std::vector<int64_t> raw(128);
    std::iota(raw.begin(), raw.end(), 0);
    auto input = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw);

    auto expr = make_cmp(sirius::comparison_type::gt, make_ref(0), make_dec64_const(64, 18, scale));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_vals                       = copy_column_to_host<int64_t>(iv.column(0));
    std::vector<int64_t> expected;
    for (auto v : in_vals) {
      if (v > 64) { expected.push_back(v); }
    }
    REQUIRE(copy_column_to_host<int64_t>(ov.column(0)) == expected);
  }

  SECTION("STRING equality filter")
  {
    auto input = make_input_batch(
      *space, {cudf::data_type{cudf::type_id::STRING}}, {std::pair<int, int>{1, 3}});

    auto expr = make_cmp(sirius::comparison_type::equal, make_ref(0), make_str_const("str_2"));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_strs                       = copy_string_column_to_host(iv.column(0));
    std::vector<std::string> expected;
    for (auto const& v : in_strs) {
      if (v == "str_2") { expected.push_back(v); }
    }
    REQUIRE(copy_string_column_to_host(ov.column(0)) == expected);
  }
}

// ---------------------------------------------------------------------------
// Arithmetic functions (AST-capable): col + const, col * col
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate arithmetic functions",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                     {std::pair<int, int>{1, 50}, std::pair<int, int>{1, 10}});

  SECTION("col0 + 10")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_int_const(10));
    auto expr = make_func(
      sirius::function_id::add, std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.num_columns() == 1);
    auto in0  = copy_column_to_host<int32_t>(iv.column(0));
    auto out0 = copy_column_to_host<int32_t>(ov.column(0));
    for (size_t i = 0; i < in0.size(); ++i) {
      REQUIRE(out0[i] == in0[i] + 10);
    }
  }

  SECTION("col0 * col1")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    auto expr = make_func(
      sirius::function_id::mul, std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    auto in0                           = copy_column_to_host<int32_t>(iv.column(0));
    auto in1                           = copy_column_to_host<int32_t>(iv.column(1));
    auto out0                          = copy_column_to_host<int32_t>(ov.column(0));
    for (size_t i = 0; i < in0.size(); ++i) {
      REQUIRE(out0[i] == in0[i] * in1[i]);
    }
  }

  SECTION("col0 % 3")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_int_const(3));
    auto expr = make_func(
      sirius::function_id::mod, std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    auto in0                           = copy_column_to_host<int32_t>(iv.column(0));
    auto out0                          = copy_column_to_host<int32_t>(ov.column(0));
    for (size_t i = 0; i < in0.size(); ++i) {
      REQUIRE(out0[i] == in0[i] % 3);
    }
  }
}

// ---------------------------------------------------------------------------
// Decimal functions materialize under all strategies. The AST strategies verify
// that fallback preserves DuckDB decimal width and scale.
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate decimal arithmetic (DECIMAL64)",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  uint8_t const width = 18;
  uint8_t const scale = 2;
  auto const dec_type = logical_type::make_decimal(width, scale);

  // Values: 0.00, 0.01, ... 0.09 (stored as 0, 1, ... 9 at scale 2)
  std::vector<int64_t> raw_a = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int64_t> raw_b = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};

  SECTION("col + literal (col + 1.25)")
  {
    auto input = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw_a);

    // 1.25 at scale 2 → raw value 125
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_dec64_const(125, width, scale));
    auto expr = make_func(sirius::function_id::add, std::move(children), dec_type);

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.num_columns() == 1);
    REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
    REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

    auto out0 = copy_column_to_host<int64_t>(ov.column(0));
    std::vector<int64_t> expected;
    expected.reserve(raw_a.size());
    for (auto v : raw_a) {
      expected.push_back(v + 125);
    }
    REQUIRE(out0 == expected);
  }

  SECTION("col - col (two-column batch)")
  {
    auto input = make_decimal64_two_col_batch(*space, static_cast<int8_t>(scale), raw_b, raw_a);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    auto expr = make_func(sirius::function_id::sub, std::move(children), dec_type);

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
    REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

    auto out0 = copy_column_to_host<int64_t>(ov.column(0));
    std::vector<int64_t> expected;
    expected.reserve(raw_a.size());
    for (size_t i = 0; i < raw_a.size(); ++i) {
      expected.push_back(raw_b[i] - raw_a[i]);
    }
    REQUIRE(out0 == expected);
  }

  SECTION("col * integer literal (decimal with scale 0)")
  {
    auto input = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw_a);

    // 2 as DECIMAL(18, 0) → same cudf type_id (DECIMAL64), scale 0.
    // cudf MUL: output scale = lhs_scale + rhs_scale = -2 + 0 = -2.
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_dec64_const(2, width, /*scale=*/0));
    auto expr = make_func(sirius::function_id::mul, std::move(children), dec_type);

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
    REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

    auto out0 = copy_column_to_host<int64_t>(ov.column(0));
    std::vector<int64_t> expected;
    expected.reserve(raw_a.size());
    for (auto v : raw_a) {
      expected.push_back(v * 2);
    }
    REQUIRE(out0 == expected);
  }
}

TEMPLATE_TEST_CASE("evaluate decimal arithmetic (DECIMAL32)",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Width 8 → INT32 physical (DuckDB) → DECIMAL32 (cudf). Exercises the
  // DECIMAL32 branches in constant.cpp and get_cudf_type.
  uint8_t const width = 8;
  uint8_t const scale = 2;
  auto const dec_type = logical_type::make_decimal(width, scale);

  // 1.00, 2.00, 3.00 ... 10.00 (raw: 100, 200, ... 1000 at scale 2)
  std::vector<int32_t> raw = {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000};
  auto input               = make_decimal32_batch(*space, static_cast<int8_t>(scale), raw);

  // col0 + 0.50 → raw add 50
  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_ref(0));
  children.push_back(make_dec32_const(50, width, scale));
  auto expr = make_func(sirius::function_id::add, std::move(children), dec_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL32);
  REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

  auto out0 = copy_column_to_host<int32_t>(ov.column(0));
  std::vector<int32_t> expected;
  expected.reserve(raw.size());
  for (auto v : raw) {
    expected.push_back(v + 50);
  }
  REQUIRE(out0 == expected);
}

TEMPLATE_TEST_CASE(
  "evaluate materialized decimal multiplication under all strategies after DuckDB width casts",
  "[expression_evaluator][decimal]",
  mat_strategy,
  ast_interpret_strategy,
  ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto const input_type  = logical_type::make_decimal(9, 2);
  auto const wider_input = logical_type::make_decimal(18, 2);
  auto const result_type = logical_type::make_decimal(18, 4);
  std::vector<int32_t> raw{5'000'000, 7'500'000};
  auto input = make_decimal32_batch(*space, 2, raw);

  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_cast(make_ref_typed(0, input_type), wider_input, false));
  children.push_back(make_cast(make_ref_typed(0, input_type), wider_input, false));
  auto expr = make_func(sirius::function_id::mul, std::move(children), result_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
  REQUIRE(ov.column(0).type().scale() == -4);
  REQUIRE(copy_column_to_host<int64_t>(ov.column(0)) ==
          std::vector<int64_t>{25'000'000'000'000, 56'250'000'000'000});
}

TEMPLATE_TEST_CASE("evaluate nested decimal arithmetic (col + 1.00) * 2",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  // Nested DECIMAL64 functions also materialize under the AST strategies.
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  uint8_t const width = 18;
  uint8_t const scale = 2;
  auto const dec_type = logical_type::make_decimal(width, scale);

  // 0.00, 0.01 ... 0.09
  std::vector<int64_t> raw = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto input               = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw);

  // Inner: col + 1.00 (both scale 2) → result scale 2
  std::vector<std::unique_ptr<ast_node>> add_children;
  add_children.push_back(make_ref(0));
  add_children.push_back(make_dec64_const(100, width, scale));
  auto add_expr = make_func(sirius::function_id::add, std::move(add_children), dec_type);

  // Outer: (col + 1.00) * 2 where 2 is DECIMAL(18, 0) so MUL output scale = -2 + 0 = -2
  std::vector<std::unique_ptr<ast_node>> mul_children;
  mul_children.push_back(std::move(add_expr));
  mul_children.push_back(make_dec64_const(2, width, /*scale=*/0));
  auto expr = make_func(sirius::function_id::mul, std::move(mul_children), dec_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
  REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

  auto out0 = copy_column_to_host<int64_t>(ov.column(0));
  std::vector<int64_t> expected;
  expected.reserve(raw.size());
  for (auto v : raw) {
    expected.push_back((v + 100) * 2);
  }
  REQUIRE(out0 == expected);
}

TEMPLATE_TEST_CASE("evaluate decimal arithmetic (DECIMAL128)",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  // Width 38 → INT128 physical (DuckDB) → DECIMAL128 (cudf). Exercises the
  // hugeint_t → __int128_t conversion branch in constant.cpp for
  // decimal constants, plus cudf::binary_operation on DECIMAL128 columns.
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  uint8_t const width = 38;
  uint8_t const scale = 2;
  auto const dec_type = logical_type::make_decimal(width, scale);

  // 1.00, 2.00, 3.00 (raw: 100, 200, 300 at scale 2)
  std::vector<__int128_t> raw = {100, 200, 300};
  auto input                  = make_decimal128_batch(*space, static_cast<int8_t>(scale), raw);

  // col + 1.25 → raw add 125
  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_ref(0));
  children.push_back(make_dec128_const(__int128_t{125}, width, scale));
  auto expr = make_func(sirius::function_id::add, std::move(children), dec_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL128);
  REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

  auto out0 = copy_column_to_host<__int128_t>(ov.column(0));
  REQUIRE(out0.size() == raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    // __int128_t has no stream operator, so compare via int64 cast (values fit).
    REQUIRE(static_cast<int64_t>(out0[i]) == static_cast<int64_t>(raw[i] + 125));
  }
}

TEMPLATE_TEST_CASE("evaluate decimal DIV (DECIMAL64)",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  // DIV has a distinct output-scale rule from ADD/SUB/MUL:
  //   cudf fixed_point DIV output scale = lhs_scale - rhs_scale
  // Here: col(scale -2) / literal(scale 0) → output scale -2.
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  uint8_t const width = 18;
  uint8_t const scale = 2;
  auto const dec_type = logical_type::make_decimal(width, scale);

  // 4.00, 5.00, 6.00, 7.00 (raw 400, 500, 600, 700 at scale 2)
  std::vector<int64_t> raw = {400, 500, 600, 700};
  auto input               = make_decimal64_batch(*space, static_cast<int8_t>(scale), raw);

  // col / 2 (2 as DECIMAL(18, 0)) → fixed_point div truncates toward zero in
  // the output scale; 500/2 = 250, 700/2 = 350.
  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_ref(0));
  children.push_back(make_dec64_const(2, width, /*scale=*/0));
  auto expr = make_func(sirius::function_id::div, std::move(children), dec_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
  REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale));

  auto out0 = copy_column_to_host<int64_t>(ov.column(0));
  std::vector<int64_t> expected;
  expected.reserve(raw.size());
  for (auto v : raw) {
    expected.push_back(v / 2);
  }
  REQUIRE(out0 == expected);
}

TEMPLATE_TEST_CASE("evaluate decimal TPC-H Q1 shape price * (1 - discount)",
                   "[expression_evaluator][decimal]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  // Mirrors TPC-H Q1's `l_extendedprice * (1 - l_discount)`:
  //   inner SUB has a scalar on the LEFT (1.00) and a column on the RIGHT
  //   (discount), which hits the left-scalar branch of execute_numeric_binary_func;
  //   outer MUL then consumes the materialized inner result as a column.
  //   MUL output scale = lhs_scale + rhs_scale = -2 + -2 = -4, so the return
  //   type is DECIMAL(18, 4).
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  uint8_t const width     = 18;
  uint8_t const scale2    = 2;
  uint8_t const scale4    = 4;
  auto const price_type   = logical_type::make_decimal(width, scale2);  // DECIMAL(18,2)
  auto const discount_t   = logical_type::make_decimal(width, scale2);  // DECIMAL(18,2)
  auto const mul_ret_type = logical_type::make_decimal(width, scale4);  // DECIMAL(18,4)

  // price: 1000.00, 2000.00, 3000.00
  std::vector<int64_t> raw_price = {100000, 200000, 300000};
  // discount: 0.05, 0.10, 0.15
  std::vector<int64_t> raw_discount = {5, 10, 15};
  auto input =
    make_decimal64_two_col_batch(*space, static_cast<int8_t>(scale2), raw_price, raw_discount);

  // Inner: 1.00 - discount (scalar on left, column on right)
  std::vector<std::unique_ptr<ast_node>> sub_children;
  sub_children.push_back(make_dec64_const(100, width, scale2));
  sub_children.push_back(make_ref(1));
  auto sub_expr = make_func(sirius::function_id::sub, std::move(sub_children), discount_t);

  // Outer: price * (1.00 - discount) → return type DECIMAL(18, 4)
  std::vector<std::unique_ptr<ast_node>> mul_children;
  mul_children.push_back(make_ref(0));
  mul_children.push_back(std::move(sub_expr));
  auto expr = make_func(sirius::function_id::mul, std::move(mul_children), mul_ret_type);

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.column(0).type().id() == cudf::type_id::DECIMAL64);
  REQUIRE(ov.column(0).type().scale() == -static_cast<int32_t>(scale4));

  // Expected: price * (100 - discount) interpreted at scale -4.
  //   1000.00 * 0.95 = 950.0000 → raw 100000 * 95 = 9500000
  //   2000.00 * 0.90 = 1800.0000 → raw 200000 * 90 = 18000000
  //   3000.00 * 0.85 = 2550.0000 → raw 300000 * 85 = 25500000
  auto out0 = copy_column_to_host<int64_t>(ov.column(0));
  std::vector<int64_t> expected;
  expected.reserve(raw_price.size());
  for (size_t i = 0; i < raw_price.size(); ++i) {
    expected.push_back(raw_price[i] * (100 - raw_discount[i]));
  }
  REQUIRE(out0 == expected);
}

// ---------------------------------------------------------------------------
// LIKE / NOT LIKE (AST breakers — string functions always materialize)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select LIKE and NOT LIKE",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Generates strings "str_1", "str_2", "str_3"
  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::STRING}}, {std::pair<int, int>{1, 3}});

  SECTION("LIKE 'str_2'")
  {
    // col0 LIKE 'str_2' — exact match via LIKE
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("str_2"));
    auto expr = make_func(
      sirius::function_id::like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_strs                       = copy_string_column_to_host(iv.column(0));
    std::vector<std::string> expected;
    for (auto const& s : in_strs) {
      if (s == "str_2") { expected.push_back(s); }
    }
    REQUIRE(copy_string_column_to_host(ov.column(0)) == expected);
  }

  SECTION("LIKE 'str_%' — wildcard")
  {
    // col0 LIKE 'str_%' — should match all rows
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("str_%"));
    auto expr = make_func(
      sirius::function_id::like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    REQUIRE(ov.num_rows() == iv.num_rows());
  }

  SECTION("NOT LIKE 'str_1'")
  {
    // col0 NOT LIKE 'str_1' — should exclude 'str_1' rows
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("str_1"));
    auto expr = make_func(
      sirius::function_id::not_like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_strs                       = copy_string_column_to_host(iv.column(0));
    std::vector<std::string> expected;
    for (auto const& s : in_strs) {
      if (s != "str_1") { expected.push_back(s); }
    }
    REQUIRE(copy_string_column_to_host(ov.column(0)) == expected);
  }

  SECTION("LIKE '%tr%1%' — multi-literal SWAR fast path")
  {
    // col0 LIKE '%tr%1%' — a `%lit1%lit2%` pattern, dispatched to the SWAR fast path.
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("%tr%1%"));
    auto expr = make_func(
      sirius::function_id::like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_strs                       = copy_string_column_to_host(iv.column(0));
    std::vector<std::string> expected;
    for (auto const& s : in_strs) {
      auto const tr = s.find("tr");
      if (tr != std::string::npos && s.find('1', tr + 2) != std::string::npos) {
        expected.push_back(s);
      }
    }
    REQUIRE(copy_string_column_to_host(ov.column(0)) == expected);
  }

  SECTION("LIKE fast-path classification is shared by pattern value across evaluators")
  {
    auto make_like_expression = [] {
      std::vector<std::unique_ptr<ast_node>> children;
      children.push_back(make_ref(0));
      children.push_back(make_str_const("%tr%1%"));
      return make_func(
        sirius::function_id::like, std::move(children), logical_type::make(type_id::BOOLEAN));
    };
    auto first_expr  = make_like_expression();
    auto second_expr = make_like_expression();
    REQUIRE(first_expr.get() != second_expr.get());

    auto input_ro   = input->to_read_only();
    auto& repr      = input_ro.get_data()->cast<gpu_table_representation>();
    auto like_cache = std::make_shared<sirius::like_multiliteral_cache>();
    exp_executor first_executor(*first_expr,
                                get_resource_ref(*space),
                                cudf::get_default_stream(),
                                sirius::expression_query_policy{strategy},
                                exp_executor::default_min_ast_size,
                                /*like_swar_fastpath=*/true,
                                like_cache);
    exp_executor second_executor(*second_expr,
                                 get_resource_ref(*space),
                                 cudf::get_default_stream(),
                                 sirius::expression_query_policy{strategy},
                                 exp_executor::default_min_ast_size,
                                 /*like_swar_fastpath=*/true,
                                 like_cache);

    auto first       = first_executor.select(repr.get_table_view());
    auto first_again = first_executor.select(repr.get_table_view());
    auto second      = second_executor.select(repr.get_table_view());
    REQUIRE(copy_string_column_to_host(first->view().column(0)) ==
            copy_string_column_to_host(first_again->view().column(0)));
    REQUIRE(copy_string_column_to_host(first->view().column(0)) ==
            copy_string_column_to_host(second->view().column(0)));
    REQUIRE(first_executor.like_shared_cache_lookup_count_for_testing() == 1);
    REQUIRE(second_executor.like_shared_cache_lookup_count_for_testing() == 1);
    REQUIRE(like_cache->classification_count_for_testing() == 1);
  }

  SECTION("NOT LIKE fallback classification is memoized across evaluator batches")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("%tr_1%"));
    auto expr = make_func(
      sirius::function_id::not_like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto input_ro   = input->to_read_only();
    auto& repr      = input_ro.get_data()->cast<gpu_table_representation>();
    auto like_cache = std::make_shared<sirius::like_multiliteral_cache>();
    exp_executor executor(*expr,
                          get_resource_ref(*space),
                          cudf::get_default_stream(),
                          sirius::expression_query_policy{strategy},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true,
                          like_cache);

    auto first               = executor.select(repr.get_table_view());
    auto second              = executor.select(repr.get_table_view());
    auto const input_strings = copy_string_column_to_host(repr.get_table_view().column(0));
    std::vector<std::string> expected;
    for (auto const& value : input_strings) {
      if (value != "str_1") { expected.push_back(value); }
    }
    REQUIRE(copy_string_column_to_host(first->view().column(0)) == expected);
    REQUIRE(copy_string_column_to_host(second->view().column(0)) == expected);
    REQUIRE(executor.like_shared_cache_lookup_count_for_testing() == 1);
    REQUIRE(like_cache->classification_count_for_testing() == 1);
  }

  SECTION("NOT LIKE '%tr%1%' — fast path agrees with the cudf path (fast path disabled)")
  {
    auto run_not_like = [&](bool like_swar_fastpath) {
      std::vector<std::unique_ptr<ast_node>> children;
      children.push_back(make_ref(0));
      children.push_back(make_str_const("%tr%1%"));
      auto expr = make_func(
        sirius::function_id::not_like, std::move(children), logical_type::make(type_id::BOOLEAN));
      auto [in_batch, out_batch, iv, ov] =
        run_select(*space, input, std::move(expr), strategy, like_swar_fastpath);
      return copy_string_column_to_host(ov.column(0));
    };

    auto const with_fast_path = run_not_like(true);
    auto const with_cudf      = run_not_like(false);
    REQUIRE(with_fast_path == with_cudf);
  }
}

// ---------------------------------------------------------------------------
// CASE/WHEN (always materializes — AST breaker)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate CASE expression",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // CASE WHEN col0 > 50 THEN 1 ELSE 0 END
  auto input = make_input_batch(
    *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});

  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back(sirius::ast::case_expr::when_then{
    make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(50)), make_int_const(1)});
  auto expr = std::make_unique<ast_node>(sirius::ast::case_expr{
    std::move(cases), make_int_const(0), logical_type::make(type_id::INTEGER)});

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.num_rows() == iv.num_rows());

  auto in_vals  = copy_column_to_host<int32_t>(iv.column(0));
  auto out_vals = copy_column_to_host<int32_t>(ov.column(0));
  for (size_t i = 0; i < in_vals.size(); ++i) {
    REQUIRE(out_vals[i] == (in_vals[i] > 50 ? 1 : 0));
  }
}

TEMPLATE_TEST_CASE("evaluate CASE with multiple WHEN branches",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // CASE WHEN col0 < 30 THEN -1 WHEN col0 > 70 THEN 1 ELSE 0 END
  auto input = make_input_batch(
    *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});

  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back(sirius::ast::case_expr::when_then{
    make_cmp(sirius::comparison_type::lt, make_ref(0), make_int_const(30)), make_int_const(-1)});
  cases.push_back(sirius::ast::case_expr::when_then{
    make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(70)), make_int_const(1)});
  auto expr = std::make_unique<ast_node>(sirius::ast::case_expr{
    std::move(cases), make_int_const(0), logical_type::make(type_id::INTEGER)});

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
  auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
  auto out_vals                      = copy_column_to_host<int32_t>(ov.column(0));
  for (size_t i = 0; i < in_vals.size(); ++i) {
    int32_t expected = in_vals[i] < 30 ? -1 : (in_vals[i] > 70 ? 1 : 0);
    REQUIRE(out_vals[i] == expected);
  }
}

// ---------------------------------------------------------------------------
// BETWEEN (decomposed into two comparisons + AND)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select BETWEEN",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input = make_input_batch(
    *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});

  // col0 BETWEEN 20 AND 50 (inclusive)
  auto expr = make_between(make_ref(0),
                           make_int_const(20),
                           make_int_const(50),
                           /*lower_inclusive=*/true,
                           /*upper_inclusive=*/true);

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
  std::vector<int32_t> expected;
  for (auto v : in_vals) {
    if (v >= 20 && v <= 50) { expected.push_back(v); }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
}

// ---------------------------------------------------------------------------
// IN / NOT IN (AST breaker when constant list — uses cudf::contains)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select IN and NOT IN",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 9}});

  SECTION("IN (2, 4, 6)")
  {
    std::vector<std::unique_ptr<ast_node>> values;
    values.push_back(make_int_const(2));
    values.push_back(make_int_const(4));
    values.push_back(make_int_const(6));
    auto expr = make_in(make_ref(0), std::move(values), /*negated=*/false);

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
    std::vector<int32_t> expected;
    for (auto v : in_vals) {
      if (v == 2 || v == 4 || v == 6) { expected.push_back(v); }
    }
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
  }

  SECTION("NOT IN (0, 1, 2, 3)")
  {
    std::vector<std::unique_ptr<ast_node>> values;
    values.push_back(make_int_const(0));
    values.push_back(make_int_const(1));
    values.push_back(make_int_const(2));
    values.push_back(make_int_const(3));
    auto expr = make_in(make_ref(0), std::move(values), /*negated=*/true);

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
    std::vector<int32_t> expected;
    for (auto v : in_vals) {
      if (v != 0 && v != 1 && v != 2 && v != 3) { expected.push_back(v); }
    }
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
  }
}

// ---------------------------------------------------------------------------
// IS NULL / IS NOT NULL / NOT (operator expressions)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select IS NULL and IS NOT NULL",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  std::vector<int32_t> values = {10, 20, 30, 40, 50};
  std::vector<bool> valids    = {true, false, true, false, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  SECTION("IS NULL")
  {
    auto expr = make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref(0));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    // Null rows should pass the IS NULL filter
    REQUIRE(ov.num_rows() == 2);
  }

  SECTION("IS NOT NULL")
  {
    auto expr = make_unary(sirius::ast::unary_op::kind::op_is_not_null, make_ref(0));

    auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
    // Non-null rows should pass
    REQUIRE(ov.num_rows() == 3);
    auto out_vals = copy_column_to_host<int32_t>(ov.column(0));
    REQUIRE(out_vals == std::vector<int32_t>{10, 30, 50});
  }
}

// ---------------------------------------------------------------------------
// COALESCE — AST breaker, always materialized, exercised across all strategies
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate COALESCE",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  SECTION("col + scalar fallback fills every null")
  {
    std::vector<int32_t> values = {10, 99, 30, 99, 50};
    std::vector<bool> valids    = {true, false, true, false, true};
    auto input                  = make_int32_batch_with_nulls(*space, values, valids);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_int_const(-1));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.num_columns() == 1);
    REQUIRE(ov.num_rows() == iv.num_rows());
    REQUIRE(ov.column(0).null_count() == 0);

    std::vector<int32_t> expected;
    for (size_t i = 0; i < values.size(); ++i) {
      expected.push_back(valids[i] ? values[i] : -1);
    }
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
  }

  SECTION("col + col leaves residual nulls where both are null")
  {
    // Row 0: col_a valid   → 10
    // Row 1: col_b valid   → 200
    // Row 2: col_a valid   → 30
    // Row 3: col_b valid   → 400
    // Row 4: both null     → null (residual)
    std::vector<int32_t> values_a = {10, 99, 30, 99, 99};
    std::vector<bool> valids_a    = {true, false, true, false, false};
    std::vector<int32_t> values_b = {99, 200, 99, 400, 99};
    std::vector<bool> valids_b    = {false, true, false, true, false};
    auto input = make_two_int32_batch_with_nulls(*space, values_a, valids_a, values_b, valids_b);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.num_columns() == 1);
    REQUIRE(ov.num_rows() == iv.num_rows());
    REQUIRE(ov.column(0).null_count() == 1);

    auto out_vals                     = copy_column_to_host<int32_t>(ov.column(0));
    auto out_valids                   = copy_valids_to_host(ov.column(0));
    std::vector<int32_t> expected     = {10, 200, 30, 400, 0};
    std::vector<bool> expected_valids = {true, true, true, true, false};
    REQUIRE(out_valids == expected_valids);
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected_valids[i]) { REQUIRE(out_vals[i] == expected[i]); }
    }
  }

  SECTION("col + col + scalar chain fills every null")
  {
    std::vector<int32_t> values_a = {10, 99, 99, 99};
    std::vector<bool> valids_a    = {true, false, false, false};
    std::vector<int32_t> values_b = {99, 200, 99, 99};
    std::vector<bool> valids_b    = {false, true, false, false};
    auto input = make_two_int32_batch_with_nulls(*space, values_a, valids_a, values_b, valids_b);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    children.push_back(make_int_const(-7));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.column(0).null_count() == 0);
    std::vector<int32_t> expected = {10, 200, -7, -7};
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
  }

  SECTION("col + col + col leaves residual nulls where all three are null")
  {
    // Only the last row has no valid value anywhere.
    std::vector<int32_t> values_a = {10, 99, 99, 99};
    std::vector<bool> valids_a    = {true, false, false, false};
    std::vector<int32_t> values_b = {99, 200, 99, 99};
    std::vector<bool> valids_b    = {false, true, false, false};
    auto input = make_two_int32_batch_with_nulls(*space, values_a, valids_a, values_b, valids_b);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    // Third child is col_a again (same column still has the same nulls) — drives the
    // column-replacement branch a second time with residual nulls surviving.
    children.push_back(make_ref(0));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.column(0).null_count() == 2);

    auto out_vals                     = copy_column_to_host<int32_t>(ov.column(0));
    auto out_valids                   = copy_valids_to_host(ov.column(0));
    std::vector<bool> expected_valids = {true, true, false, false};
    REQUIRE(out_valids == expected_valids);
    REQUIRE(out_vals[0] == 10);
    REQUIRE(out_vals[1] == 200);
  }

  // Short-circuit: once the running result has no nulls, later children must not be evaluated.
  // Uses an out-of-range column reference as a "poison" child — if it's ever evaluated,
  // cudf::table_view::column(999) throws std::out_of_range.
  SECTION("short-circuits once result has no nulls")
  {
    std::vector<int32_t> values_all_valid = {10, 20, 30, 40, 50};
    std::vector<bool> valids_all_true     = {true, true, true, true, true};
    auto input = make_int32_batch_with_nulls(*space, values_all_valid, valids_all_true);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    // Poison: out-of-range reference. Only safe if short-circuit skips it.
    children.push_back(make_ref(999));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, one(std::move(expr)), strategy);
    REQUIRE(ov.num_columns() == 1);
    REQUIRE(ov.column(0).null_count() == 0);
    REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == values_all_valid);
  }

  // Negative control: if the first child has nulls, short-circuit must NOT trigger, and the
  // poison child is reached — confirming the poison is real (so the positive test above means
  // something).
  SECTION("does not short-circuit when nulls remain — poison child fires")
  {
    std::vector<int32_t> values = {10, 99, 30};
    std::vector<bool> valids    = {true, false, true};
    auto input                  = make_int32_batch_with_nulls(*space, values, valids);

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(999));
    auto expr = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

    REQUIRE_THROWS(run_execute(*space, input, one(std::move(expr)), strategy));
  }
}

TEMPLATE_TEST_CASE("select COALESCE nested in predicate",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // WHERE COALESCE(col0, 0) > 20 — exercises COALESCE as an AST-capable parent's child.
  // With col0 = {10, NULL, 30, NULL, 50}, nulls default to 0 and are filtered out; the
  // predicate keeps {30, 50}.
  std::vector<int32_t> values = {10, 99, 30, 99, 50};
  std::vector<bool> valids    = {true, false, true, false, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_ref(0));
  children.push_back(make_int_const(0));
  auto coalesce = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

  auto expr = make_cmp(sirius::comparison_type::gt, std::move(coalesce), make_int_const(20));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  REQUIRE(ov.num_rows() == 2);
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == std::vector<int32_t>{30, 50});
}

TEMPLATE_TEST_CASE("select COALESCE nested in predicate with a null-free first child",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // WHERE COALESCE(col0, 0) > 20 OR col0 < 0 with no nulls in col0. The OR lifts the tree past
  // min_ast_size, so the comparison requests COALESCE in AST mode; COALESCE short-circuits on the
  // reference and must still hand the AST a temp column.
  std::vector<int32_t> values = {10, 20, 30, 40, 50};
  std::vector<bool> valids    = {true, true, true, true, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_ref(0));
  children.push_back(make_int_const(0));
  auto coalesce = make_coalesce(std::move(children), logical_type::make(type_id::INTEGER));

  std::vector<std::unique_ptr<ast_node>> disjuncts;
  disjuncts.push_back(
    make_cmp(sirius::comparison_type::gt, std::move(coalesce), make_int_const(20)));
  disjuncts.push_back(make_cmp(sirius::comparison_type::lt, make_ref(0), make_int_const(0)));
  auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(disjuncts));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  REQUIRE(ov.num_rows() == 3);
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == std::vector<int32_t>{30, 40, 50});
}

TEMPLATE_TEST_CASE("select respects null mask under plain comparison",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  std::vector<int32_t> values = {1, 2, 3, 4, 5};
  std::vector<bool> valids    = {true, false, true, false, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  auto expr = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(2));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);

  std::vector<int32_t> expected;
  for (size_t i = 0; i < values.size(); ++i) {
    if (valids[i] && values[i] > 2) { expected.push_back(values[i]); }
  }
  REQUIRE(ov.num_columns() == 1);
  REQUIRE(ov.num_rows() == static_cast<cudf::size_type>(expected.size()));
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
}

TEMPLATE_TEST_CASE("select COMPARE_NOT_DISTINCT_FROM",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Input: {10, NULL, 30, NULL, 50}. Under null-safe equality NULL ≠ 30, so only
  // the real 30 matches NOT_DISTINCT_FROM; the two NULLs are filtered out.
  std::vector<int32_t> values = {10, 99, 30, 99, 50};
  std::vector<bool> valids    = {true, false, true, false, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  auto expr = make_cmp(sirius::comparison_type::not_distinct_from, make_ref(0), make_int_const(30));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  REQUIRE(ov.num_rows() == 1);
  REQUIRE(ov.column(0).null_count() == 0);
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == std::vector<int32_t>{30});
}

TEMPLATE_TEST_CASE("select COMPARE_DISTINCT_FROM",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Input: {10, NULL, 30, NULL, 50}. Under null-safe equality NULL ≠ 30, so
  // everything except the real 30 matches DISTINCT_FROM — both NULLs pass through.
  std::vector<int32_t> values = {10, 99, 30, 99, 50};
  std::vector<bool> valids    = {true, false, true, false, true};
  auto input                  = make_int32_batch_with_nulls(*space, values, valids);

  auto expr = make_cmp(sirius::comparison_type::distinct_from, make_ref(0), make_int_const(30));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  REQUIRE(ov.num_rows() == 4);
  REQUIRE(ov.column(0).null_count() == 2);
}

TEMPLATE_TEST_CASE("select NOT operator",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 9}});

  // NOT (col0 > 5) — should keep rows where col0 <= 5
  auto cmp  = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(5));
  auto expr = make_unary(sirius::ast::unary_op::kind::op_not, std::move(cmp));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
  std::vector<int32_t> expected;
  for (auto v : in_vals) {
    if (v <= 5) { expected.push_back(v); }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
}

// ---------------------------------------------------------------------------
// Conjunction with AST breaker: AND/OR mixing AST-capable and non-AST nodes
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select conjunction with AST breaker",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  // Table: (INT32 col0, STRING col1)
  auto input = make_input_batch(
    *space,
    {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::STRING}},
    {std::pair<int, int>{0, 9}, std::pair<int, int>{1, 5}});

  // WHERE col0 > 3 AND col1 LIKE 'str_%'
  // col0 > 3 is AST-capable, LIKE is not — forces mixed materialization
  auto cmp = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(3));

  std::vector<std::unique_ptr<ast_node>> like_children;
  like_children.push_back(make_ref(1));
  like_children.push_back(make_str_const("str_%"));
  auto like = make_func(
    sirius::function_id::like, std::move(like_children), logical_type::make(type_id::BOOLEAN));

  std::vector<std::unique_ptr<ast_node>> conj_children;
  conj_children.push_back(std::move(cmp));
  conj_children.push_back(std::move(like));
  auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(conj_children));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_col0                       = copy_column_to_host<int32_t>(iv.column(0));
  auto in_col1                       = copy_string_column_to_host(iv.column(1));

  std::vector<int32_t> expected_col0;
  for (auto v : in_col0) {
    // "str_%" matches everything produced by make_input_batch (all start with "str_")
    if (v > 3) { expected_col0.push_back(v); }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected_col0);
}

TEMPLATE_TEST_CASE("select OR conjunction",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 20}});

  // col0 < 3 OR col0 > 17
  auto lt = make_cmp(sirius::comparison_type::lt, make_ref(0), make_int_const(3));
  auto gt = make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(17));

  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(std::move(lt));
  children.push_back(std::move(gt));
  auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(children));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
  std::vector<int32_t> expected;
  for (auto v : in_vals) {
    if (v < 3 || v > 17) { expected.push_back(v); }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
}

TEMPLATE_TEST_CASE("evaluate conjunction with scalar children",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 20}});

  auto const boolean = logical_type::make(type_id::BOOLEAN);
  auto bool_const    = [&](bool v) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{v}, boolean});
  };
  auto null_const = [&] { return make_null_const(boolean); };
  auto cmp  = [] { return make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(17)); };
  auto conj = [](sirius::ast::conjunction::kind kind, auto... children) {
    std::vector<std::unique_ptr<ast_node>> v;
    (v.push_back(std::move(children)), ...);
    return make_conj(kind, std::move(v));
  };
  auto constexpr op_or  = sirius::ast::conjunction::kind::op_or;
  auto constexpr op_and = sirius::ast::conjunction::kind::op_and;

  std::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(conj(op_or, cmp(), null_const()));                     // col0 > 17 OR NULL
  exprs.push_back(conj(op_or, null_const(), cmp()));                     // NULL OR col0 > 17
  exprs.push_back(conj(op_and, cmp(), null_const()));                    // col0 > 17 AND NULL
  exprs.push_back(conj(op_or, cmp(), bool_const(true)));                 // col0 > 17 OR TRUE
  exprs.push_back(conj(op_and, bool_const(false), cmp()));               // FALSE AND col0 > 17
  exprs.push_back(conj(op_or, null_const(), bool_const(false), cmp()));  // NULL OR FALSE OR ...

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, std::move(exprs), strategy);
  REQUIRE(ov.num_columns() == 6);
  auto const in0 = copy_column_to_host<int32_t>(iv.column(0));

  // Kleene logic: TRUE OR NULL = TRUE, FALSE AND NULL = FALSE, otherwise NULL.
  std::vector<bool> or_null_valid, and_null_valid;
  std::vector<uint8_t> gt;
  for (auto v : in0) {
    gt.push_back(v > 17 ? 1U : 0U);
    or_null_valid.push_back(v > 17);
    and_null_valid.push_back(v <= 17);
  }
  auto values_where = [](std::vector<uint8_t> values, std::vector<bool> const& valid) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!valid[i]) { values[i] = 0; }
    }
    return values;
  };
  auto check = [&](int col, std::vector<uint8_t> const& expected, std::vector<bool> const& valid) {
    CAPTURE(col);
    REQUIRE(ov.column(col).type() == cudf::data_type{cudf::type_id::BOOL8});
    auto const valids = copy_valids_to_host(ov.column(col));
    REQUIRE(valids == valid);
    REQUIRE(values_where(copy_bool_column_to_host(ov.column(col)), valid) ==
            values_where(expected, valid));
  };

  auto const all_valid = std::vector<bool>(in0.size(), true);
  check(0, gt, or_null_valid);
  check(1, gt, or_null_valid);
  check(2, gt, and_null_valid);
  check(3, std::vector<uint8_t>(in0.size(), 1U), all_valid);
  check(4, std::vector<uint8_t>(in0.size(), 0U), all_valid);
  check(5, gt, or_null_valid);
}

// ---------------------------------------------------------------------------
// Nested compound: CASE inside a comparison inside a conjunction
// Exercises AST breaker (CASE) nested within AST-capable nodes
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select with nested CASE in predicate",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input = make_input_batch(
    *space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});

  // WHERE (CASE WHEN col0 > 50 THEN col0 ELSE 0 END) > 75
  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back(sirius::ast::case_expr::when_then{
    make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(50)), make_ref(0)});
  auto case_node = std::make_unique<ast_node>(sirius::ast::case_expr{
    std::move(cases), make_int_const(0), logical_type::make(type_id::INTEGER)});

  auto expr = make_cmp(sirius::comparison_type::gt, std::move(case_node), make_int_const(75));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_vals                       = copy_column_to_host<int32_t>(iv.column(0));
  std::vector<int32_t> expected;
  for (auto v : in_vals) {
    int32_t case_result = v > 50 ? v : 0;
    if (case_result > 75) { expected.push_back(v); }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected);
}

// ---------------------------------------------------------------------------
// IN with conjunction (multi-column filter, mirrors a TPC-H style predicate)
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("select IN with conjunction multi-column",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT64}},
                     {std::pair<int, int>{0, 9}, std::pair<int, int>{0, 50}});

  // WHERE col0 IN (1, 3, 5, 7) AND col1 >= 20
  std::vector<std::unique_ptr<ast_node>> in_values;
  in_values.push_back(make_int_const(1));
  in_values.push_back(make_int_const(3));
  in_values.push_back(make_int_const(5));
  in_values.push_back(make_int_const(7));
  auto in_expr = make_in(make_ref(0), std::move(in_values), /*negated=*/false);

  auto cmp = make_cmp(sirius::comparison_type::ge, make_ref(1), make_bigint_const(20));

  std::vector<std::unique_ptr<ast_node>> conj_children;
  conj_children.push_back(std::move(in_expr));
  conj_children.push_back(std::move(cmp));
  auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(conj_children));

  auto [in_batch, out_batch, iv, ov] = run_select(*space, input, std::move(expr), strategy);
  auto in_col0                       = copy_column_to_host<int32_t>(iv.column(0));
  auto in_col1                       = copy_column_to_host<int64_t>(iv.column(1));
  std::vector<int32_t> expected_col0;
  std::vector<int64_t> expected_col1;
  for (size_t i = 0; i < in_col0.size(); ++i) {
    bool in_set = in_col0[i] == 1 || in_col0[i] == 3 || in_col0[i] == 5 || in_col0[i] == 7;
    if (in_set && in_col1[i] >= 20) {
      expected_col0.push_back(in_col0[i]);
      expected_col1.push_back(in_col1[i]);
    }
  }
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == expected_col0);
  REQUIRE(copy_column_to_host<int64_t>(ov.column(1)) == expected_col1);
}

// ---------------------------------------------------------------------------
// Arithmetic in projection combined with CASE — complex evaluate() output
// ---------------------------------------------------------------------------

TEMPLATE_TEST_CASE("evaluate mixed arithmetic and CASE projection",
                   "[expression_evaluator]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  REQUIRE(space != nullptr);

  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                     {std::pair<int, int>{1, 50}, std::pair<int, int>{1, 10}});

  // Output: [col0 + col1, CASE WHEN col0 > 25 THEN col1 * 2 ELSE col1 END]
  std::vector<std::unique_ptr<ast_node>> exprs;

  // Expression 0: col0 + col1
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_ref(1));
    exprs.push_back(make_func(
      sirius::function_id::add, std::move(children), logical_type::make(type_id::INTEGER)));
  }

  // Expression 1: CASE WHEN col0 > 25 THEN col1 * 2 ELSE col1 END
  {
    std::vector<std::unique_ptr<ast_node>> mul_children;
    mul_children.push_back(make_ref(1));
    mul_children.push_back(make_int_const(2));
    auto then_expr = make_func(
      sirius::function_id::mul, std::move(mul_children), logical_type::make(type_id::INTEGER));

    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref(0), make_int_const(25)),
      std::move(then_expr)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_ref(1), logical_type::make(type_id::INTEGER)}));
  }

  auto [in_batch, out_batch, iv, ov] = run_execute(*space, input, std::move(exprs), strategy);
  REQUIRE(ov.num_columns() == 2);
  REQUIRE(ov.num_rows() == iv.num_rows());

  auto in0  = copy_column_to_host<int32_t>(iv.column(0));
  auto in1  = copy_column_to_host<int32_t>(iv.column(1));
  auto out0 = copy_column_to_host<int32_t>(ov.column(0));
  auto out1 = copy_column_to_host<int32_t>(ov.column(1));
  for (size_t i = 0; i < in0.size(); ++i) {
    REQUIRE(out0[i] == in0[i] + in1[i]);
    REQUIRE(out1[i] == (in0[i] > 25 ? in1[i] * 2 : in1[i]));
  }
}

// ---------------------------------------------------------------------------
// native_ast — exercise each migrated AST alternative through the non-owning
// AST executor ctor, building the AST by hand (no DuckDB allocation involved).
// ---------------------------------------------------------------------------

namespace {

// Build a single-column INT32 input batch [0..127] and return its table view.
struct int32_batch {
  std::shared_ptr<data_batch> batch;
  cudf::table_view view;
};

int32_batch make_int32_input(memory_space& space)
{
  auto batch =
    make_input_batch(space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 100}});
  auto ro       = batch->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  return {batch, in_repr.get_table_view()};
}

std::unique_ptr<sirius::ast::node> ref_node_native(uint32_t idx) { return make_ref(idx); }

std::unique_ptr<sirius::ast::node> int_const_node_native(int32_t v) { return make_int_const(v); }

std::unique_ptr<cudf::table> run_native_ast(memory_space& space,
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

}  // namespace

TEST_CASE("native_ast - reference identity", "[expression_evaluator_ast_native][reference]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast = ref_node_native(0);
  auto out      = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_column_to_host<int32_t>(out->view().column(0));
  REQUIRE(out_host == in_host);
}

TEST_CASE("native_ast - constant INTEGER", "[expression_evaluator_ast_native][constant]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast = std::make_unique<sirius::ast::node>(sirius::ast::constant{
    sirius::value{int32_t{42}}, sirius::logical_type::make(sirius::type_id::INTEGER)});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  std::vector<int32_t> expected(in.view.num_rows(), 42);
  REQUIRE(copy_column_to_host<int32_t>(out->view().column(0)) == expected);
}

TEST_CASE("native_ast - constant VARCHAR", "[expression_evaluator_ast_native][constant]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::STRING}}, {std::pair<int, int>{1, 5}});
  auto ro       = input->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  auto hand_ast = std::make_unique<sirius::ast::node>(sirius::ast::constant{
    sirius::value{std::string{"hello"}}, sirius::logical_type::make(sirius::type_id::VARCHAR)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  std::vector<std::string> expected(tv.num_rows(), "hello");
  REQUIRE(copy_string_column_to_host(out->view().column(0)) == expected);
}

TEST_CASE("native_ast - comparison EQUAL (MATERIALIZE)",
          "[expression_evaluator_ast_native][comparison]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::equal, ref_node_native(0), int_const_node_native(42)});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == (in_host[i] == 42 ? 1U : 0U));
  }
}

TEST_CASE("native_ast - comparison LESS_THAN (AST_INTERPRET)",
          "[expression_evaluator_ast_native][comparison]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::lt, ref_node_native(0), int_const_node_native(50)});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, exp_strategy_enum::AST_INTERPRET);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == (in_host[i] < 50 ? 1U : 0U));
  }
}

TEST_CASE("native_ast - conjunction AND (MATERIALIZE)",
          "[expression_evaluator_ast_native][conjunction]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  // Build a 2-column INT32 batch with col0 in [0, 100) and col1 in [0, 100).
  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                     {std::pair<int, int>{0, 100}, std::pair<int, int>{0, 100}});
  auto ro       = input->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  std::vector<std::unique_ptr<sirius::ast::node>> children;
  children.push_back(std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::gt, ref_node_native(0), int_const_node_native(10)}));
  children.push_back(std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::lt, ref_node_native(1), int_const_node_native(90)}));
  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(children)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  auto c0       = copy_column_to_host<int32_t>(tv.column(0));
  auto c1       = copy_column_to_host<int32_t>(tv.column(1));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == c0.size());
  for (size_t i = 0; i < c0.size(); ++i) {
    REQUIRE(out_host[i] == ((c0[i] > 10 && c1[i] < 90) ? 1U : 0U));
  }
}

TEST_CASE("native_ast - between (MATERIALIZE)", "[expression_evaluator_ast_native][between]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast =
    std::make_unique<sirius::ast::node>(sirius::ast::between{ref_node_native(0),
                                                             int_const_node_native(5),
                                                             int_const_node_native(15),
                                                             /*lower_inclusive=*/true,
                                                             /*upper_inclusive=*/true});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == ((in_host[i] >= 5 && in_host[i] <= 15) ? 1U : 0U));
  }
}

TEST_CASE("native_ast - unary_op NOT (MATERIALIZE)", "[expression_evaluator_ast_native][unary_op]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto cmp      = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::equal, ref_node_native(0), int_const_node_native(5)});
  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::unary_op{sirius::ast::unary_op::kind::op_not, std::move(cmp)});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == (in_host[i] != 5 ? 1U : 0U));
  }
}

TEST_CASE("native_ast - unary_op IS_NULL (MATERIALIZE)",
          "[expression_evaluator_ast_native][unary_op]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<int32_t> values{1, 2, 3, 4, 5};
  std::vector<bool> valids{true, false, true, false, true};
  auto batch    = make_int32_batch_with_nulls(*space, values, valids);
  auto ro       = batch->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::unary_op{sirius::ast::unary_op::kind::op_is_null, ref_node_native(0)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == valids.size());
  for (size_t i = 0; i < valids.size(); ++i) {
    REQUIRE(out_host[i] == (valids[i] ? 0U : 1U));
  }
}

TEST_CASE("native_ast - unary_op IS_NOT_NULL (MATERIALIZE)",
          "[expression_evaluator_ast_native][unary_op]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<int32_t> values{10, 20, 30, 40};
  std::vector<bool> valids{true, false, true, true};
  auto batch    = make_int32_batch_with_nulls(*space, values, valids);
  auto ro       = batch->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::unary_op{sirius::ast::unary_op::kind::op_is_not_null, ref_node_native(0)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == valids.size());
  for (size_t i = 0; i < valids.size(); ++i) {
    REQUIRE(out_host[i] == (valids[i] ? 1U : 0U));
  }
}

TEST_CASE("native_ast - in_list IN (MATERIALIZE)", "[expression_evaluator_ast_native][in_list]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  std::vector<std::unique_ptr<sirius::ast::node>> values;
  values.push_back(int_const_node_native(1));
  values.push_back(int_const_node_native(3));
  values.push_back(int_const_node_native(5));
  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::in_list{ref_node_native(0), std::move(values), /*negated=*/false});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_bool_column_to_host(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    bool const expected = (in_host[i] == 1 || in_host[i] == 3 || in_host[i] == 5);
    REQUIRE(out_host[i] == (expected ? 1U : 0U));
  }
}

TEST_CASE("native_ast - coalesce (MATERIALIZE)", "[expression_evaluator_ast_native][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<int32_t> values{7, 8, 9, 10, 11};
  std::vector<bool> valids{true, false, true, false, true};
  auto batch    = make_int32_batch_with_nulls(*space, values, valids);
  auto ro       = batch->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  std::vector<std::unique_ptr<sirius::ast::node>> children;
  children.push_back(ref_node_native(0));
  children.push_back(int_const_node_native(99));
  auto hand_ast = std::make_unique<sirius::ast::node>(sirius::ast::coalesce{
    std::move(children), sirius::logical_type::make(sirius::type_id::INTEGER)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  auto out_host = copy_column_to_host<int32_t>(out->view().column(0));
  REQUIRE(out_host.size() == values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    REQUIRE(out_host[i] == (valids[i] ? values[i] : 99));
  }
}

TEST_CASE("native_ast - cast INTEGER->BIGINT (MATERIALIZE)",
          "[expression_evaluator_ast_native][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::cast{ref_node_native(0),
                      sirius::logical_type::make(sirius::type_id::BIGINT),
                      /*try_cast=*/false});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_column_to_host<int64_t>(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == static_cast<int64_t>(in_host[i]));
  }
}

TEST_CASE("native_ast - a carrier restore accepts the carrier's STRING form",
          "[expression_evaluator_ast_native][cast][dictionary_carrier]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::STRING}}, {std::pair<int, int>{1, 5}});
  auto ro             = input->to_read_only();
  auto& in_repr       = ro.get_data()->cast<gpu_table_representation>();
  auto strings        = in_repr.get_table_view();
  auto const expected = copy_string_column_to_host(strings.column(0));
  auto const encoded =
    cudf::dictionary::encode(strings.column(0), cudf::data_type{cudf::type_id::INT32});

  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::cast{ref_node_native(0),
                      sirius::logical_type::make(sirius::type_id::VARCHAR),
                      /*try_cast=*/false,
                      sirius::ast::cast_kind::carrier_restore});

  for (auto const& tv : {strings, cudf::table_view{{encoded->view()}}}) {
    for (auto const strategy : {MAT, exp_strategy_enum::AST_JIT}) {
      auto out = run_native_ast(*space, hand_ast.get(), tv, strategy);
      REQUIRE(out);
      REQUIRE(out->get_column(0).type().id() == cudf::type_id::STRING);
      CHECK(copy_string_column_to_host(out->view().column(0)) == expected);
    }
  }
}

TEST_CASE("native_ast - function_call add (MATERIALIZE)",
          "[expression_evaluator_ast_native][function_call]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  // 2-column INT32 batch.
  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                     {std::pair<int, int>{0, 50}, std::pair<int, int>{0, 50}});
  auto ro       = input->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(ref_node_native(0));
  args.push_back(ref_node_native(1));
  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::function_call{sirius::function_id::add,
                               std::move(args),
                               sirius::logical_type::make(sirius::type_id::INTEGER)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, MAT);
  REQUIRE(out);
  auto c0       = copy_column_to_host<int32_t>(tv.column(0));
  auto c1       = copy_column_to_host<int32_t>(tv.column(1));
  auto out_host = copy_column_to_host<int32_t>(out->view().column(0));
  REQUIRE(out_host.size() == c0.size());
  for (size_t i = 0; i < c0.size(); ++i) {
    REQUIRE(out_host[i] == c0[i] + c1[i]);
  }
}

TEST_CASE("native_ast - function_call add (AST_INTERPRET)",
          "[expression_evaluator_ast_native][function_call]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto input =
    make_input_batch(*space,
                     {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                     {std::pair<int, int>{0, 50}, std::pair<int, int>{0, 50}});
  auto ro       = input->to_read_only();
  auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
  auto tv       = in_repr.get_table_view();

  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(ref_node_native(0));
  args.push_back(ref_node_native(1));
  auto hand_ast = std::make_unique<sirius::ast::node>(
    sirius::ast::function_call{sirius::function_id::add,
                               std::move(args),
                               sirius::logical_type::make(sirius::type_id::INTEGER)});

  auto out = run_native_ast(*space, hand_ast.get(), tv, exp_strategy_enum::AST_INTERPRET);
  REQUIRE(out);
  auto c0       = copy_column_to_host<int32_t>(tv.column(0));
  auto c1       = copy_column_to_host<int32_t>(tv.column(1));
  auto out_host = copy_column_to_host<int32_t>(out->view().column(0));
  REQUIRE(out_host.size() == c0.size());
  for (size_t i = 0; i < c0.size(); ++i) {
    REQUIRE(out_host[i] == c0[i] + c1[i]);
  }
}

TEST_CASE("native_ast - case_expr WHEN/THEN/ELSE (MATERIALIZE)",
          "[expression_evaluator_ast_native][case_expr]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto in = make_int32_input(*space);

  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.emplace_back();
  cases.back().when_ = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
    sirius::comparison_type::equal, ref_node_native(0), int_const_node_native(5)});
  cases.back().then_ = int_const_node_native(100);
  auto hand_ast      = std::make_unique<sirius::ast::node>(
    sirius::ast::case_expr{std::move(cases),
                           int_const_node_native(0),
                           sirius::logical_type::make(sirius::type_id::INTEGER)});

  auto out = run_native_ast(*space, hand_ast.get(), in.view, MAT);
  REQUIRE(out);
  auto in_host  = copy_column_to_host<int32_t>(in.view.column(0));
  auto out_host = copy_column_to_host<int32_t>(out->view().column(0));
  REQUIRE(out_host.size() == in_host.size());
  for (size_t i = 0; i < in_host.size(); ++i) {
    REQUIRE(out_host[i] == (in_host[i] == 5 ? 100 : 0));
  }
}

TEMPLATE_TEST_CASE("CASE accepts scalar WHEN conditions",
                   "[expression_evaluator][case_expr]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  auto* space          = get_default_gpu_space();
  auto input           = make_int32_input(*space);
  auto const condition = GENERATE(-1, 0, 1);
  auto const nested    = GENERATE(false, true);
  auto const boolean   = logical_type::make(type_id::BOOLEAN);
  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back({std::make_unique<ast_node>(sirius::ast::constant{
                     condition < 0 ? sirius::value{} : sirius::value{condition == 1}, boolean}),
                   int_const_node_native(100)});
  auto expr = std::make_unique<ast_node>(sirius::ast::case_expr{
    std::move(cases), ref_node_native(0), logical_type::make(type_id::INTEGER)});
  if (nested) {
    expr = make_cmp(sirius::comparison_type::equal, std::move(expr), int_const_node_native(100));
  }
  auto output         = run_native_ast(*space, expr.get(), input.view, TestType::value);
  auto const expected = copy_column_to_host<int32_t>(input.view.column(0));
  REQUIRE(output->num_rows() == input.view.num_rows());
  REQUIRE(output->view().column(0).null_count() == 0);
  if (nested) {
    auto actual = copy_column_to_host<int8_t>(output->view().column(0));
    for (size_t i = 0; i < actual.size(); ++i) {
      CHECK(actual[i] == (condition == 1 || expected[i] == 100));
    }
  } else {
    auto actual = copy_column_to_host<int32_t>(output->view().column(0));
    for (size_t i = 0; i < actual.size(); ++i) {
      CHECK(actual[i] == (condition == 1 ? 100 : expected[i]));
    }
  }
}

// DuckDB can leave calls whose operands are all constants, e.g. after statistics propagation
// reduces coalesce(<non-null constant>, x) to the constant. Each must yield one row per input row.
TEMPLATE_TEST_CASE("operands that are all constants are broadcast",
                   "[expression_evaluator][unfolded_constants]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  auto* space         = get_default_gpu_space();
  auto input          = make_int32_input(*space);
  auto const num_rows = input.view.num_rows();
  auto const boolean  = logical_type::make(type_id::BOOLEAN);
  auto const run      = [&](std::unique_ptr<ast_node> expr) {
    auto output = run_native_ast(*space, expr.get(), input.view, TestType::value);
    REQUIRE(output->num_rows() == num_rows);
    return output;
  };
  auto const require_all_true = [&](std::unique_ptr<ast_node> expr) {
    auto output = run(std::move(expr));
    REQUIRE(output->view().column(0).null_count() == 0);
    auto const actual = copy_bool_column_to_host(output->view().column(0));
    CHECK(std::all_of(actual.begin(), actual.end(), [](uint8_t v) { return v == 1; }));
  };
  auto const args = [](auto... nodes) {
    std::vector<std::unique_ptr<ast_node>> v;
    (v.push_back(std::move(nodes)), ...);
    return v;
  };

  SECTION("comparison")
  {
    require_all_true(
      make_cmp(sirius::comparison_type::equal, make_str_const("apple"), make_str_const("apple")));
    require_all_true(make_cmp(
      sirius::comparison_type::distinct_from, make_str_const("apple"), make_str_const("pear")));
  }
  SECTION("between")
  {
    require_all_true(
      make_between(make_int_const(2), make_int_const(1), make_int_const(3), true, true));
  }
  SECTION("unary operators")
  {
    require_all_true(
      make_unary(sirius::ast::unary_op::kind::op_not,
                 std::make_unique<ast_node>(sirius::ast::constant{sirius::value{false}, boolean})));
    require_all_true(make_unary(sirius::ast::unary_op::kind::op_is_not_null, make_int_const(2)));
    require_all_true(make_unary(sirius::ast::unary_op::kind::op_is_null,
                                make_null_const(logical_type::make(type_id::INTEGER))));
  }
  SECTION("IN probe")
  {
    require_all_true(make_in(
      make_str_const("apple"), args(make_str_const("apple"), make_str_const("pear")), false));
  }
  SECTION("LIKE")
  {
    require_all_true(make_func(
      sirius::function_id::like, args(make_str_const("apple"), make_str_const("a_ple")), boolean));
  }
  SECTION("arithmetic")
  {
    auto output       = run(make_func(sirius::function_id::add,
                                args(make_int_const(2), make_int_const(3)),
                                logical_type::make(type_id::INTEGER)));
    auto const actual = copy_column_to_host<int32_t>(output->view().column(0));
    CHECK(std::all_of(actual.begin(), actual.end(), [](int32_t v) { return v == 5; }));
  }
  SECTION("date part")
  {
    // 2020-02-01 is day 18293 of the epoch.
    auto output       = run(make_func(sirius::function_id::month,
                                args(make_date_const(18293)),
                                logical_type::make(type_id::BIGINT)));
    auto const months = cudf::cast(output->view().column(0), cudf::data_type{cudf::type_id::INT64});
    auto const actual = copy_column_to_host<int64_t>(months->view());
    CHECK(std::all_of(actual.begin(), actual.end(), [](int64_t v) { return v == 2; }));
  }
  SECTION("string function")
  {
    auto output       = run(make_func(sirius::function_id::upper,
                                args(make_str_const("apple")),
                                logical_type::make(type_id::VARCHAR)));
    auto const actual = copy_string_column_to_host(output->view().column(0));
    CHECK(std::all_of(actual.begin(), actual.end(), [](auto const& v) { return v == "APPLE"; }));
  }
}

// Native-AST executor coverage for the null-safe comparison kinds
// (COMPARE_DISTINCT_FROM / COMPARE_NOT_DISTINCT_FROM) built directly as
// sirius::ast::comparison nodes — the comparison-kind enum is preserved end to
// end through the executor without any DuckDB Bound*Expression round-trip
// (sirius-db/sirius#699). DuckDB->Sirius lowering of these kinds is covered by
// the dedicated [ast_from_duckdb] suite.
TEST_CASE("native_ast - comparison DISTINCT_FROM / NOT_DISTINCT_FROM executes",
          "[expression_evaluator_ast_native][comparison]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  // Input: {10, NULL, 30, NULL, 50}.
  std::vector<int32_t> values = {10, 99, 30, 99, 50};
  std::vector<bool> valids    = {true, false, true, false, true};

  {
    auto batch    = make_int32_batch_with_nulls(*space, values, valids);
    auto ro       = batch->to_read_only();
    auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
    auto tv       = in_repr.get_table_view();

    auto node = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
      sirius::comparison_type::not_distinct_from, ref_node_native(0), int_const_node_native(30)});
    REQUIRE(node->holds<sirius::ast::comparison>());
    REQUIRE(node->get<sirius::ast::comparison>().op == sirius::comparison_type::not_distinct_from);

    // Only the real 30 is null-safe-equal to 30; the two NULLs are not.
    auto out = run_native_ast(*space, node.get(), tv, MAT);
    REQUIRE(out);
    auto out_host = copy_bool_column_to_host(out->view().column(0));
    REQUIRE(out_host.size() == values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      REQUIRE(out_host[i] == ((valids[i] && values[i] == 30) ? 1U : 0U));
    }
  }

  {
    auto batch    = make_int32_batch_with_nulls(*space, values, valids);
    auto ro       = batch->to_read_only();
    auto& in_repr = ro.get_data()->cast<gpu_table_representation>();
    auto tv       = in_repr.get_table_view();

    auto node = std::make_unique<sirius::ast::node>(sirius::ast::comparison{
      sirius::comparison_type::distinct_from, ref_node_native(0), int_const_node_native(30)});
    REQUIRE(node->holds<sirius::ast::comparison>());
    REQUIRE(node->get<sirius::ast::comparison>().op == sirius::comparison_type::distinct_from);

    // Everything except the real 30 is null-safe-distinct from 30 (both NULLs included).
    auto out = run_native_ast(*space, node.get(), tv, MAT);
    REQUIRE(out);
    auto out_host = copy_bool_column_to_host(out->view().column(0));
    REQUIRE(out_host.size() == values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      REQUIRE(out_host[i] == ((valids[i] && values[i] == 30) ? 0U : 1U));
    }
  }
}

TEMPLATE_TEST_CASE("evaluate string case conversion",
                   "[expression_evaluator][string_case]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  auto mr                 = get_resource_ref(*space);
  auto stream             = cudf::get_default_stream();
  auto string_type        = logical_type::make(type_id::VARCHAR);
  auto const id           = GENERATE(sirius::function_id::upper, sirius::function_id::lower);

  // Include ASCII, empty strings, NULL, Unicode, and mappings that expand into
  // multiple code points. The expectations deliberately follow cuDF semantics.
  std::vector<std::string> const values{"HeLLo 123!", "", "", "é", "ß", "İ"};
  std::vector<std::unique_ptr<cudf::column>> rows;
  std::vector<cudf::column_view> row_views;
  for (std::size_t i = 0; i < values.size(); ++i) {
    cudf::string_scalar scalar(values[i], i != 2, stream, mr);
    rows.push_back(cudf::make_column_from_scalar(scalar, 1, stream, mr));
    row_views.push_back(rows.back()->view());
  }
  auto input_column = cudf::concatenate(row_views, stream, mr);
  cudf::table_view input({input_column->view()});

  auto case_expr = [&](std::unique_ptr<ast_node> child) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(child));
    return make_func(id, std::move(args), string_type);
  };
  auto evaluate = [&](ast_node const& expr, cudf::table_view table) {
    sirius::expression_evaluator evaluator(
      expr, mr, stream, sirius::expression_query_policy{strategy});
    return evaluator.evaluate(table);
  };

  SECTION("column inputs preserve NULLs and use cuDF Unicode mappings")
  {
    auto expr           = case_expr(make_ref_typed(0, string_type));
    auto result         = evaluate(*expr, input);
    auto const output   = result->view().column(0);
    auto const expected = id == sirius::function_id::upper
                            ? std::vector<std::string>{"HELLO 123!", "", "", "É", "SS", "İ"}
                            : std::vector<std::string>{"hello 123!", "", "", "é", "ß", "i\u0307"};
    REQUIRE(copy_string_column_to_host(output) == expected);
    REQUIRE(copy_valids_to_host(output) == std::vector<bool>{true, true, false, true, true, true});
  }
  SECTION("case conversion composes inside an AST predicate")
  {
    auto expr =
      make_cmp(sirius::comparison_type::equal,
               case_expr(make_ref_typed(0, string_type)),
               make_str_const(id == sirius::function_id::upper ? "HELLO 123!" : "hello 123!"));
    sirius::expression_evaluator evaluator(
      *expr, mr, stream, sirius::expression_query_policy{strategy}, /*min_ast_size=*/1);
    auto result = evaluator.select(input);
    REQUIRE(copy_string_column_to_host(result->view().column(0)) ==
            std::vector<std::string>{"HeLLo 123!"});
  }
  SECTION("nested case conversion")
  {
    auto expr   = case_expr(case_expr(make_ref_typed(0, string_type)));
    auto result = evaluate(*expr, input);
    REQUIRE(result->num_rows() == input.num_rows());
    REQUIRE(copy_valids_to_host(result->view().column(0)) == copy_valids_to_host(input.column(0)));
    REQUIRE(copy_string_column_to_host(result->view().column(0))[0] ==
            (id == sirius::function_id::upper ? "HELLO 123!" : "hello 123!"));
  }
  SECTION("empty input")
  {
    auto empty_column = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
    cudf::table_view empty({empty_column->view()});
    auto expr   = case_expr(make_ref_typed(0, string_type));
    auto result = evaluate(*expr, empty);
    REQUIRE(result->num_rows() == 0);
    REQUIRE(result->view().column(0).type().id() == cudf::type_id::STRING);
  }
}

TEMPLATE_TEST_CASE("function results narrower than their SQL type compose inside an AST predicate",
                   "[expression_evaluator][ast_operand_type]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  constexpr auto strategy = TestType::value;
  auto* space             = get_default_gpu_space();
  auto mr                 = get_resource_ref(*space);
  auto stream             = cudf::get_default_stream();
  auto const bigint       = logical_type::make(type_id::BIGINT);
  auto const varchar      = logical_type::make(type_id::VARCHAR);
  auto const date         = logical_type::make(type_id::DATE);

  // Columns: TINYINT, VARCHAR, DATE. libcudf returns INT32 for length/strlen and INT16 for month,
  // while DuckDB declares BIGINT.
  std::vector<int8_t> const tiny{5, 4, 2, 0};
  std::vector<std::string> const strings{"apple", "kiwi", "fig", ""};
  std::vector<int32_t> const days{0, 59, 365, 0};  // 1970-01, 1970-03, 1971-01, NULL
  auto tiny_column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT8}, tiny.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(tiny_column->mutable_view().data<int8_t>(),
                     tiny.data(),
                     tiny.size() * sizeof(int8_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  std::vector<std::unique_ptr<cudf::column>> rows;
  std::vector<cudf::column_view> row_views;
  for (auto const& s : strings) {
    cudf::string_scalar scalar(s, true, stream, mr);
    rows.push_back(cudf::make_column_from_scalar(scalar, 1, stream, mr));
    row_views.push_back(rows.back()->view());
  }
  auto string_column = cudf::concatenate(row_views, stream, mr);
  auto date_column   = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                                   days.size(),
                                                   cudf::mask_state::ALL_VALID,
                                                   stream,
                                                   mr);
  REQUIRE(cudaMemcpy(date_column->mutable_view().head<int32_t>(),
                     days.data(),
                     days.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  cudf::set_null_mask(date_column->mutable_view().null_mask(), 3, 4, false, stream);
  date_column->set_null_count(1);
  cudf::table_view input({tiny_column->view(), string_column->view(), date_column->view()});

  auto unary_func = [](sirius::function_id id, std::unique_ptr<ast_node> arg) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(arg));
    return make_func(id, std::move(args), logical_type::make(type_id::BIGINT));
  };
  auto select_first_column = [&](ast_node const& expr) {
    sirius::expression_evaluator evaluator(
      expr, mr, stream, sirius::expression_query_policy{strategy}, /*min_ast_size=*/1);
    return copy_column_to_host<int8_t>(evaluator.select(input)->view().column(0));
  };

  SECTION("CAST(tinyint AS BIGINT) IS NOT DISTINCT FROM length(varchar)")
  {
    auto expr =
      make_cmp(sirius::comparison_type::not_distinct_from,
               make_cast(make_ref_typed(0, logical_type::make(type_id::TINYINT)), bigint, false),
               unary_func(sirius::function_id::length, make_ref_typed(1, varchar)));
    REQUIRE(select_first_column(*expr) == std::vector<int8_t>{5, 4, 0});
  }
  SECTION("BIGINT constant IS DISTINCT FROM strlen(varchar)")
  {
    auto expr = make_cmp(sirius::comparison_type::distinct_from,
                         make_bigint_const(4),
                         unary_func(sirius::function_id::strlen, make_ref_typed(1, varchar)));
    REQUIRE(select_first_column(*expr) == std::vector<int8_t>{5, 2, 0});
  }
  SECTION("month(date) NOT IN BIGINT constants")
  {
    std::vector<std::unique_ptr<ast_node>> values;
    values.push_back(make_bigint_const(3));
    values.push_back(make_bigint_const(-380));
    auto expr = make_in(unary_func(sirius::function_id::month, make_ref_typed(2, date)),
                        std::move(values),
                        /*negated=*/true);
    // NOT IN over NULL is NULL, so the NULL date row is filtered.
    REQUIRE(select_first_column(*expr) == std::vector<int8_t>{5, 2});
  }
}

TEST_CASE("timestamp casts to a finer precision check overflow",
          "[expression_evaluator][timestamp_bounds]")
{
  auto* space         = get_default_gpu_space();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const [source, target, scale] = GENERATE(table<sirius::type_id, sirius::type_id, int64_t>({
    {sirius::type_id::TIMESTAMP_SEC, sirius::type_id::TIMESTAMP_MS, 1000},
    {sirius::type_id::TIMESTAMP_SEC, sirius::type_id::TIMESTAMP, 1000000},
    {sirius::type_id::TIMESTAMP_SEC, sirius::type_id::TIMESTAMP_NS, 1000000000},
    {sirius::type_id::TIMESTAMP_MS, sirius::type_id::TIMESTAMP, 1000},
    {sirius::type_id::TIMESTAMP_MS, sirius::type_id::TIMESTAMP_NS, 1000000},
    {sirius::type_id::TIMESTAMP, sirius::type_id::TIMESTAMP_NS, 1000},
  }));

  auto const source_type = sirius::logical_type::make(source);
  auto const target_type = sirius::logical_type::make(target);
  int64_t const max      = std::numeric_limits<int64_t>::max();
  int64_t const min      = std::numeric_limits<int64_t>::min();
  auto expr   = sirius::ast::node{sirius::ast::cast{make_ref_typed(0, source_type), target_type}};
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);
  auto run    = [&](std::vector<int64_t> const& ticks, bool valid = true) {
    auto col =
      cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                ticks.size(),
                                valid ? cudf::mask_state::UNALLOCATED : cudf::mask_state::ALL_NULL,
                                stream,
                                mr);
    if (!ticks.empty()) {
      REQUIRE(cudaMemcpy(col->mutable_view().data<int64_t>(),
                         ticks.data(),
                         ticks.size() * sizeof(int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }
    auto view = cudf::bit_cast(col->view(), sirius::require_cudf_type(source_type));
    return run_native_ast(*space, &expr, cudf::table_view{{view}}, strategy);
  };
  SECTION("inclusive finite bounds and infinity sentinels")
  {
    auto out                      = run({min / scale, max / scale, -max, max, -1, 0, 1});
    auto actual                   = copy_column_to_host<int64_t>(out->view().column(0));
    std::vector<int64_t> expected = {
      (min / scale) * scale, (max / scale) * scale, -max, max, -scale, 0, scale};
    CHECK(actual == expected);
  }
  SECTION("finite values outside either bound fail")
  {
    for (auto ticks : {min / scale - 1, max / scale + 1, min, -max + 1, max - 1}) {
      CAPTURE(ticks);
      REQUIRE_THROWS_AS(run({0, ticks, max}), sirius::invalid_input_exception);
    }
  }
  SECTION("null payloads do not cause overflow")
  {
    auto out = run({min, max - 1}, false);
    CHECK(out->view().column(0).null_count() == 2);
  }
  SECTION("empty input")
  {
    auto out = run({});
    CHECK(out->num_rows() == 0);
  }
}

TEST_CASE("TIMESTAMP_NS to TIMESTAMP casts round to the nearest microsecond",
          "[expression_evaluator][timestamp_bounds]")
{
  auto* space         = get_default_gpu_space();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const source_type = sirius::logical_type::make(sirius::type_id::TIMESTAMP_NS);
  auto const target_type = sirius::logical_type::make(sirius::type_id::TIMESTAMP);
  int64_t const max      = std::numeric_limits<int64_t>::max();
  // Ties round away from the epoch and infinity sentinels pass through. The last row is NULL.
  std::vector<int64_t> const ticks = {
    -1500, -1499, -500, -499, 0, 499, 500, 1499, 1500, -max, max, max - 1, -(max - 1), 0};
  std::vector<int64_t> const expected = {
    -2, -1, -1, 0, 0, 0, 1, 1, 2, -max, max, 9223372036854776, -9223372036854776};
  auto expr   = sirius::ast::node{sirius::ast::cast{make_ref_typed(0, source_type), target_type}};
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);
  auto col    = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, ticks.size(), cudf::mask_state::ALL_VALID, stream, mr);
  REQUIRE(cudaMemcpy(col->mutable_view().data<int64_t>(),
                     ticks.data(),
                     ticks.size() * sizeof(int64_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  cudf::set_null_mask(col->mutable_view().null_mask(), 13, 14, false, stream);
  col->set_null_count(1);
  auto view         = cudf::bit_cast(col->view(), sirius::require_cudf_type(source_type));
  auto out          = run_native_ast(*space, &expr, cudf::table_view{{view}}, strategy);
  auto const result = out->view().column(0);
  CHECK(result.type().id() == cudf::type_id::TIMESTAMP_MICROSECONDS);
  std::vector<bool> expected_valids(expected.size(), true);
  expected_valids.push_back(false);
  CHECK(copy_valids_to_host(result) == expected_valids);
  // The NULL row's payload is unspecified.
  auto actual = copy_column_to_host<int64_t>(result);
  actual.resize(expected.size());
  CHECK(actual == expected);
}

TEST_CASE("subsecond extraction preserves minimum finite ticks",
          "[expression_evaluator][timestamp_bounds]")
{
  auto* space         = get_default_gpu_space();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const days     = GENERATE(true, false);
  auto const function =
    GENERATE(sirius::function_id::millisecond, sirius::function_id::microsecond);
  auto const type =
    sirius::logical_type::make(days ? sirius::type_id::DATE : sirius::type_id::TIMESTAMP);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);
  auto col =
    cudf::make_numeric_column(cudf::data_type{days ? cudf::type_id::INT32 : cudf::type_id::INT64},
                              4,
                              cudf::mask_state::ALL_VALID,
                              stream,
                              mr);
  if (days) {
    auto const max             = std::numeric_limits<int32_t>::max();
    std::vector<int32_t> ticks = {std::numeric_limits<int32_t>::min(), -max, max, 0};
    REQUIRE(cudaMemcpy(col->mutable_view().data<int32_t>(),
                       ticks.data(),
                       ticks.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  } else {
    auto const max             = std::numeric_limits<int64_t>::max();
    std::vector<int64_t> ticks = {std::numeric_limits<int64_t>::min(), -max, max, 0};
    REQUIRE(cudaMemcpy(col->mutable_view().data<int64_t>(),
                       ticks.data(),
                       ticks.size() * sizeof(int64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  }
  cudf::set_null_mask(col->mutable_view().null_mask(), 3, 4, false, stream);
  col->set_null_count(1);
  auto view = cudf::bit_cast(col->view(), sirius::require_cudf_type(type));
  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(make_ref_typed(0, type));
  auto expr         = sirius::ast::node{sirius::ast::function_call{
    function, std::move(args), sirius::logical_type::make(sirius::type_id::BIGINT)}};
  auto out          = run_native_ast(*space, &expr, cudf::table_view{{view}}, strategy);
  auto const result = out->view().column(0);
  std::vector<bool> expected_valids = {true, false, false, false};
  CHECK(copy_valids_to_host(result) == expected_valids);
  // INT64_MIN microseconds lies 5.224192 seconds into its minute.
  CHECK(copy_column_to_host<int64_t>(result)[0] == (days ? 0
                                                    : function == sirius::function_id::microsecond
                                                      ? 5224192
                                                      : 5224));
}

TEST_CASE("DATE arithmetic restores narrow inputs before checked execution",
          "[expression_evaluator][compressed_materialization][date_arithmetic]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(
    exp_strategy_enum::MATERIALIZE, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const signature  = GENERATE(0, 1, 2, 3);
  auto const date       = logical_type::make(type_id::DATE);
  auto const integer    = logical_type::make(type_id::INTEGER);
  auto const difference = signature == 3;
  std::vector<std::unique_ptr<sirius::ast::node>> arguments;
  arguments.push_back(make_ref_typed(0, signature == 1 ? integer : date));
  arguments.push_back(make_ref_typed(1, signature == 1 || difference ? date : integer));
  sirius::ast::node expression{
    sirius::ast::function_call{signature < 2 ? sirius::function_id::add : sirius::function_id::sub,
                               std::move(arguments),
                               difference ? logical_type::make(type_id::BIGINT) : date}};
  exp_executor executor(expression,
                        get_resource_ref(*space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{strategy},
                        1);
  auto left = make_carrier_column(
    *space, cudf::data_type{cudf::type_id::INT16}, std::vector<int16_t>{-1, 11016, 32760});
  auto right = make_carrier_column(
    *space, cudf::data_type{cudf::type_id::INT16}, std::vector<int16_t>{-2, 5, -32760});
  auto result = executor.evaluate(cudf::table_view{{left->view(), right->view()}});
  REQUIRE(executor.restored_reference_cast_count_for_testing() == 2);
  if (difference) {
    REQUIRE(result->view().column(0).type() == cudf::data_type{cudf::type_id::INT64});
    REQUIRE(copy_column_to_host<int64_t>(result->view().column(0)) ==
            std::vector<int64_t>{1, 11011, 65520});
  } else {
    REQUIRE(result->view().column(0).type() == cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
    REQUIRE(copy_column_to_host<int32_t>(result->view().column(0)) ==
            (signature == 2 ? std::vector<int32_t>{1, 11011, 65520}
                            : std::vector<int32_t>{-3, 11021, 0}));
  }
}

TEST_CASE("DATE arithmetic broadcasts native scalar operands to the input row count",
          "[expression_evaluator][date_arithmetic][date_scalar_broadcast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const rows     = GENERATE(0, 1, 3);
  // 0: scalar/column, 1: column/scalar, 2: scalar/scalar.
  auto const shape     = GENERATE(0, 1, 2);
  auto const signature = GENERATE(0, 1, 2);  // DATE + INTEGER, DATE - INTEGER, DATE - DATE.
  CAPTURE(strategy, rows, shape, signature);
  auto const date       = logical_type::make(type_id::DATE);
  auto const difference = signature == 2;
  auto const right_type = difference ? date : logical_type::make(type_id::INTEGER);
  auto const max        = std::numeric_limits<int32_t>::max();
  auto const min        = std::numeric_limits<int32_t>::min();
  std::vector<int32_t> left_values =
    difference ? std::vector<int32_t>{min, 0, max - 1} : std::vector<int32_t>{-10, 0, 11016};
  std::vector<int32_t> right_values =
    difference ? std::vector<int32_t>{max - 1, -10, min} : std::vector<int32_t>{-2, 1, 100};
  left_values.resize(rows);
  right_values.resize(rows);
  auto left      = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT32}, left_values);
  auto right     = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT32}, right_values);
  auto left_view = cudf::bit_cast(left->view(), sirius::require_cudf_type(date));
  auto right_view = cudf::bit_cast(right->view(), sirius::require_cudf_type(right_type));
  std::vector<std::unique_ptr<ast_node>> arguments;
  arguments.push_back(shape == 1 ? make_ref_typed(0, date) : make_date_const(10));
  arguments.push_back(shape == 0   ? make_ref_typed(1, right_type)
                      : difference ? make_date_const(3)
                                   : make_int_const(3));
  auto expression = make_func(signature == 0 ? sirius::function_id::add : sirius::function_id::sub,
                              std::move(arguments),
                              difference ? logical_type::make(type_id::BIGINT) : date);
  // Native construction prevents constant folding from hiding the scalar/scalar path.
  auto output =
    run_native_ast(*space, expression.get(), cudf::table_view{{left_view, right_view}}, strategy);
  auto result = output->view().column(0);
  REQUIRE(result.size() == rows);
  REQUIRE(result.null_count() == 0);
  std::vector<int64_t> expected;
  for (int row = 0; row < rows; ++row) {
    int64_t const lhs = shape == 1 ? left_values[row] : 10;
    int64_t const rhs = shape == 0 ? right_values[row] : 3;
    expected.push_back(signature == 0 ? lhs + rhs : lhs - rhs);
  }
  if (difference) {
    REQUIRE(result.type() == cudf::data_type{cudf::type_id::INT64});
    CHECK(copy_column_to_host<int64_t>(result) == expected);
  } else {
    REQUIRE(result.type() == cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
    CHECK(copy_column_to_host<int32_t>(result) ==
          std::vector<int32_t>(expected.begin(), expected.end()));
  }
}

TEST_CASE("DATE scalar broadcast preserves NULL and infinity semantics",
          "[expression_evaluator][date_arithmetic][date_scalar_broadcast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const date     = logical_type::make(type_id::DATE);
  auto const integer  = logical_type::make(type_id::INTEGER);
  auto const max      = std::numeric_limits<int32_t>::max();
  auto const min      = std::numeric_limits<int32_t>::min();
  auto stream         = cudf::get_default_stream();
  auto input          = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                         3,
                                         cudf::mask_state::ALL_VALID,
                                         stream,
                                         get_resource_ref(*space));
  std::vector<int32_t> values = {max, min, 1};
  REQUIRE(cudaMemcpy(input->mutable_view().data<int32_t>(),
                     values.data(),
                     values.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  cudf::set_null_mask(input->mutable_view().null_mask(), 2, 3, false, stream);
  input->set_null_count(1);
  auto date_view = cudf::bit_cast(input->view(), sirius::require_cudf_type(date));
  auto evaluate  = [&](std::unique_ptr<ast_node> lhs,
                      std::unique_ptr<ast_node> rhs,
                      sirius::function_id function = sirius::function_id::add) {
    std::vector<std::unique_ptr<ast_node>> arguments;
    arguments.push_back(std::move(lhs));
    arguments.push_back(std::move(rhs));
    auto expression = make_func(function, std::move(arguments), date);
    return run_native_ast(
      *space, expression.get(), cudf::table_view{{date_view, input->view()}}, strategy);
  };
  SECTION("NULL DATE suppresses offset overflow and sentinel collisions")
  {
    auto const function = GENERATE(sirius::function_id::add, sirius::function_id::sub);
    auto output         = evaluate(make_null_const(date), make_ref_typed(1, integer), function);
    CHECK(output->view().column(0).null_count() == 3);
    output = evaluate(make_null_const(date), make_int_const(max), function);
    CHECK(output->view().column(0).null_count() == 3);
  }
  SECTION("NULL INTEGER propagates for column and scalar dates")
  {
    auto output = evaluate(make_ref_typed(0, date), make_null_const(integer));
    CHECK(output->view().column(0).null_count() == 3);
    output = evaluate(make_date_const(min), make_null_const(integer));
    CHECK(output->view().column(0).null_count() == 3);
  }
  SECTION("infinity DATE ignores extreme offsets and preserves column NULLs")
  {
    auto const positive = GENERATE(true, false);
    auto const infinity = positive ? max : -max;
    auto output         = evaluate(make_date_const(infinity), make_ref_typed(1, integer));
    auto result         = output->view().column(0);
    CHECK(copy_valids_to_host(result) == std::vector<bool>{true, true, false});
    auto actual = copy_column_to_host<int32_t>(result);
    CHECK(actual[0] == infinity);
    CHECK(actual[1] == infinity);
    output = evaluate(make_date_const(infinity), make_int_const(min), sirius::function_id::sub);
    CHECK(output->view().column(0).null_count() == 0);
    CHECK(copy_column_to_host<int32_t>(output->view().column(0)) ==
          std::vector<int32_t>(3, infinity));
  }
}

namespace {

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

std::unique_ptr<sirius::ast::node> make_negate(std::unique_ptr<sirius::ast::node> operand,
                                               sirius::logical_type type)
{
  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(std::move(operand));
  return make_func(sirius::function_id::negate, std::move(args), type);
}

// Negate a column of logical type @p type held in carrier rows @p rows, and check the payload and
// validity of every row against DuckDB's -x. Each NULL row hides the carrier's minimum, which the
// overflow check must ignore.
template <typename Rep>
void check_negation(memory_space& space,
                    sirius::logical_type const& type,
                    cudf::data_type carrier,
                    std::vector<std::optional<Rep>> const& rows,
                    exp_strategy_enum strategy)
{
  auto col  = make_nullable_rep_column<Rep>(space, carrier, rows, std::numeric_limits<Rep>::min());
  auto expr = make_negate(make_ref_typed(0, type), type);
  auto out  = run_native_ast(space, expr.get(), cudf::table_view{{col->view()}}, strategy);
  auto const result = out->view().column(0);
  REQUIRE(result.type() == sirius::get_cudf_type(type));
  auto const valids = copy_valids_to_host(result);
  REQUIRE(valids.size() == rows.size());
  auto const check = [&]<typename Out>() {
    auto const values = copy_column_to_host<Out>(result);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      CAPTURE(i);
      REQUIRE(valids[i] == rows[i].has_value());
      if (rows[i]) { REQUIRE(values[i] == -static_cast<Out>(*rows[i])); }
    }
  };
  // A narrowed carrier is restored to the logical type's representation before negation.
  if (cudf::size_of(result.type()) == sizeof(Rep)) {
    check.template operator()<Rep>();
  } else {
    REQUIRE(result.type().id() == cudf::type_id::INT32);
    check.template operator()<int32_t>();
  }
}

}  // namespace

TEST_CASE("negate matches DuckDB on signed integers and DECIMAL", "[expression_evaluator][negate]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  CAPTURE(strategy);
  SECTION("TINYINT")
  {
    check_negation<int8_t>(*space,
                           logical_type::make(type_id::TINYINT),
                           cudf::data_type{cudf::type_id::INT8},
                           {5, -7, 127, -127, 0, std::nullopt},
                           strategy);
  }
  SECTION("SMALLINT")
  {
    check_negation<int16_t>(*space,
                            logical_type::make(type_id::SMALLINT),
                            cudf::data_type{cudf::type_id::INT16},
                            {5, -7, 32767, -32767, 0, std::nullopt},
                            strategy);
  }
  SECTION("INTEGER")
  {
    check_negation<int32_t>(*space,
                            logical_type::make(type_id::INTEGER),
                            cudf::data_type{cudf::type_id::INT32},
                            {5, -7, 2147483647, -2147483647, 0, std::nullopt},
                            strategy);
  }
  SECTION("BIGINT")
  {
    auto const max = std::numeric_limits<int64_t>::max();
    check_negation<int64_t>(*space,
                            logical_type::make(type_id::BIGINT),
                            cudf::data_type{cudf::type_id::INT64},
                            {5, -7, max, -max, 0, std::nullopt},
                            strategy);
  }
  SECTION("INTEGER on a narrowed INT8 carrier")
  {
    // -128 is the carrier's minimum, not the INTEGER's, so its negation fits.
    check_negation<int8_t>(*space,
                           logical_type::make(type_id::INTEGER),
                           cudf::data_type{cudf::type_id::INT8},
                           {-128, 127, 0, std::nullopt},
                           strategy);
  }
  SECTION("DECIMAL32")
  {
    check_negation<int32_t>(*space,
                            logical_type::make_decimal(9, 2),
                            cudf::data_type{cudf::type_id::DECIMAL32, numeric::scale_type{-2}},
                            {1234, -1, 999999999, -999999999, 0, std::nullopt},
                            strategy);
  }
  SECTION("DECIMAL64")
  {
    check_negation<int64_t>(*space,
                            logical_type::make_decimal(18, 4),
                            cudf::data_type{cudf::type_id::DECIMAL64, numeric::scale_type{-4}},
                            {1234, -1, 999999999999999999, -999999999999999999, 0, std::nullopt},
                            strategy);
  }
  SECTION("DECIMAL128")
  {
    // 10^38 - 1, the largest DECIMAL(38, s) payload.
    __int128_t const max38 =
      static_cast<__int128_t>(10000000000000000000ULL) * 10000000000000000000ULL - 1;
    check_negation<__int128_t>(*space,
                               logical_type::make_decimal(38, 9),
                               cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-9}},
                               {1234, -1, max38, -max38, 0, std::nullopt},
                               strategy);
  }
}

TEST_CASE("negate matches DuckDB on FLOAT and DOUBLE including signed zero",
          "[expression_evaluator][negate]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  CAPTURE(strategy);
  auto const type                         = logical_type::make(type_id::DOUBLE);
  std::vector<std::optional<double>> rows = {
    2.5, -0.0, 0.0, std::numeric_limits<double>::infinity(), -1e300, std::nullopt};
  auto col =
    make_nullable_rep_column<double>(*space, cudf::data_type{cudf::type_id::FLOAT64}, rows, 0.0);
  auto expr         = make_negate(make_ref_typed(0, type), type);
  auto out          = run_native_ast(*space, expr.get(), cudf::table_view{{col->view()}}, strategy);
  auto const values = copy_column_to_host<double>(out->view().column(0));
  auto const valids = copy_valids_to_host(out->view().column(0));
  for (std::size_t i = 0; i < rows.size(); ++i) {
    CAPTURE(i);
    REQUIRE(valids[i] == rows[i].has_value());
    if (rows[i]) {
      REQUIRE(values[i] == -*rows[i]);
      REQUIRE(std::signbit(values[i]) != std::signbit(*rows[i]));
    }
  }

  auto const float_type = logical_type::make(type_id::FLOAT);
  auto float_col        = make_nullable_rep_column<float>(
    *space, cudf::data_type{cudf::type_id::FLOAT32}, {1.5F, 0.0F, std::nullopt}, 0.0F);
  auto float_expr = make_negate(make_ref_typed(0, float_type), float_type);
  auto float_out =
    run_native_ast(*space, float_expr.get(), cudf::table_view{{float_col->view()}}, strategy);
  auto const float_values = copy_column_to_host<float>(float_out->view().column(0));
  REQUIRE(float_values[0] == -1.5F);
  REQUIRE(std::signbit(float_values[1]));
}

TEST_CASE("negate composes inside arithmetic and with itself", "[expression_evaluator][negate]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  CAPTURE(strategy);
  auto const integer = logical_type::make(type_id::INTEGER);
  auto col           = make_nullable_rep_column<int32_t>(
    *space, cudf::data_type{cudf::type_id::INT32}, {3, -4, 0, std::nullopt}, 0);
  auto const input   = cudf::table_view{{col->view()}};
  auto const leading = [](std::vector<int32_t> const& values) {
    return std::vector<int32_t>(values.begin(), values.begin() + 3);
  };

  // -(x * 2) + 1: an AST tree with a negation breaker inside it.
  std::vector<std::unique_ptr<sirius::ast::node>> mul_args;
  mul_args.push_back(make_ref_typed(0, integer));
  mul_args.push_back(make_int_const(2));
  std::vector<std::unique_ptr<sirius::ast::node>> add_args;
  add_args.push_back(
    make_negate(make_func(sirius::function_id::mul, std::move(mul_args), integer), integer));
  add_args.push_back(make_int_const(1));
  auto shifted = make_func(sirius::function_id::add, std::move(add_args), integer);
  auto out     = run_native_ast(*space, shifted.get(), input, strategy);
  REQUIRE(leading(copy_column_to_host<int32_t>(out->view().column(0))) ==
          std::vector<int32_t>{-5, 9, 1});
  REQUIRE(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, true, true, false});

  // - -x
  auto twice     = make_negate(make_negate(make_ref_typed(0, integer), integer), integer);
  auto twice_out = run_native_ast(*space, twice.get(), input, strategy);
  REQUIRE(leading(copy_column_to_host<int32_t>(twice_out->view().column(0))) ==
          std::vector<int32_t>{3, -4, 0});

  // A constant operand DuckDB did not fold broadcasts to every row.
  auto constant     = make_negate(make_int_const(5), integer);
  auto constant_out = run_native_ast(*space, constant.get(), input, strategy);
  REQUIRE(copy_column_to_host<int32_t>(constant_out->view().column(0)) ==
          std::vector<int32_t>(4, -5));
}

TEST_CASE("negate of a signed integer minimum raises like DuckDB", "[expression_evaluator][negate]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  CAPTURE(strategy);
  auto const run = [&]<typename Rep>(type_id type, cudf::type_id carrier) {
    auto const logical = logical_type::make(type);
    auto col =
      make_nullable_rep_column<Rep>(*space,
                                    cudf::data_type{carrier},
                                    {Rep{1}, std::numeric_limits<Rep>::min(), std::nullopt},
                                    Rep{0});
    auto expr = make_negate(make_ref_typed(0, logical), logical);
    REQUIRE_THROWS_WITH(
      run_native_ast(*space, expr.get(), cudf::table_view{{col->view()}}, strategy),
      Catch::Matchers::ContainsSubstring("Overflow in negation of numeric value!"));
  };
  run.template operator()<int8_t>(type_id::TINYINT, cudf::type_id::INT8);
  run.template operator()<int16_t>(type_id::SMALLINT, cudf::type_id::INT16);
  run.template operator()<int32_t>(type_id::INTEGER, cudf::type_id::INT32);
  run.template operator()<int64_t>(type_id::BIGINT, cudf::type_id::INT64);
}

TEMPLATE_TEST_CASE("integer to VARCHAR preserves values and validity",
                   "[expression_evaluator][integer_varchar_cast]",
                   int8_t,
                   int16_t,
                   int32_t,
                   int64_t,
                   uint8_t,
                   uint16_t,
                   uint32_t,
                   uint64_t)
{
  auto* space         = get_default_gpu_space();
  auto mr             = get_resource_ref(*space);
  auto stream         = cudf::get_default_stream();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const try_cast = GENERATE(false, true);
  auto const type     = cudf::data_type{cudf::type_to_id<TestType>()};
  std::vector<TestType> const values{
    42, std::numeric_limits<TestType>::lowest(), 0, std::numeric_limits<TestType>::max(), 9};
  auto input =
    cudf::make_numeric_column(type, values.size(), cudf::mask_state::ALL_VALID, stream, mr);
  REQUIRE(cudaMemcpyAsync(input->mutable_view().template data<TestType>(),
                          values.data(),
                          values.size() * sizeof(TestType),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  cudf::set_null_mask(input->mutable_view().null_mask(), 4, 5, false, stream);
  input->set_null_count(1);
  auto expr = make_cast(make_ref(0), logical_type::make(type_id::VARCHAR), try_cast);
  exp_executor evaluator(*expr, mr, stream, sirius::expression_query_policy{strategy}, 1);

  auto check = [&](cudf::column_view view,
                   std::vector<std::string> const& expected,
                   std::vector<bool> const& valid) {
    auto output = evaluator.evaluate(cudf::table_view{{view}});
    REQUIRE(output->num_columns() == 1);
    REQUIRE(output->view().column(0).type().id() == cudf::type_id::STRING);
    REQUIRE(copy_string_column_to_host(output->view().column(0)) == expected);
    REQUIRE(copy_valids_to_host(output->view().column(0)) == valid);
  };
  auto const low  = std::to_string(values[1]);
  auto const high = std::to_string(values[3]);
  check(input->view(), {"42", low, "0", high, ""}, {true, true, true, true, false});
  check(cudf::slice(input->view(), {1, 5}, stream).front(),
        {low, "0", high, ""},
        {true, true, true, false});
  check(cudf::slice(input->view(), {4, 5}, stream).front(), {""}, {false});
  auto empty = cudf::make_empty_column(type);
  check(empty->view(), {}, {});
}

TEMPLATE_TEST_CASE("integer to VARCHAR composes with OR and LIKE and broadcasts constants",
                   "[expression_evaluator][integer_varchar_cast]",
                   mat_strategy,
                   ast_interpret_strategy,
                   ast_jit_strategy)
{
  auto* space        = get_default_gpu_space();
  auto const integer = logical_type::make(type_id::INTEGER);
  auto const varchar = logical_type::make(type_id::VARCHAR);
  auto input         = make_two_int32_batch_with_nulls(*space,
                                                       {50, 51, 52, 53, 54, 50},
                                                       {true, true, true, true, true, true},
                                                       {1, 9, 19, 2, 0, 0},
                                                       {true, true, true, true, false, false});
  std::vector<std::unique_ptr<ast_node>> like_args;
  like_args.push_back(make_cast(make_ref_typed(1, integer), varchar, false));
  like_args.push_back(make_str_const("%9%"));
  std::vector<std::unique_ptr<ast_node>> disjuncts;
  disjuncts.push_back(
    make_cmp(sirius::comparison_type::equal, make_ref_typed(0, integer), make_int_const(50)));
  disjuncts.push_back(make_func(
    sirius::function_id::like, std::move(like_args), logical_type::make(type_id::BOOLEAN)));
  auto predicate = make_conj(sirius::ast::conjunction::kind::op_or, std::move(disjuncts));
  auto [in_batch, out_batch, iv, ov] =
    run_select(*space, input, std::move(predicate), TestType::value);
  REQUIRE(copy_column_to_host<int32_t>(ov.column(0)) == std::vector<int32_t>{50, 51, 52, 50});

  for (auto const rows : {0, 1, 7}) {
    CAPTURE(rows);
    auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                            rows,
                                            cudf::mask_state::UNALLOCATED,
                                            cudf::get_default_stream(),
                                            get_resource_ref(*space));
    std::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_cast(make_int_const(-42), varchar, false));
    exprs.push_back(make_cast(make_null_const(integer), varchar, true));
    std::vector<ast_node const*> expressions;
    for (auto const& expr : exprs) {
      expressions.push_back(expr.get());
    }
    exp_executor evaluator(expressions,
                           get_resource_ref(*space),
                           cudf::get_default_stream(),
                           sirius::expression_query_policy{TestType::value},
                           1);
    auto output = evaluator.evaluate(cudf::table_view{{column->view()}});
    REQUIRE(output->num_rows() == rows);
    REQUIRE(copy_string_column_to_host(output->view().column(0)) ==
            std::vector<std::string>(rows, "-42"));
    REQUIRE(output->view().column(0).null_count() == 0);
    REQUIRE(output->view().column(1).null_count() == rows);
  }
}

TEST_CASE("Floating comparisons order NaN above infinity and preserve NULL",
          "[expression_evaluator][nan_comparison]")
{
  auto& space   = *get_default_gpu_space();
  auto strategy = GENERATE(
    exp_strategy_enum::MATERIALIZE, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto single_precision = GENERATE(false, true);
  auto const inf        = std::numeric_limits<double>::infinity();
  std::vector<double> domain{-inf, -1, 0, inf, std::numeric_limits<double>::quiet_NaN(), 0};
  std::vector<double> left, right;
  for (auto a : domain)
    for (auto b : domain) {
      left.push_back(a);
      right.push_back(b);
    }
  auto make_column = [&](std::vector<double> const& values, bool lhs) {
    auto col    = single_precision
                    ? make_carrier_column(space,
                                       cudf::data_type{cudf::type_id::FLOAT32},
                                       std::vector<float>(values.begin(), values.end()))
                    : make_carrier_column(space, cudf::data_type{cudf::type_id::FLOAT64}, values);
    auto stream = cudf::get_default_stream();
    auto mask   = cudf::create_null_mask(
      values.size(), cudf::mask_state::ALL_VALID, stream, get_resource_ref(space));
    for (size_t i = 0; i < values.size(); ++i) {
      if ((lhs ? i / domain.size() : i % domain.size()) == domain.size() - 1)
        cudf::set_null_mask(static_cast<cudf::bitmask_type*>(mask.data()), i, i + 1, false, stream);
    }
    col->set_null_mask(std::move(mask), domain.size());
    return col;
  };
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_column(left, true));
  columns.push_back(make_column(right, false));
  auto input = make_batch_from_columns(space, std::move(columns));
  auto type  = logical_type::make(single_precision ? type_id::FLOAT : type_id::DOUBLE);
  using cmp  = sirius::comparison_type;
  std::vector<cmp> comparisons{cmp::equal,
                               cmp::not_equal,
                               cmp::gt,
                               cmp::ge,
                               cmp::lt,
                               cmp::le,
                               cmp::distinct_from,
                               cmp::not_distinct_from};
  duckdb::vector<std::unique_ptr<ast_node>> nodes;
  for (auto comparison : comparisons)
    nodes.push_back(make_cmp(comparison, make_ref_typed(0, type), make_ref_typed(1, type)));
  exp_executor executor(nodes,
                        get_resource_ref(space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{strategy});
  auto output = executor.evaluate(sirius::get_cudf_table_view(*input));
  REQUIRE(output != nullptr);
  CHECK((executor.ast_jit_evaluation_count_for_testing() > 0) ==
        (strategy == exp_strategy_enum::AST_JIT));
  for (size_t c = 0; c < comparisons.size(); ++c) {
    auto values = copy_column_to_host<int8_t>(output->view().column(c));
    auto valid  = copy_valids_to_host(output->view().column(c));
    for (size_t i = 0; i < left.size(); ++i) {
      CAPTURE(strategy, single_precision, c, i);
      bool ln   = i / domain.size() == domain.size() - 1;
      bool rn   = i % domain.size() == domain.size() - 1;
      bool safe = c >= 6;
      REQUIRE(valid[i] == (safe || (!ln && !rn)));
      if (!valid[i]) continue;
      bool equal      = (std::isnan(left[i]) && std::isnan(right[i])) || left[i] == right[i];
      bool less       = (!std::isnan(left[i]) && std::isnan(right[i])) || left[i] < right[i];
      bool greater    = (!std::isnan(right[i]) && std::isnan(left[i])) || left[i] > right[i];
      bool null_equal = (ln || rn) ? (ln && rn) : equal;
      std::vector<bool> expected{
        equal, !equal, greater, greater || equal, less, less || equal, !null_equal, null_equal};
      REQUIRE(bool(values[i]) == expected[c]);
    }
  }
}

TEST_CASE("AST_JIT keeps non-null inputs non-null on batches spanning several grid strides",
          "[expression_evaluator][ast_jit]")
{
  auto& space = *get_default_gpu_space();
  // Row counts that are not a multiple of 32 and exceed the resident grid make one warp diverge
  // across grid-stride iterations in cuDF < 26.12's null-aware JIT kernel.
  auto const rows = GENERATE(100, 4'000'000, 1'000'003, 2'000'029, 4'000'003);
  std::vector<int32_t> left(rows), right(rows);
  for (int i = 0; i < rows; ++i) {
    left[i]  = static_cast<int32_t>((int64_t{i} * 7919) % 2000);
    right[i] = static_cast<int32_t>((int64_t{i} * 104729) % 2000);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_carrier_column(space, cudf::data_type{cudf::type_id::INT32}, left));
  columns.push_back(make_carrier_column(space, cudf::data_type{cudf::type_id::INT32}, right));
  auto input = make_batch_from_columns(space, std::move(columns));
  auto type  = logical_type::make(type_id::INTEGER);
  // AND lowers to NULL_LOGICAL_AND, which makes cuDF generate its null-aware JIT kernel.
  std::vector<std::unique_ptr<ast_node>> comparisons;
  comparisons.push_back(
    make_cmp(sirius::comparison_type::gt, make_ref_typed(0, type), make_ref_typed(1, type)));
  comparisons.push_back(
    make_cmp(sirius::comparison_type::ge, make_ref_typed(0, type), make_ref_typed(1, type)));
  auto node = make_conj(sirius::ast::conjunction::kind::op_and, std::move(comparisons));
  exp_executor executor(*node,
                        get_resource_ref(space),
                        cudf::get_default_stream(),
                        sirius::expression_query_policy{exp_strategy_enum::AST_JIT});
  auto output = executor.evaluate(sirius::get_cudf_table_view(*input));
  REQUIRE(output != nullptr);
  CAPTURE(rows);
  CHECK(executor.ast_jit_evaluation_count_for_testing() > 0);
  REQUIRE(output->view().column(0).size() == rows);
  REQUIRE(output->view().column(0).null_count() == 0);
  auto values = copy_column_to_host<int8_t>(output->view().column(0));
  for (int i = 0; i < rows; ++i) {
    if (bool(values[i]) != (left[i] > right[i])) {
      CAPTURE(i);
      REQUIRE(bool(values[i]) == (left[i] > right[i]));
    }
  }
}

TEMPLATE_TEST_CASE("BETWEEN and NOT BETWEEN preserve three-valued logic with column bounds",
                   "[expression_evaluator][between][null_logic]",
                   int32_t,
                   float,
                   double)
{
  auto& space         = *get_default_gpu_space();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const negated  = GENERATE(false, true);
  auto const type     = logical_type::make(std::is_same_v<TestType, int32_t> ? type_id::INTEGER
                                       : std::is_same_v<TestType, float> ? type_id::FLOAT
                                                                         : type_id::DOUBLE);
  struct between_case {
    std::optional<TestType> input, lower, upper;
    std::optional<bool> expected;
  };
  std::vector<between_case> cases{{2, std::nullopt, 1, false},
                                  {2, 3, std::nullopt, false},
                                  {2, std::nullopt, 3, std::nullopt},
                                  {2, 1, std::nullopt, std::nullopt},
                                  {2, std::nullopt, std::nullopt, std::nullopt},
                                  {std::nullopt, 1, 3, std::nullopt},
                                  {2, 1, 3, true},
                                  {2, 3, 1, false},
                                  {2, 2, 2, true}};
  if constexpr (std::is_floating_point_v<TestType>) {
    auto const nan = std::numeric_limits<TestType>::quiet_NaN();
    auto const inf = std::numeric_limits<TestType>::infinity();
    cases.insert(cases.end(),
                 {{nan, 0, nan, true},
                  {inf, 0, nan, true},
                  {nan, 0, inf, false},
                  {2, nan, std::nullopt, false},
                  {2, std::nullopt, nan, std::nullopt},
                  {nan, std::nullopt, inf, false},
                  {nan, nan, nan, true},
                  {-inf, -inf, inf, true}});
  }
  std::vector<std::optional<TestType>> inputs, lowers, uppers;
  for (auto const& row : cases) {
    inputs.push_back(row.input);
    lowers.push_back(row.lower);
    uppers.push_back(row.upper);
  }
  auto const carrier = sirius::require_cudf_type(type);
  auto input         = make_nullable_rep_column<TestType>(space, carrier, inputs, TestType{0});
  auto lower         = make_nullable_rep_column<TestType>(space, carrier, lowers, TestType{0});
  auto upper         = make_nullable_rep_column<TestType>(space, carrier, uppers, TestType{0});
  // Use column bounds so neither DuckDB constant folding nor scalar-only handling hides NULLs.
  auto expr = make_between(
    make_ref_typed(0, type), make_ref_typed(1, type), make_ref_typed(2, type), true, true);
  if (negated) expr = make_unary(sirius::ast::unary_op::kind::op_not, std::move(expr));
  exp_executor evaluator(*expr,
                         get_resource_ref(space),
                         cudf::get_default_stream(),
                         sirius::expression_query_policy{strategy},
                         1);
  auto output = evaluator.evaluate(cudf::table_view{{input->view(), lower->view(), upper->view()}});
  auto const values = copy_column_to_host<int8_t>(output->view().column(0));
  auto const valid  = copy_valids_to_host(output->view().column(0));
  REQUIRE(values.size() == cases.size());
  for (size_t i = 0; i < cases.size(); ++i) {
    CAPTURE(strategy, negated, i);
    auto const expected = cases[i].expected;
    REQUIRE(valid[i] == expected.has_value());
    if (expected) CHECK(bool(values[i]) == (negated ? !*expected : *expected));
  }
}

TEMPLATE_TEST_CASE("Floating IN and NOT IN distinguish NaN matches from NULL nonmatches",
                   "[expression_evaluator][in_list][nan_comparison][null_logic]",
                   float,
                   double)
{
  auto& space         = *get_default_gpu_space();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const negated  = GENERATE(false, true);
  auto const null_first   = GENERATE(false, true);
  auto const finite_match = GENERATE(false, true);
  auto const type =
    logical_type::make(std::is_same_v<TestType, float> ? type_id::FLOAT : type_id::DOUBLE);
  auto const nan = std::numeric_limits<TestType>::quiet_NaN();
  auto const inf = std::numeric_limits<TestType>::infinity();
  std::vector<std::optional<TestType>> const probes{
    nan, -nan, -inf, inf, -TestType{0}, TestType{0}, TestType{1}, TestType{2}, std::nullopt};
  // Hide a NaN under the NULL probe: validity must take precedence over the payload.
  auto input =
    make_nullable_rep_column<TestType>(space, sirius::require_cudf_type(type), probes, nan);
  auto constant = [&](TestType value) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{value}, type});
  };
  std::vector<std::unique_ptr<ast_node>> list;
  if (null_first) list.push_back(make_null_const(type));
  list.push_back(constant(nan));
  if (finite_match) list.push_back(constant(TestType{1}));
  if (!null_first) list.push_back(make_null_const(type));
  auto expr = make_in(make_ref_typed(0, type), std::move(list), negated);
  exp_executor evaluator(*expr,
                         get_resource_ref(space),
                         cudf::get_default_stream(),
                         sirius::expression_query_policy{strategy},
                         1);
  auto output       = evaluator.evaluate(cudf::table_view{{input->view()}});
  auto const values = copy_column_to_host<int8_t>(output->view().column(0));
  auto const valid  = copy_valids_to_host(output->view().column(0));
  REQUIRE(values.size() == probes.size());
  for (size_t i = 0; i < probes.size(); ++i) {
    CAPTURE(strategy, negated, null_first, finite_match, i);
    // A match wins over the NULL list entry. Every nonmatch is UNKNOWN, even for NOT IN.
    bool const matches = probes[i] && (std::isnan(*probes[i]) || (finite_match && *probes[i] == 1));
    REQUIRE(valid[i] == matches);
    if (matches) CHECK(bool(values[i]) == !negated);
  }
}

TEMPLATE_TEST_CASE("MATERIALIZE floating constant IN lists preserve membership semantics at scale",
                   "[expression_evaluator][in_list][nan_comparison][constant_in]",
                   float,
                   double)
{
  auto& space             = *get_default_gpu_space();
  auto const length       = GENERATE(1, 2048);
  auto const include_nan  = GENERATE(false, true);
  auto const include_null = GENERATE(false, true);
  auto const negated      = GENERATE(false, true);
  auto const type =
    logical_type::make(std::is_same_v<TestType, float> ? type_id::FLOAT : type_id::DOUBLE);
  auto const carrier    = sirius::require_cudf_type(type);
  auto nan_with_payload = [](char const* payload) -> TestType {
    if constexpr (std::is_same_v<TestType, float>)
      return std::nanf(payload);
    else
      return std::nan(payload);
  };
  auto const nan       = nan_with_payload("1");
  auto const other_nan = nan_with_payload("2");
  auto const inf       = std::numeric_limits<TestType>::infinity();
  std::vector<std::optional<TestType>> const probes{nan,
                                                    other_nan,
                                                    -nan,
                                                    -TestType{0},
                                                    TestType{0},
                                                    TestType{1},
                                                    TestType{-1},
                                                    inf,
                                                    -inf,
                                                    TestType(length - 1),
                                                    TestType(length),
                                                    std::nullopt};
  auto input    = make_nullable_rep_column<TestType>(space, carrier, probes, nan);
  auto constant = [&](TestType value) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{value}, type});
  };
  std::vector<std::unique_ptr<ast_node>> list;
  for (int i = 0; i < length; ++i)
    list.push_back(constant(TestType(i)));
  if (include_nan) list.push_back(constant(nan));
  if (include_null) list.push_back(make_null_const(type));
  auto expr = make_in(make_ref_typed(0, type), std::move(list), negated);
  exp_executor evaluator(*expr,
                         get_resource_ref(space),
                         cudf::get_default_stream(),
                         sirius::expression_query_policy{MAT},
                         1);
  auto check = [&](cudf::column_view view, size_t offset) {
    auto output       = evaluator.evaluate(cudf::table_view{{view}});
    auto const values = copy_column_to_host<int8_t>(output->view().column(0));
    auto const valid  = copy_valids_to_host(output->view().column(0));
    REQUIRE(values.size() == size_t(view.size()));
    for (size_t i = 0; i < values.size(); ++i) {
      CAPTURE(length, include_nan, include_null, negated, offset, i);
      auto const probe = probes[i + offset];
      bool const matches =
        probe && (std::isnan(*probe) ? include_nan : *probe >= 0 && *probe < length);
      bool const expected_valid = probe.has_value() && (matches || !include_null);
      REQUIRE(valid[i] == expected_valid);
      if (expected_valid) CHECK(bool(values[i]) == (negated ? !matches : matches));
    }
  };
  check(input->view(), 0);
  check(cudf::slice(input->view(), {1, int32_t(probes.size())}, cudf::get_default_stream()).front(),
        1);
  auto empty = cudf::make_empty_column(carrier);
  check(empty->view(), 0);
}

TEMPLATE_TEST_CASE("MATERIALIZE floating IN with column entries retains NaN and NULL semantics",
                   "[expression_evaluator][in_list][nan_comparison]",
                   float,
                   double)
{
  auto& space        = *get_default_gpu_space();
  auto const negated = GENERATE(false, true);
  auto const type =
    logical_type::make(std::is_same_v<TestType, float> ? type_id::FLOAT : type_id::DOUBLE);
  auto const carrier = sirius::require_cudf_type(type);
  auto const nan     = std::numeric_limits<TestType>::quiet_NaN();
  auto input =
    make_nullable_rep_column<TestType>(space, carrier, {nan, 1, 2, 3, std::nullopt}, nan);
  auto item = make_nullable_rep_column<TestType>(
    space, carrier, {std::nullopt, 1, std::nullopt, 4, nan}, nan);
  std::vector<std::unique_ptr<ast_node>> list;
  list.push_back(make_ref_typed(1, type));
  list.push_back(std::make_unique<ast_node>(sirius::ast::constant{sirius::value{nan}, type}));
  auto expr = make_in(make_ref_typed(0, type), std::move(list), negated);
  exp_executor evaluator(*expr,
                         get_resource_ref(space),
                         cudf::get_default_stream(),
                         sirius::expression_query_policy{MAT},
                         1);
  auto output       = evaluator.evaluate(cudf::table_view{{input->view(), item->view()}});
  auto const values = copy_column_to_host<int8_t>(output->view().column(0));
  REQUIRE(copy_valids_to_host(output->view().column(0)) ==
          std::vector<bool>{true, true, false, true, false});
  CHECK(bool(values[0]) == !negated);
  CHECK(bool(values[1]) == !negated);
  CHECK(bool(values[3]) == negated);
}

TEMPLATE_TEST_CASE("MATERIALIZE floating IN with only NULL constants returns NULL",
                   "[expression_evaluator][in_list][constant_in][null_logic]",
                   float,
                   double)
{
  auto& space        = *get_default_gpu_space();
  auto const negated = GENERATE(false, true);
  auto const type =
    logical_type::make(std::is_same_v<TestType, float> ? type_id::FLOAT : type_id::DOUBLE);
  auto const nan = std::numeric_limits<TestType>::quiet_NaN();
  auto input     = make_nullable_rep_column<TestType>(
    space, sirius::require_cudf_type(type), {nan, 1, std::nullopt}, nan);
  std::vector<std::unique_ptr<ast_node>> list;
  list.push_back(make_null_const(type));
  list.push_back(make_null_const(type));
  auto expr = make_in(make_ref_typed(0, type), std::move(list), negated);
  exp_executor evaluator(*expr,
                         get_resource_ref(space),
                         cudf::get_default_stream(),
                         sirius::expression_query_policy{MAT},
                         1);
  auto output = evaluator.evaluate(cudf::table_view{{input->view()}});
  REQUIRE(output->num_rows() == 3);
  REQUIRE(copy_valids_to_host(output->view().column(0)) == std::vector<bool>{false, false, false});
}

TEST_CASE("list_transform only evaluates elements in the input slice",
          "[expression_evaluator][list]")
{
  auto& space       = *get_default_gpu_space();
  auto const mr     = get_resource_ref(space);
  auto const stream = cudf::get_default_stream();
  auto const i32    = cudf::data_type{cudf::type_id::INT32};
  auto input =
    cudf::make_lists_column(2,
                            make_carrier_column<int32_t>(space, i32, {0, 2, 3}),
                            make_carrier_column<int32_t>(space, i32, {10, 11, 20}),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));

  auto const list_type = sirius::logical_type::make(sirius::type_id::LIST);
  auto const int_type  = sirius::logical_type::make(sirius::type_id::INTEGER);
  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{0, list_type}));
  args.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{0, int_type}));
  sirius::ast::node expr{
    sirius::ast::function_call{sirius::function_id::list_transform, std::move(args), list_type}};
  auto [begin, end, expected] =
    GENERATE(table<int, int, std::vector<int32_t>>({{0, 0, {}}, {0, 1, {10, 11}}, {1, 2, {20}}}));
  auto const slice = cudf::slice(input->view(), {begin, end}, stream).front();
  sirius::expression_evaluator evaluator{expr, mr, stream};
  auto const output = evaluator.evaluate(cudf::table_view{{slice}});
  auto const lists  = cudf::lists_column_view{output->view().column(0)};
  CHECK(lists.size() == end - begin);
  CHECK(copy_column_to_host<int32_t>(lists.parent().child(1)) == expected);
}

// TPC-DS q8 filters on a 400-entry string IN list. Lowered to a comparison chain, every entry is a
// separate input of the cuDF JIT kernel, which NVRTC fails to compile.
TEMPLATE_TEST_CASE("Long constant IN lists preserve membership semantics under every strategy",
                   "[expression_evaluator][in_list][constant_in][null_logic][large_in_list]",
                   int32_t,
                   double,
                   std::string)
{
  auto& space         = *get_default_gpu_space();
  auto mr             = get_resource_ref(space);
  auto stream         = cudf::get_default_stream();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const length   = GENERATE(
    exp_executor::max_ast_in_list_size, exp_executor::max_ast_in_list_size + 1, std::size_t{400});
  auto const include_null = GENERATE(false, true);
  auto const negated      = GENERATE(false, true);
  // Under NOT, the IN list is evaluated as an AST operand.
  auto const wrapped = GENERATE(false, true);

  constexpr bool is_string = std::is_same_v<TestType, std::string>;
  auto const type          = logical_type::make(is_string ? type_id::VARCHAR
                                       : std::is_same_v<TestType, int32_t> ? type_id::INTEGER
                                                                           : type_id::DOUBLE);
  auto to_value            = [](int key) -> TestType {
    if constexpr (is_string)
      return std::format("{:05d}", key);
    else
      return static_cast<TestType>(key);
  };
  auto constant = [&](int key) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{to_value(key)}, type});
  };

  // The list holds the keys 3 * i for i < length.
  auto const last = 3 * static_cast<int>(length - 1);
  std::vector<std::optional<int>> const probe_keys{0, 3, last, 1, -3, last + 3, std::nullopt};
  std::vector<std::unique_ptr<ast_node>> list;
  for (std::size_t i = 0; i < length; ++i)
    list.push_back(constant(3 * static_cast<int>(i)));
  if (include_null) list.push_back(make_null_const(type));
  auto expr = make_in(make_ref_typed(0, type), std::move(list), negated);
  if (wrapped) expr = make_unary(sirius::ast::unary_op::kind::op_not, std::move(expr));

  std::unique_ptr<cudf::column> input;
  if constexpr (is_string) {
    std::vector<std::unique_ptr<cudf::column>> rows;
    std::vector<cudf::column_view> row_views;
    for (auto const& key : probe_keys) {
      cudf::string_scalar scalar(key ? to_value(*key) : "", key.has_value(), stream, mr);
      rows.push_back(cudf::make_column_from_scalar(scalar, 1, stream, mr));
      row_views.push_back(rows.back()->view());
    }
    input = cudf::concatenate(row_views, stream, mr);
  } else {
    std::vector<std::optional<TestType>> rows;
    for (auto const& key : probe_keys)
      rows.push_back(key ? std::optional{to_value(*key)} : std::nullopt);
    // -0.0 equals the list entry 0.0.
    if constexpr (std::is_floating_point_v<TestType>) rows[0] = -TestType{0};
    input =
      make_nullable_rep_column<TestType>(space, sirius::require_cudf_type(type), rows, TestType{0});
  }

  exp_executor evaluator(*expr, mr, stream, sirius::expression_query_policy{strategy}, 1);
  auto output       = evaluator.evaluate(cudf::table_view{{input->view()}});
  auto const values = copy_column_to_host<int8_t>(output->view().column(0));
  auto const valid  = copy_valids_to_host(output->view().column(0));
  REQUIRE(values.size() == probe_keys.size());
  for (std::size_t i = 0; i < probe_keys.size(); ++i) {
    CAPTURE(strategy, length, include_null, negated, wrapped, i);
    auto const key     = probe_keys[i];
    bool const matches = key && *key >= 0 && *key <= last && *key % 3 == 0;
    // A NULL entry turns every nonmatch into NULL, for NOT IN too.
    bool const expected_valid = key.has_value() && (matches || !include_null);
    REQUIRE(valid[i] == expected_valid);
    if (expected_valid) CHECK(bool(values[i]) == (matches != negated != wrapped));
  }
}

// Short IN lists stay fused into the enclosing AST, so an OR of many of them, or one long list
// with a nonconstant entry, lowers to more inputs than NVRTC compiles into one JIT kernel.
TEST_CASE("AST_JIT splits expressions with too many operators for one kernel",
          "[expression_evaluator][in_list][large_in_list]")
{
  auto& space         = *get_default_gpu_space();
  auto mr             = get_resource_ref(space);
  auto stream         = cudf::get_default_stream();
  auto const strategy = GENERATE(MAT, exp_strategy_enum::AST_INTERPRET, exp_strategy_enum::AST_JIT);
  auto const many_lists = GENERATE(true, false);
  auto const int_type   = logical_type::make(type_id::INTEGER);
  auto constant         = [&](int v) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{v}, int_type});
  };

  // Many lists: 25 lists, list j holding 1000 * j + i for i < max_ast_in_list_size.
  // One list: 3 * i for i < 400, plus the column y.
  constexpr int lists     = 25;
  constexpr int long_list = 400;
  auto const short_list   = static_cast<int>(exp_executor::max_ast_in_list_size);
  std::unique_ptr<ast_node> expr;
  if (many_lists) {
    std::vector<std::unique_ptr<ast_node>> disjuncts;
    for (int j = 0; j < lists; ++j) {
      std::vector<std::unique_ptr<ast_node>> list;
      for (int i = 0; i < short_list; ++i)
        list.push_back(constant(1000 * j + i));
      disjuncts.push_back(make_in(make_ref_typed(0, int_type), std::move(list), false));
    }
    expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(disjuncts));
  } else {
    std::vector<std::unique_ptr<ast_node>> list;
    for (int i = 0; i < long_list; ++i)
      list.push_back(constant(3 * i));
    list.push_back(make_ref_typed(1, int_type));
    expr = make_in(make_ref_typed(0, int_type), std::move(list), false);
  }
  REQUIRE(expr->cudf_ast_op_count() > exp_executor::max_ast_jit_op_count);
  auto const matches = [&](int x, int y) {
    if (many_lists) return x >= 0 && x / 1000 < lists && x % 1000 < short_list;
    return (x >= 0 && x % 3 == 0 && x / 3 < long_list) || x == y;
  };

  std::vector<std::optional<int32_t>> const xs{
    0, 15, 16, 24015, 25000, 3, 1197, 1200, 7, std::nullopt};
  std::vector<std::optional<int32_t>> const ys{1, 1, 1, 1, 1, 1, 1, 1, 7, 5};
  auto const cudf_type = sirius::require_cudf_type(int_type);
  auto x               = make_nullable_rep_column<int32_t>(space, cudf_type, xs, 0);
  auto y               = make_nullable_rep_column<int32_t>(space, cudf_type, ys, 0);

  exp_executor evaluator(*expr, mr, stream, sirius::expression_query_policy{strategy}, 1);
  auto output       = evaluator.evaluate(cudf::table_view{{x->view(), y->view()}});
  auto const values = copy_column_to_host<int8_t>(output->view().column(0));
  auto const valid  = copy_valids_to_host(output->view().column(0));
  REQUIRE(values.size() == xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i) {
    CAPTURE(strategy, many_lists, i);
    REQUIRE(valid[i] == xs[i].has_value());
    if (xs[i]) CHECK(bool(values[i]) == matches(*xs[i], *ys[i]));
  }
  // Each short list is still fused into its own AST.
  if (strategy == exp_strategy_enum::AST_JIT && many_lists) {
    CHECK(evaluator.ast_jit_evaluation_count_for_testing() == lists);
  }
}

// cuDF's JIT cache keeps a kernel whose compilation failed and reports the failure to every later
// caller as std::future_error. The kernel's shape is unique to this test because the failure stays
// in the process-wide cache.
TEST_CASE("A cached JIT compilation failure is reported as an internal exception",
          "[expression_evaluator][ast_jit][large_in_list]")
{
  auto& space = *get_default_gpu_space();
  auto mr     = get_resource_ref(space);
  auto stream = cudf::get_default_stream();
  auto input  = make_nullable_rep_column<int64_t>(
    space, cudf::data_type{cudf::type_id::INT64}, {std::optional<int64_t>{2}, std::nullopt}, 0);

  // x = 2 OR x = 7 OR ... over 777 literals, far more kernel inputs than NVRTC compiles.
  std::vector<std::unique_ptr<cudf::numeric_scalar<int64_t>>> literals;
  cudf::ast::tree tree;
  auto const& column                 = tree.emplace<cudf::ast::column_reference>(0);
  cudf::ast::expression const* chain = nullptr;
  for (int64_t i = 0; i < 777; ++i) {
    literals.push_back(
      std::make_unique<cudf::numeric_scalar<int64_t>>(5 * i + 2, true, stream, mr));
    auto const& literal = tree.emplace<cudf::ast::literal>(*literals.back());
    auto const& equal =
      tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::EQUAL, column, literal);
    chain = chain ? &tree.emplace<cudf::ast::operation>(
                      cudf::ast::ast_operator::NULL_LOGICAL_OR, *chain, equal)
                  : &equal;
  }
  cudf::table_view const table{{input->view()}};
  REQUIRE_THROWS(sirius::cudf_compat::compute_column_jit(table, *chain, stream, mr));
  REQUIRE_THROWS_AS(sirius::cudf_compat::compute_column_jit(table, *chain, stream, mr),
                    sirius::internal_exception);
}

TEST_CASE("a constant of an unsupported scalar type names the type",
          "[expression_evaluator][constant]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto input =
    make_input_batch(*space, {cudf::data_type{cudf::type_id::INT32}}, {std::pair<int, int>{0, 9}});
  REQUIRE_THROWS_WITH(
    run_execute(*space, input, one(make_null_const(logical_type::make(type_id::STRUCT)))),
    Catch::Matchers::ContainsSubstring("Unsupported scalar type: STRUCT"));
}
