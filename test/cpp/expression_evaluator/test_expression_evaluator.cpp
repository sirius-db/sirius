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
#include "codegen/jit/kernel_cache.hpp"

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
#include <expression/ast/reference.hpp>
#include <expression/ast/unary_op.hpp>
#include <expression/function_id.hpp>
#include <expression/join_condition.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>
#include <helper/numeric_narrowing.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

// duckdb: the scalar cast operators the NVRTC cast tests use as their oracle
#include <duckdb/common/hugeint.hpp>
#include <duckdb/common/operator/cast_operators.hpp>
#include <duckdb/common/operator/decimal_cast_operators.hpp>
#include <duckdb/common/types/timestamp.hpp>
#include <duckdb/function/cast/default_casts.hpp>

// standard library
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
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
struct nvrtc_jit_strategy {
  static constexpr auto value = exp_strategy_enum::NVRTC_JIT;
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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

    auto input_ro          = input->to_read_only();
    auto& repr             = input_ro.get_data()->cast<gpu_table_representation>();
    auto expression_caches = std::make_shared<sirius::expression_query_caches>();
    exp_executor first_executor(*first_expr,
                                get_resource_ref(*space),
                                cudf::get_default_stream(),
                                sirius::expression_query_policy{strategy},
                                exp_executor::default_min_ast_size,
                                /*like_swar_fastpath=*/true,
                                expression_caches);
    exp_executor second_executor(*second_expr,
                                 get_resource_ref(*space),
                                 cudf::get_default_stream(),
                                 sirius::expression_query_policy{strategy},
                                 exp_executor::default_min_ast_size,
                                 /*like_swar_fastpath=*/true,
                                 expression_caches);

    auto first       = first_executor.select(repr.get_table_view());
    auto first_again = first_executor.select(repr.get_table_view());
    auto second      = second_executor.select(repr.get_table_view());
    REQUIRE(copy_string_column_to_host(first->view().column(0)) ==
            copy_string_column_to_host(first_again->view().column(0)));
    REQUIRE(copy_string_column_to_host(first->view().column(0)) ==
            copy_string_column_to_host(second->view().column(0)));
    REQUIRE(first_executor.like_shared_cache_lookup_count_for_testing() == 1);
    REQUIRE(second_executor.like_shared_cache_lookup_count_for_testing() == 1);
    REQUIRE(expression_caches->like_patterns.classification_count_for_testing() == 1);
  }

  SECTION("NOT LIKE fallback classification is memoized across evaluator batches")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref(0));
    children.push_back(make_str_const("%tr_1%"));
    auto expr = make_func(
      sirius::function_id::not_like, std::move(children), logical_type::make(type_id::BOOLEAN));

    auto input_ro          = input->to_read_only();
    auto& repr             = input_ro.get_data()->cast<gpu_table_representation>();
    auto expression_caches = std::make_shared<sirius::expression_query_caches>();
    exp_executor executor(*expr,
                          get_resource_ref(*space),
                          cudf::get_default_stream(),
                          sirius::expression_query_policy{strategy},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true,
                          expression_caches);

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
    REQUIRE(expression_caches->like_patterns.classification_count_for_testing() == 1);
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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

TEST_CASE("timestamp casts check microsecond overflow", "[expression_evaluator][timestamp_bounds]")
{
  auto* space            = get_default_gpu_space();
  auto const strategy    = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
  auto const seconds     = GENERATE(true, false);
  auto const source      = seconds ? sirius::type_id::TIMESTAMP_SEC : sirius::type_id::TIMESTAMP_MS;
  auto const source_type = sirius::logical_type::make(source);
  int64_t const scale    = seconds ? 1000000 : 1000;
  int64_t const max      = std::numeric_limits<int64_t>::max();
  int64_t const min      = std::numeric_limits<int64_t>::min();
  auto expr              = sirius::ast::node{sirius::ast::cast{
    make_ref_typed(0, source_type), sirius::logical_type::make(sirius::type_id::TIMESTAMP)}};
  auto stream            = cudf::get_default_stream();
  auto mr                = get_resource_ref(*space);
  auto run               = [&](std::vector<int64_t> const& ticks, bool valid = true) {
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

TEST_CASE("DATE to TIMESTAMP casts check overflow with invalid_input_exception",
          "[expression_evaluator][timestamp_bounds]")
{
  auto* space            = get_default_gpu_space();
  auto const strategy    = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
  auto const target      = GENERATE(sirius::type_id::TIMESTAMP_SEC,
                               sirius::type_id::TIMESTAMP_MS,
                               sirius::type_id::TIMESTAMP,
                               sirius::type_id::TIMESTAMP_NS);
  auto const date_type   = sirius::logical_type::make(sirius::type_id::DATE);
  auto const target_type = sirius::logical_type::make(target);
  auto expr     = sirius::ast::node{sirius::ast::cast{make_ref_typed(0, date_type), target_type}};
  auto try_expr = sirius::ast::node{
    sirius::ast::cast{make_ref_typed(0, date_type), target_type, /*try_cast=*/true}};
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Year ~300000 exceeds the microsecond-intermediate day limit (106751991 days) and the
  // nanosecond day limit (106751 days).
  int32_t const out_of_range_day = 110'000'000;
  auto col                       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
  std::vector<int32_t> days = {0, out_of_range_day};
  REQUIRE(cudaMemcpy(col->mutable_view().data<int32_t>(),
                     days.data(),
                     days.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  auto view = cudf::bit_cast(col->view(), cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});

  REQUIRE_THROWS_AS(run_native_ast(*space, &expr, cudf::table_view{{view}}, strategy),
                    sirius::invalid_input_exception);

  auto try_out = run_native_ast(*space, &try_expr, cudf::table_view{{view}}, strategy);
  REQUIRE(try_out->view().column(0).null_count() == 1);
}

TEST_CASE("abs on signed integer minimum throws invalid_input_exception",
          "[expression_evaluator][abs]")
{
  auto* space         = get_default_gpu_space();
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
  auto stream         = cudf::get_default_stream();
  auto mr             = get_resource_ref(*space);

  auto check_signed_min = [&]<typename T>(sirius::type_id logical_id, cudf::type_id physical_id) {
    auto const type = sirius::logical_type::make(logical_id);
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(make_ref_typed(0, type));
    auto expr = sirius::ast::node{
      sirius::ast::function_call{sirius::function_id::abs, std::move(args), type}};

    auto col = cudf::make_numeric_column(
      cudf::data_type{physical_id}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    std::vector<T> values = {T{-5}, std::numeric_limits<T>::lowest()};
    REQUIRE(cudaMemcpy(col->mutable_view().data<T>(),
                       values.data(),
                       values.size() * sizeof(T),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE_THROWS_AS(run_native_ast(*space, &expr, cudf::table_view{{col->view()}}, strategy),
                      sirius::invalid_input_exception);
  };

  check_signed_min.template operator()<int8_t>(sirius::type_id::TINYINT, cudf::type_id::INT8);
  check_signed_min.template operator()<int16_t>(sirius::type_id::SMALLINT, cudf::type_id::INT16);
  check_signed_min.template operator()<int32_t>(sirius::type_id::INTEGER, cudf::type_id::INT32);
  check_signed_min.template operator()<int64_t>(sirius::type_id::BIGINT, cudf::type_id::INT64);
}

TEST_CASE("subsecond extraction preserves minimum finite ticks",
          "[expression_evaluator][timestamp_bounds]")
{
  auto* space         = get_default_gpu_space();
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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

TEST_CASE("expression_evaluator_strategy - nvrtc_jit round-trip",
          "[expression_evaluator][nvrtc_jit]")
{
  sirius::expression_evaluator_strategy parsed{};
  REQUIRE(sirius::string_to_strategy("nvrtc_jit", parsed));
  CHECK(parsed == sirius::expression_evaluator_strategy::NVRTC_JIT);
  CHECK(sirius::strategy_to_string(sirius::expression_evaluator_strategy::NVRTC_JIT) ==
        "nvrtc_jit");
}

TEST_CASE("nvrtc_jit - Carrier Restoration inline in registers without temporary cast columns",
          "[expression_evaluator][nvrtc_jit][compressed_materialization]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: INT16 physical carrier with BIGINT logical type
  std::vector<int16_t> int16_vals = {-32000, -1, 0, 42, 32000};
  auto col0                       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, 5, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col0->mutable_view().data<int16_t>(),
                     int16_vals.data(),
                     int16_vals.size() * sizeof(int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  // Column 1: DECIMAL32(scale=-2) physical carrier with DECIMAL(15, 2) (DECIMAL64) logical type
  std::vector<int32_t> dec32_vals = {-99999, 0, 12345, 500, -1};
  auto col1                       = cudf::make_fixed_point_column(
    cudf::data_type{cudf::type_id::DECIMAL32, -2}, 5, cudf::mask_state::ALL_VALID, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<int32_t>(),
                     dec32_vals.data(),
                     dec32_vals.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  cudf::set_null_mask(col1->mutable_view().null_mask(), 2, 3, false, stream);
  col1->set_null_count(1);

  // Column 2: INT16 physical carrier with DATE (TIMESTAMP_DAYS) logical type
  std::vector<int16_t> date_vals = {-1000, 0, 18000, 19500, 20000};
  auto col2                      = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, 5, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col2->mutable_view().data<int16_t>(),
                     date_vals.data(),
                     date_vals.size() * sizeof(int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto const dec64_type  = logical_type::make_decimal(15, 2);
  auto const date_type   = logical_type::make(type_id::DATE);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_ref_typed(0, bigint_type));
  exprs.push_back(make_ref_typed(1, dec64_type));
  exprs.push_back(make_ref_typed(2, date_type));
  // Reference column 0 a second time to verify deduplication in TranslationContext
  exprs.push_back(make_ref_typed(0, bigint_type));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);
  CHECK(mat_exec.restored_reference_cast_count_for_testing() == 3);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);
  CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

  REQUIRE(jit_out->num_columns() == 4);
  CHECK(jit_out->view().column(0).type() == cudf::data_type{cudf::type_id::INT64});
  CHECK(jit_out->view().column(1).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
  CHECK(jit_out->view().column(2).type() == cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
  CHECK(jit_out->view().column(3).type() == cudf::data_type{cudf::type_id::INT64});

  CHECK(copy_column_to_host<int64_t>(jit_out->view().column(0)) ==
        copy_column_to_host<int64_t>(mat_out->view().column(0)));
  CHECK(copy_column_to_host<int64_t>(jit_out->view().column(3)) ==
        copy_column_to_host<int64_t>(mat_out->view().column(3)));
  CHECK(jit_out->view().column(0).null_count() == 0);
  CHECK(!jit_out->view().column(0).nullable());

  CHECK(jit_out->view().column(1).null_count() == 1);
  CHECK(copy_valids_to_host(jit_out->view().column(1)) ==
        copy_valids_to_host(mat_out->view().column(1)));
  auto const jit_dec = copy_column_to_host<int64_t>(jit_out->view().column(1));
  auto const mat_dec = copy_column_to_host<int64_t>(mat_out->view().column(1));
  auto const valids  = copy_valids_to_host(jit_out->view().column(1));
  for (std::size_t i = 0; i < valids.size(); ++i) {
    if (valids[i]) { CHECK(jit_dec[i] == mat_dec[i]); }
  }

  CHECK(copy_column_to_host<int32_t>(jit_out->view().column(2)) ==
        copy_column_to_host<int32_t>(mat_out->view().column(2)));
}

TEST_CASE("nvrtc_jit - ProjectSink evaluates references and constants across all fixed-width types",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  constexpr cudf::size_type n_rows = 73;  // non-multiple of 32 (3 warps: 32, 32, 9)

  auto make_col = [&]<typename Rep>(cudf::data_type dt,
                                    Rep base_val,
                                    bool with_nulls) -> std::unique_ptr<cudf::column> {
    std::vector<Rep> vals(n_rows);
    for (cudf::size_type i = 0; i < n_rows; ++i) {
      if constexpr (std::is_same_v<Rep, bool>) {
        vals[i] = ((i % 3) != 0);
      } else {
        vals[i] = static_cast<Rep>(base_val + static_cast<Rep>(i));
      }
    }
    rmm::device_buffer mask{0, stream, mr};
    cudf::size_type null_count = 0;
    if (with_nulls) {
      mask         = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mask_p = static_cast<cudf::bitmask_type*>(mask.data());
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        if ((i % 5) == 2 || i == 0 || i == n_rows - 1) {
          cudf::set_null_mask(mask_p, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    std::unique_ptr<cudf::column> col;
    if (cudf::is_numeric(dt) || cudf::is_boolean(dt)) {
      if (with_nulls) {
        col = cudf::make_numeric_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_numeric_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    } else if (cudf::is_timestamp(dt)) {
      if (with_nulls) {
        col = cudf::make_timestamp_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_timestamp_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    } else {
      if (with_nulls) {
        col = cudf::make_fixed_point_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_fixed_point_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    }
    if constexpr (std::is_same_v<Rep, bool>) {
      std::vector<std::uint8_t> bytes(n_rows);
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        bytes[i] = vals[i] ? 1U : 0U;
      }
      REQUIRE(cudaMemcpy(col->mutable_view().data<bool>(),
                         bytes.data(),
                         n_rows * sizeof(std::uint8_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      REQUIRE(cudaMemcpy(col->mutable_view().data<Rep>(),
                         vals.data(),
                         n_rows * sizeof(Rep),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }
    return col;
  };

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(
    make_col.template operator()<std::int8_t>(cudf::data_type{cudf::type_id::INT8}, -20, true));
  cols.push_back(make_col.template operator()<std::int16_t>(
    cudf::data_type{cudf::type_id::INT16}, -1000, false));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, -50000, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, -1000000LL, false));
  cols.push_back(
    make_col.template operator()<std::uint8_t>(cudf::data_type{cudf::type_id::UINT8}, 10U, false));
  cols.push_back(make_col.template operator()<std::uint16_t>(
    cudf::data_type{cudf::type_id::UINT16}, 500U, true));
  cols.push_back(make_col.template operator()<std::uint32_t>(
    cudf::data_type{cudf::type_id::UINT32}, 10000U, false));
  cols.push_back(make_col.template operator()<std::uint64_t>(
    cudf::data_type{cudf::type_id::UINT64}, 999999ULL, true));
  cols.push_back(
    make_col.template operator()<float>(cudf::data_type{cudf::type_id::FLOAT32}, -12.5f, true));
  cols.push_back(
    make_col.template operator()<double>(cudf::data_type{cudf::type_id::FLOAT64}, 1024.125, false));
  cols.push_back(
    make_col.template operator()<bool>(cudf::data_type{cudf::type_id::BOOL8}, true, true));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, 18000, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, 1700000000LL, false));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, 1700000000000LL, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, 1700000000000000LL, false));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, 1700000000000000000LL, true));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::DECIMAL32, -2}, -12345, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -4}, 987654321LL, false));
  cols.push_back(
    make_col.template operator()<__int128_t>(cudf::data_type{cudf::type_id::DECIMAL128, -6},
                                             (static_cast<__int128_t>(123456789LL) << 40) + 42,
                                             true));

  std::vector<cudf::column_view> col_views;
  for (auto const& c : cols) {
    col_views.push_back(c->view());
  }
  cudf::table_view tv{col_views};

  // Build a multi-expression projection covering all 19 references, all 19 non-null constants,
  // and typed NULL constants.
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  for (std::uint32_t i = 0; i < cols.size(); ++i) {
    exprs.push_back(make_ref(i));
  }

  // Non-null constants for all 19 types:
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{std::int8_t{-42}}, logical_type::make(type_id::TINYINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::int16_t{-12345}}, logical_type::make(type_id::SMALLINT)}));
  exprs.push_back(make_int_const(12345678));
  exprs.push_back(make_bigint_const(-9876543210123LL));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint8_t{200}}, logical_type::make(type_id::UTINYINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint16_t{60000}}, logical_type::make(type_id::USMALLINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint32_t{3000000000U}}, logical_type::make(type_id::UINTEGER)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint64_t{1234567890123456789ULL}}, logical_type::make(type_id::UBIGINT)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{float{3.25f}}, logical_type::make(type_id::FLOAT)}));
  exprs.push_back(make_double_const(-99.875));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{true}, logical_type::make(type_id::BOOLEAN)}));
  exprs.push_back(make_date_const(19723));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_sec_value{1700000123LL}},
                          logical_type::make(type_id::TIMESTAMP_SEC)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_ms_value{1700000123456LL}},
                          logical_type::make(type_id::TIMESTAMP_MS)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_us_value{1700000123456789LL}},
                          logical_type::make(type_id::TIMESTAMP)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_ns_value{1700000123456789123LL}},
                          logical_type::make(type_id::TIMESTAMP_NS)}));
  exprs.push_back(make_dec32_const(-54321, 9, 2));
  exprs.push_back(make_dec64_const(1234567890123LL, 18, 4));
  exprs.push_back(make_dec128_const((static_cast<__int128_t>(-42) << 64) | 999999ULL, 38, 6));

  // Typed NULL constants:
  exprs.push_back(make_null_const(logical_type::make(type_id::INTEGER)));
  exprs.push_back(make_null_const(logical_type::make(type_id::BOOLEAN)));
  exprs.push_back(make_null_const(logical_type::make(type_id::DATE)));
  exprs.push_back(make_null_const(logical_type::make(type_id::TIMESTAMP)));
  exprs.push_back(make_null_const(logical_type::make_decimal(18, 4)));
  exprs.push_back(make_null_const(logical_type::make_decimal(38, 6)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  REQUIRE(jit_out->num_rows() == n_rows);

  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);

    auto const elem_size = cudf::size_of(jcol.type());
    std::vector<std::uint8_t> jbytes(n_rows * elem_size);
    std::vector<std::uint8_t> mbytes(n_rows * elem_size);
    REQUIRE(cudaMemcpy(jbytes.data(),
                       jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                       jbytes.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(mbytes.data(),
                       mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                       mbytes.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (cudf::size_type r = 0; r < n_rows; ++r) {
      if (jvalids[r]) {
        CHECK(std::memcmp(
                jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
      }
    }
  }
}

TEST_CASE("nvrtc_jit - sliced input column_views with non-zero offset and 0-row batches",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  constexpr cudf::size_type full_rows = 110;
  std::vector<std::int64_t> values(full_rows);
  std::vector<bool> valids(full_rows);
  for (cudf::size_type i = 0; i < full_rows; ++i) {
    values[i] = static_cast<std::int64_t>(i * 100 - 500);
    valids[i] = ((i % 4) != 1);
  }

  auto mask   = cudf::create_null_mask(full_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* maskp = static_cast<cudf::bitmask_type*>(mask.data());
  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < full_rows; ++i) {
    if (!valids[i]) {
      cudf::set_null_mask(maskp, i, i + 1, false, stream);
      ++null_count;
    }
  }
  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, full_rows, std::move(mask), null_count, stream, mr);
  REQUIRE(cudaMemcpy(col->mutable_view().data<std::int64_t>(),
                     values.data(),
                     full_rows * sizeof(std::int64_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_ref_typed(0, logical_type::make(type_id::BIGINT)));
  exprs.push_back(make_int_const(77));
  exprs.push_back(make_null_const(logical_type::make(type_id::BIGINT)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  SECTION("non-zero unaligned slice offset (offset 7, length 70)")
  {
    auto slices = cudf::slice(col->view(), {7, 77}, stream);
    REQUIRE(slices.size() == 1);
    REQUIRE(slices[0].offset() == 7);
    REQUIRE(slices[0].size() == 70);

    cudf::table_view sliced_tv{{slices[0]}};
    auto mat_out = mat_exec.evaluate(sliced_tv);
    auto jit_out = jit_exec.evaluate(sliced_tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    REQUIRE(jit_out->num_rows() == 70);

    for (cudf::size_type c = 0; c < 3; ++c) {
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      CHECK(jcol.null_count() == mcol.null_count());
      CHECK(copy_valids_to_host(jcol) == copy_valids_to_host(mcol));
    }

    auto const jvals  = copy_column_to_host<std::int64_t>(jit_out->view().column(0));
    auto const mvals  = copy_column_to_host<std::int64_t>(mat_out->view().column(0));
    auto const jvalid = copy_valids_to_host(jit_out->view().column(0));
    for (std::size_t i = 0; i < jvals.size(); ++i) {
      if (jvalid[i]) { CHECK(jvals[i] == mvals[i]); }
    }
    CHECK(copy_column_to_host<std::int32_t>(jit_out->view().column(1)) ==
          copy_column_to_host<std::int32_t>(mat_out->view().column(1)));
    CHECK(jit_out->view().column(2).null_count() == 70);
  }

  SECTION("0-row empty batch")
  {
    auto slices = cudf::slice(col->view(), {15, 15}, stream);
    REQUIRE(slices.size() == 1);
    REQUIRE(slices[0].size() == 0);

    cudf::table_view empty_tv{{slices[0]}};
    auto jit_out = jit_exec.evaluate(empty_tv);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_out->num_rows() == 0);
    REQUIRE(jit_out->num_columns() == 3);
    CHECK(jit_out->view().column(0).type() == cudf::data_type{cudf::type_id::INT64});
    CHECK(jit_out->view().column(1).type() == cudf::data_type{cudf::type_id::INT32});
    CHECK(jit_out->view().column(2).type() == cudf::data_type{cudf::type_id::INT64});
  }
}

TEST_CASE("nvrtc_jit - changing scalar constant values reuses cached compiled kernel",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto in = make_int32_input(*space);

  auto eval_with_constants = [&](std::int32_t c1, std::int64_t c2, bool c2_null) {
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_ref_typed(0, logical_type::make(type_id::INTEGER)));
    exprs.push_back(make_int_const(c1));
    if (c2_null) {
      exprs.push_back(make_null_const(logical_type::make(type_id::BIGINT)));
    } else {
      exprs.push_back(make_bigint_const(c2));
    }
    exp_executor exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(in.view);
  };

  auto out1 = eval_with_constants(10, 1000LL, false);
  REQUIRE(out1 != nullptr);
  auto const cache_size_after_first = codegen::jit::KernelCache::instance().size();
  CHECK(cache_size_after_first >= 1);

  auto out2 = eval_with_constants(999, -5555555555LL, false);
  REQUIRE(out2 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first);

  // A constant's NULL-ness is baked into the kernel source (it decides the output's static
  // nullability), so switching a constant to NULL compiles one more variant; its value does not.
  auto out3 = eval_with_constants(-42, 0LL, true);
  REQUIRE(out3 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first + 1);
  auto out4 = eval_with_constants(7, 0LL, true);
  REQUIRE(out4 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first + 1);

  CHECK(copy_column_to_host<std::int32_t>(out1->view().column(1))[0] == 10);
  CHECK(copy_column_to_host<std::int32_t>(out2->view().column(1))[0] == 999);
  CHECK(copy_column_to_host<std::int32_t>(out3->view().column(1))[0] == -42);
  CHECK(out1->view().column(2).null_count() == 0);
  CHECK(out2->view().column(2).null_count() == 0);
  CHECK(out3->view().column(2).null_count() == in.view.num_rows());
}

TEST_CASE("nvrtc_jit - binary arithmetic, abs, round, and constant_or_null match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: nullable INT32 (with Carrier Restoration from INT16!)
  // Column 1: non-nullable INT32
  // Column 2: nullable DOUBLE
  std::vector<std::int16_t> col0_vals = {10, -25, 0, 100, -7, 42};
  std::vector<bool> col0_valids       = {true, true, false, true, true, false};
  std::vector<std::int32_t> col1_vals = {3, 4, 5, -10, 2, 7};
  std::vector<double> col2_vals       = {2.675, -2.675, 123.456, 0.0, -98.765, 1.005};
  std::vector<bool> col2_valids       = {true, true, true, false, true, true};
  auto const n_rows                   = static_cast<cudf::size_type>(col0_vals.size());

  auto mask0             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr0            = static_cast<cudf::bitmask_type*>(mask0.data());
  cudf::size_type nulls0 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col0_valids[i]) {
      cudf::set_null_mask(mptr0, i, i + 1, false, stream);
      ++nulls0;
    }
  }
  auto col0 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, n_rows, std::move(mask0), nulls0, stream, mr);
  REQUIRE(cudaMemcpy(col0->mutable_view().data<std::int16_t>(),
                     col0_vals.data(),
                     n_rows * sizeof(std::int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  auto col1 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int32_t>(),
                     col1_vals.data(),
                     n_rows * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  auto mask2             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr2            = static_cast<cudf::bitmask_type*>(mask2.data());
  cudf::size_type nulls2 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col2_valids[i]) {
      cudf::set_null_mask(mptr2, i, i + 1, false, stream);
      ++nulls2;
    }
  }
  auto col2 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT64}, n_rows, std::move(mask2), nulls2, stream, mr);
  REQUIRE(cudaMemcpy(col2->mutable_view().data<double>(),
                     col2_vals.data(),
                     n_rows * sizeof(double),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

  auto const int_t = logical_type::make(type_id::INTEGER);
  auto const dbl_t = logical_type::make(type_id::DOUBLE);

  auto make_bin = [&](sirius::function_id fid,
                      std::unique_ptr<ast_node> l,
                      std::unique_ptr<ast_node> r,
                      logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(fid, std::move(args), ret);
  };

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  // 0: col0 (narrowed INT16->INT32) + col1
  exprs.push_back(
    make_bin(sirius::function_id::add, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 1: col0 - col1
  exprs.push_back(
    make_bin(sirius::function_id::sub, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 2: col0 * col1
  exprs.push_back(
    make_bin(sirius::function_id::mul, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 3: col0 // col1
  exprs.push_back(make_bin(
    sirius::function_id::int_div, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 4: col0 % col1
  exprs.push_back(
    make_bin(sirius::function_id::mod, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 5: abs(col0)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    exprs.push_back(make_func(sirius::function_id::abs, std::move(args), int_t));
  }
  // 6: round(col2, 2)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_int_const(2));
    exprs.push_back(make_func(sirius::function_id::round, std::move(args), dbl_t));
  }
  // 7: round(col2, -1)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_int_const(-1));
    exprs.push_back(make_func(sirius::function_id::round, std::move(args), dbl_t));
  }
  // 8: constant_or_null(777, col0, col2)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_int_const(777));
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_ref_typed(2, dbl_t));
    exprs.push_back(make_func(sirius::function_id::constant_or_null, std::move(args), int_t));
  }

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);
  CHECK(mat_exec.restored_reference_cast_count_for_testing() == 1);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);
  // NVRTC_JIT restores col0 inline in registers!
  CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    REQUIRE(jcol.type() == mcol.type());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);
    if (jcol.type().id() == cudf::type_id::INT32) {
      auto const jv = copy_column_to_host<std::int32_t>(jcol);
      auto const mv = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::FLOAT64) {
      auto const jv = copy_column_to_host<double>(jcol);
      auto const mv = copy_column_to_host<double>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    }
  }
}

TEST_CASE(
  "nvrtc_jit - checked integer overflow throws invalid_input_exception and TRY suppresses it",
  "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t   = logical_type::make(type_id::INTEGER);
  auto const int_min = std::numeric_limits<std::int32_t>::min();
  auto const int_max = std::numeric_limits<std::int32_t>::max();

  auto eval_two_col = [&](std::vector<std::int32_t> const& a_vals,
                          std::vector<bool> const& a_valids,
                          std::vector<std::int32_t> const& b_vals,
                          std::vector<bool> const& b_valids,
                          ast_node const& expr) {
    auto batch = make_two_int32_batch_with_nulls(*space, a_vals, a_valids, b_vals, b_valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(tv);
  };

  auto make_bin = [&](sirius::function_id fid) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_ref_typed(1, int_t));
    return make_func(fid, std::move(args), int_t);
  };

  SECTION("signed add overflow throws on valid row, ignored on NULL row, suppressed by TRY")
  {
    auto add_expr = make_bin(sirius::function_id::add);
    REQUIRE_THROWS_AS(eval_two_col({10, int_max}, {true, true}, {5, 1}, {true, true}, *add_expr),
                      sirius::invalid_input_exception);

    // When the overflowing row is NULL, no exception is thrown!
    auto null_out = eval_two_col({10, int_max}, {true, false}, {5, 1}, {true, true}, *add_expr);
    CHECK(null_out->view().column(0).null_count() == 1);
    CHECK(copy_column_to_host<std::int32_t>(null_out->view().column(0))[0] == 15);

    // When wrapped in TRY, the overflowing row becomes NULL and valid rows are preserved!
    auto try_expr =
      make_unary(sirius::ast::unary_op::kind::op_try, make_bin(sirius::function_id::add));
    auto try_out =
      eval_two_col({10, int_max, -5}, {true, true, true}, {5, 1, 2}, {true, true, true}, *try_expr);
    CHECK(try_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false, true});
    auto const try_vals = copy_column_to_host<std::int32_t>(try_out->view().column(0));
    CHECK(try_vals[0] == 15);
    CHECK(try_vals[2] == -3);
  }

  SECTION("signed sub, mul, INT_MIN / -1, INT_MIN % -1 and abs(INT_MIN) overflow")
  {
    auto sub_expr = make_bin(sirius::function_id::sub);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {1}, {true}, *sub_expr),
                      sirius::invalid_input_exception);

    auto mul_expr = make_bin(sirius::function_id::mul);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *mul_expr),
                      sirius::invalid_input_exception);

    auto div_expr = make_bin(sirius::function_id::div);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *div_expr),
                      sirius::invalid_input_exception);

    auto idiv_expr = make_bin(sirius::function_id::int_div);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *idiv_expr),
                      sirius::invalid_input_exception);

    // DuckDB raises for INT_MIN % -1 as it does for INT_MIN / -1, although the remainder is 0; the
    // hardware % must not trap either way.
    auto mod_expr = make_bin(sirius::function_id::mod);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *mod_expr),
                      sirius::invalid_input_exception);
    auto mod_out =
      eval_two_col({int_min, int_min + 1}, {true, true}, {1, -1}, {true, true}, *mod_expr);
    CHECK(mod_out->view().column(0).null_count() == 0);
    CHECK(copy_column_to_host<std::int32_t>(mod_out->view().column(0)) ==
          std::vector<std::int32_t>{0, 0});

    // abs(INT_MIN) throws, TRY(abs(INT_MIN)) yields NULL
    std::vector<std::unique_ptr<ast_node>> abs_args;
    abs_args.push_back(make_ref_typed(0, int_t));
    auto abs_expr = make_func(sirius::function_id::abs, std::move(abs_args), int_t);
    REQUIRE_THROWS_AS(eval_two_col({-42, int_min}, {true, true}, {0, 0}, {true, true}, *abs_expr),
                      sirius::invalid_input_exception);

    std::vector<std::unique_ptr<ast_node>> try_abs_args;
    try_abs_args.push_back(make_ref_typed(0, int_t));
    auto try_abs     = make_unary(sirius::ast::unary_op::kind::op_try,
                              make_func(sirius::function_id::abs, std::move(try_abs_args), int_t));
    auto try_abs_out = eval_two_col({-42, int_min}, {true, true}, {0, 0}, {true, true}, *try_abs);
    CHECK(try_abs_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_abs_out->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::int32_t>(try_abs_out->view().column(0))[0] == 42);
  }

  SECTION("unsigned integer overflow on add, sub, mul throws and TRY suppresses it")
  {
    auto const u64_t               = logical_type::make(type_id::UBIGINT);
    std::vector<std::uint64_t> u_a = {10ULL, std::numeric_limits<std::uint64_t>::max()};
    std::vector<std::uint64_t> u_b = {20ULL, 1ULL};
    auto col_a                     = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::UINT64}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    auto col_b = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::UINT64}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_a->mutable_view().data<std::uint64_t>(),
                       u_a.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(col_b->mutable_view().data<std::uint64_t>(),
                       u_b.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    cudf::table_view tv{{col_a->view(), col_b->view()}};

    auto make_u64_bin = [&](sirius::function_id fid) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, u64_t));
      args.push_back(make_ref_typed(1, u64_t));
      return make_func(fid, std::move(args), u64_t);
    };

    auto u_add = make_u64_bin(sirius::function_id::add);
    exp_executor exec_add(
      *u_add, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_add.evaluate(tv), sirius::invalid_input_exception);

    // Sub underflow: 10 - 20 on unsigned!
    auto u_sub = make_u64_bin(sirius::function_id::sub);
    exp_executor exec_sub(
      *u_sub, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_sub.evaluate(tv), sirius::invalid_input_exception);

    auto try_sub =
      make_unary(sirius::ast::unary_op::kind::op_try, make_u64_bin(sirius::function_id::sub));
    exp_executor exec_try_sub(
      *try_sub, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto out_sub = exec_try_sub.evaluate(tv);
    CHECK(out_sub->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out_sub->view().column(0)) == std::vector<bool>{false, true});
    CHECK(copy_column_to_host<std::uint64_t>(out_sub->view().column(0))[1] ==
          std::numeric_limits<std::uint64_t>::max() - 1ULL);

    // Mul overflow: UINT64_MAX * 2 on unsigned!
    std::vector<std::uint64_t> u_m = {2ULL, 2ULL};
    REQUIRE(cudaMemcpy(col_b->mutable_view().data<std::uint64_t>(),
                       u_m.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    auto u_mul = make_u64_bin(sirius::function_id::mul);
    exp_executor exec_mul(
      *u_mul, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_mul.evaluate(tv), sirius::invalid_input_exception);

    auto try_mul =
      make_unary(sirius::ast::unary_op::kind::op_try, make_u64_bin(sirius::function_id::mul));
    exp_executor exec_try_mul(
      *try_mul, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto out_mul = exec_try_mul.evaluate(tv);
    CHECK(out_mul->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out_mul->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::uint64_t>(out_mul->view().column(0))[0] == 20ULL);
  }

  SECTION("signed integer overflow across INT8, INT16, and INT64")
  {
    auto check_int_type = [&]<typename T>(type_id tid, cudf::type_id cid) {
      auto const lt     = logical_type::make(tid);
      std::vector<T> va = {T{5}, std::numeric_limits<T>::max(), std::numeric_limits<T>::min()};
      std::vector<T> vb = {T{3}, T{2}, T{-1}};
      auto ca           = cudf::make_numeric_column(
        cudf::data_type{cid}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      auto cb = cudf::make_numeric_column(
        cudf::data_type{cid}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(
                ca->mutable_view().data<T>(), va.data(), 3 * sizeof(T), cudaMemcpyHostToDevice) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                cb->mutable_view().data<T>(), vb.data(), 3 * sizeof(T), cudaMemcpyHostToDevice) ==
              cudaSuccess);
      cudf::table_view tv_t{{ca->view(), cb->view()}};

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(0, lt));
      add_args.push_back(make_ref_typed(1, lt));
      auto add_node = make_func(sirius::function_id::add, std::move(add_args), lt);
      exp_executor exec_a(
        *add_node, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec_a.evaluate(tv_t), sirius::invalid_input_exception);

      std::vector<std::unique_ptr<ast_node>> try_add_args;
      try_add_args.push_back(make_ref_typed(0, lt));
      try_add_args.push_back(make_ref_typed(1, lt));
      auto try_add_node =
        make_unary(sirius::ast::unary_op::kind::op_try,
                   make_func(sirius::function_id::add, std::move(try_add_args), lt));
      exp_executor exec_ta(
        *try_add_node, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto out_ta = exec_ta.evaluate(tv_t);
      CHECK(out_ta->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out_ta->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_column_to_host<T>(out_ta->view().column(0))[0] == T{8});
    };

    check_int_type.template operator()<std::int8_t>(type_id::TINYINT, cudf::type_id::INT8);
    check_int_type.template operator()<std::int16_t>(type_id::SMALLINT, cudf::type_id::INT16);
    check_int_type.template operator()<std::int64_t>(type_id::BIGINT, cudf::type_id::INT64);
  }
}

TEST_CASE("TRY is not implemented and compiles no NVRTC kernel outside nvrtc_jit",
          "[expression_evaluator][nvrtc_jit][try]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  auto batch       = make_two_int32_batch_with_nulls(
    *space, {10, std::numeric_limits<std::int32_t>::max()}, {true, true}, {5, 1}, {true, true});
  auto ro = batch->to_read_only();
  auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(make_ref_typed(0, int_t));
  args.push_back(make_ref_typed(1, int_t));
  auto const try_expr = make_unary(sirius::ast::unary_op::kind::op_try,
                                   make_func(sirius::function_id::add, std::move(args), int_t));

  for (auto const strategy : sirius::all_expression_evaluator_strategies) {
    if (strategy == exp_strategy_enum::NVRTC_JIT) { continue; }
    DYNAMIC_SECTION("strategy " << sirius::strategy_to_string(strategy))
    {
      // Start from an empty cache so that any NVRTC compilation, even of a kernel built by an
      // earlier test, shows up as a cache entry.
      codegen::jit::KernelCache::instance().clear();
      exp_executor exec(*try_expr, mr, stream, sirius::expression_query_policy{strategy});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::not_implemented_exception);
      CHECK(codegen::jit::KernelCache::instance().size() == 0);
    }
  }
}

TEST_CASE("nvrtc_jit - Overflow Poison raises at either sink even when the row's value is NULL",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // `n + abs(x)` with n NULL and x = INT_MIN: abs(x) is an Evaluated Operation that overflows, and
  // the NULL n does not stop DuckDB from raising.
  auto batch = make_two_int32_batch_with_nulls(
    *space, {0, 1}, {false, true}, {std::numeric_limits<std::int32_t>::min(), 5}, {true, true});
  auto ro = batch->to_read_only();
  auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto make_n_plus_abs_x = [&] {
    std::vector<std::unique_ptr<ast_node>> abs_args;
    abs_args.push_back(make_ref_typed(1, int_t));
    std::vector<std::unique_ptr<ast_node>> add_args;
    add_args.push_back(make_ref_typed(0, int_t));
    add_args.push_back(make_func(sirius::function_id::abs, std::move(abs_args), int_t));
    return make_func(sirius::function_id::add, std::move(add_args), int_t);
  };

  SECTION("ProjectSink")
  {
    auto const expr                                  = make_n_plus_abs_x();
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(
      *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
  }

  SECTION("FilterSink")
  {
    auto const pred = make_cmp(sirius::comparison_type::gt, make_n_plus_abs_x(), make_int_const(0));
    auto const plan = sirius::nvrtc::plan_filter_sink(*pred, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec.select(tv), sirius::invalid_input_exception);
  }
}

TEST_CASE(
  "nvrtc_jit - no overflow-capable operation poisons a NULL row whose payload would overflow",
  "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Row 0 of every nullable column is NULL and carries its type's lowest value, the payload that
  // makes each operation below overflow if it were computed; row 1 is an ordinary valid value.
  auto make_column = [&]<typename T>(cudf::data_type type, T row0, T row1, bool nullable) {
    auto col = cudf::make_fixed_width_column(
      type, 2, nullable ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED, stream, mr);
    std::array<T, 2> const payloads{row0, row1};
    REQUIRE(cudaMemcpy(col->mutable_view().template head<T>(),
                       payloads.data(),
                       sizeof(payloads),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    if (nullable) {
      cudf::set_null_mask(col->mutable_view().null_mask(), 0, 1, false, stream);
      col->set_null_count(1);
    }
    return col;
  };
  constexpr auto int_min = std::numeric_limits<std::int32_t>::min();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_column(cudf::data_type{cudf::type_id::INT32}, int_min, 7, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::INT32}, -1, 1, false));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, int_min, 0, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                                std::numeric_limits<std::int64_t>::min(),
                                std::int64_t{0},
                                true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::DECIMAL32, 0}, int_min, 1, true));
  columns.push_back(make_column(
    cudf::data_type{cudf::type_id::FLOAT64}, std::numeric_limits<double>::lowest(), 1.0, true));
  columns.push_back(make_column(cudf::data_type{cudf::type_id::BOOL8}, true, false, true));
  std::vector<cudf::column_view> views;
  for (auto const& col : columns) {
    views.push_back(col->view());
  }
  cudf::table_view const tv{views};

  auto const int_t      = logical_type::make(type_id::INTEGER);
  auto const smallint_t = logical_type::make(type_id::SMALLINT);
  auto const float_t    = logical_type::make(type_id::FLOAT);
  auto const dec9_0     = logical_type::make_decimal(9, 0);
  auto const dec9_2     = logical_type::make_decimal(9, 2);
  auto const dec9_9     = logical_type::make_decimal(9, 9);
  auto const date_t     = logical_type::make(type_id::DATE);
  auto const ts_t       = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t    = logical_type::make(type_id::TIMESTAMP_NS);
  auto x                = [&] { return make_ref_typed(0, int_t); };
  auto minus_one        = [&] { return make_ref_typed(1, int_t); };
  auto date             = [&] { return make_ref_typed(2, logical_type::make(type_id::DATE)); };
  auto ts               = [&] { return make_ref_typed(3, logical_type::make(type_id::TIMESTAMP)); };
  auto dec              = [&] { return make_ref_typed(4, dec9_0); };
  auto dbl              = [&] { return make_ref_typed(5, logical_type::make(type_id::DOUBLE)); };
  auto flag             = [&] { return make_ref_typed(6, logical_type::make(type_id::BOOLEAN)); };
  auto call             = [](sirius::function_id fid, logical_type ret, auto... operands) {
    std::vector<std::unique_ptr<ast_node>> args;
    (args.push_back(std::move(operands)), ...);
    return make_func(fid, std::move(args), ret);
  };
  using sirius::function_id;

  std::vector<std::pair<char const*, std::unique_ptr<ast_node>>> cases;
  cases.emplace_back("x + -1", call(function_id::add, int_t, x(), minus_one()));
  cases.emplace_back("x - 1", call(function_id::sub, int_t, x(), make_int_const(1)));
  cases.emplace_back("x * -1", call(function_id::mul, int_t, x(), minus_one()));
  cases.emplace_back("x / -1", call(function_id::div, int_t, x(), minus_one()));
  cases.emplace_back("x // -1", call(function_id::int_div, int_t, x(), minus_one()));
  cases.emplace_back("-x", call(function_id::negate, int_t, x()));
  cases.emplace_back("abs(x)", call(function_id::abs, int_t, x()));
  cases.emplace_back("CAST(x AS SMALLINT)", make_cast(x(), smallint_t, false));
  cases.emplace_back("CAST(x AS DECIMAL(9, 2))", make_cast(x(), dec9_2, false));
  cases.emplace_back("CAST(date AS TIMESTAMP)",
                     make_cast(date(), logical_type::make(type_id::TIMESTAMP), false));
  cases.emplace_back("CAST(ts AS TIMESTAMP_NS)",
                     make_cast(ts(), logical_type::make(type_id::TIMESTAMP_NS), false));
  cases.emplace_back("dec + dec", call(function_id::add, dec9_0, dec(), dec()));
  cases.emplace_back("dec - 1", call(function_id::sub, dec9_0, dec(), make_dec32_const(1, 9, 0)));
  cases.emplace_back("dec * dec", call(function_id::mul, dec9_0, dec(), dec()));
  cases.emplace_back("dec / -1", call(function_id::div, dec9_0, dec(), make_dec32_const(-1, 9, 0)));
  cases.emplace_back("CAST(dec AS SMALLINT)", make_cast(dec(), smallint_t, false));
  cases.emplace_back("CAST(dec AS DECIMAL(9, 2))", make_cast(dec(), dec9_2, false));
  cases.emplace_back("CAST(dbl AS INTEGER)", make_cast(dbl(), int_t, false));
  cases.emplace_back("CAST(dbl AS FLOAT)", make_cast(dbl(), float_t, false));
  cases.emplace_back("CAST(dbl AS DECIMAL(9, 2))", make_cast(dbl(), dec9_2, false));
  cases.emplace_back("CAST(ts AS DATE)", make_cast(ts(), date_t, false));
  cases.emplace_back("date_trunc('day', date) -> TIMESTAMP",
                     call(function_id::date_trunc, ts_t, make_str_const("day"), date()));
  cases.emplace_back("date_trunc('day', ts) -> TIMESTAMP_NS",
                     call(function_id::date_trunc, ts_ns_t, make_str_const("day"), ts()));
  cases.emplace_back("date_trunc('day', ts) -> DATE",
                     call(function_id::date_trunc, date_t, make_str_const("day"), ts()));
  // 1 does not fit DECIMAL(9, 9), so casting TRUE overflows.
  cases.emplace_back("CAST(flag AS DECIMAL(9, 9))", make_cast(flag(), dec9_9, false));

  for (auto& [name, expr] : cases) {
    CAPTURE(name);
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor project(
      *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    std::unique_ptr<cudf::table> projected;
    REQUIRE_NOTHROW(projected = project.evaluate(tv));
    CHECK(copy_valids_to_host(projected->view().column(0)) == std::vector<bool>{false, true});

    // `<expr> IS NULL` keeps the value valid, so the FilterSink sees any poison of row 0 as well.
    auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
    REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
    exp_executor filter(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    std::unique_ptr<cudf::table> survivors;
    REQUIRE_NOTHROW(survivors = filter.select(tv));
    CHECK(survivors->num_rows() == 1);
  }
}

TEST_CASE("nvrtc_jit - the payload an operation computes for a NULL row decides nothing downstream",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto make_column = [&]<typename T>(cudf::data_type type, T row0, T row1, bool row0_null) {
    auto col = cudf::make_fixed_width_column(
      type, 2, row0_null ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED, stream, mr);
    std::array<T, 2> const payloads{row0, row1};
    REQUIRE(cudaMemcpy(col->mutable_view().template head<T>(),
                       payloads.data(),
                       sizeof(payloads),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    if (row0_null) {
      cudf::set_null_mask(col->mutable_view().null_mask(), 0, 1, false, stream);
      col->set_null_count(1);
    }
    return col;
  };
  // A column load zeroes the payload of a NULL, so a NULL operand with a chosen payload has to be
  // computed: `null_column + payload_column` is NULL in row 0, where its payload is the payload
  // column's value, and is that column's ordinary row 1 value in row 1.
  constexpr auto int_low = std::numeric_limits<std::int32_t>::min();
  constexpr auto dec_low = std::numeric_limits<std::int64_t>::min();
  cudf::data_type const int_c{cudf::type_id::INT32};
  cudf::data_type const dec_c{cudf::type_id::DECIMAL64, 0};
  cudf::data_type const dbl_c{cudf::type_id::FLOAT64};
  enum column : std::uint32_t {
    null_int,
    int_lowest,
    int_minus_one,
    int_zero,
    int_nonzero,
    int_lowest_or_zero,
    null_dec,
    dec_lowest,
    dec_minus_one,
    dec_zero,
    dec_lowest_or_zero,
    null_dbl,
    dbl_huge,
    dbl_nan
  };
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_column(int_c, 0, 0, true));
  columns.push_back(make_column(int_c, int_low, 7, false));
  columns.push_back(make_column(int_c, -1, 2, false));
  columns.push_back(make_column(int_c, 0, 3, false));
  columns.push_back(make_column(int_c, 5, 0, false));
  columns.push_back(make_column(int_c, int_low, 0, false));
  columns.push_back(make_column(dec_c, std::int64_t{0}, std::int64_t{0}, true));
  columns.push_back(make_column(dec_c, dec_low, std::int64_t{7}, false));
  columns.push_back(make_column(dec_c, std::int64_t{-1}, std::int64_t{2}, false));
  columns.push_back(make_column(dec_c, std::int64_t{0}, std::int64_t{3}, false));
  columns.push_back(make_column(dec_c, dec_low, std::int64_t{0}, false));
  columns.push_back(make_column(dbl_c, 0.0, 0.0, true));
  columns.push_back(make_column(dbl_c, std::numeric_limits<double>::lowest(), 1.5, false));
  columns.push_back(make_column(dbl_c, std::numeric_limits<double>::quiet_NaN(), 2.5, false));
  std::vector<cudf::column_view> views;
  for (auto const& col : columns) {
    views.push_back(col->view());
  }
  cudf::table_view const tv{views};

  auto const int_t      = logical_type::make(type_id::INTEGER);
  auto const smallint_t = logical_type::make(type_id::SMALLINT);
  auto const bool_t     = logical_type::make(type_id::BOOLEAN);
  auto const dbl_t      = logical_type::make(type_id::DOUBLE);
  auto const float_t    = logical_type::make(type_id::FLOAT);
  auto const dec18_0    = logical_type::make_decimal(18, 0);
  auto const dec18_2    = logical_type::make_decimal(18, 2);
  auto const dec9_2     = logical_type::make_decimal(9, 2);
  auto const dec9_9     = logical_type::make_decimal(9, 9);
  using sirius::function_id;
  auto call = [](function_id fid, logical_type ret, auto... operands) {
    std::vector<std::unique_ptr<ast_node>> args;
    (args.push_back(std::move(operands)), ...);
    return make_func(fid, std::move(args), ret);
  };
  auto int_col = [&](column c) { return make_ref_typed(c, int_t); };
  auto dec_col = [&](column c) { return make_ref_typed(c, dec18_0); };
  auto dbl_col = [&](column c) { return make_ref_typed(c, dbl_t); };

  // The three kinds of operand under test. When `poisoned`, row 0 additionally carries the
  // Overflow Poison of `lowest * lowest`, a term that is 0 in row 1.
  auto int_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, int_t, int_col(null_int), int_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      int_t,
      std::move(operand),
      call(function_id::mul, int_t, int_col(int_lowest_or_zero), int_col(int_lowest_or_zero)));
  };
  auto dec_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, dec18_0, dec_col(null_dec), dec_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      dec18_0,
      std::move(operand),
      call(function_id::mul, dec18_0, dec_col(dec_lowest_or_zero), dec_col(dec_lowest_or_zero)));
  };
  auto dbl_operand = [&](column payload, bool poisoned) {
    auto operand = call(function_id::add, dbl_t, dbl_col(null_dbl), dbl_col(payload));
    if (!poisoned) { return operand; }
    return call(
      function_id::add,
      dbl_t,
      std::move(operand),
      make_cast(
        call(function_id::mul, int_t, int_col(int_lowest_or_zero), int_col(int_lowest_or_zero)),
        dbl_t,
        false));
  };

  // Each operation's own check would fire on the payload of row 0, or its divisor's payload there
  // is zero.
  auto make_cases = [&](bool poisoned) {
    auto i = [&](column payload) { return int_operand(payload, poisoned); };
    auto d = [&](column payload) { return dec_operand(payload, poisoned); };
    auto f = [&](column payload) { return dbl_operand(payload, poisoned); };
    std::vector<std::pair<char const*, std::unique_ptr<ast_node>>> cases;
    cases.emplace_back("i + -1",
                       call(function_id::add, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i - 1", call(function_id::sub, int_t, i(int_lowest), make_int_const(1)));
    cases.emplace_back("i * -1",
                       call(function_id::mul, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i / -1",
                       call(function_id::div, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i // -1",
                       call(function_id::int_div, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("i % -1",
                       call(function_id::mod, int_t, i(int_lowest), int_col(int_minus_one)));
    cases.emplace_back("-1 / i",
                       call(function_id::div, int_t, int_col(int_minus_one), i(int_zero)));
    cases.emplace_back("-1 % i",
                       call(function_id::mod, int_t, int_col(int_minus_one), i(int_zero)));
    cases.emplace_back("-i", call(function_id::negate, int_t, i(int_lowest)));
    cases.emplace_back("abs(i)", call(function_id::abs, int_t, i(int_lowest)));
    cases.emplace_back("CAST(i AS SMALLINT)", make_cast(i(int_lowest), smallint_t, false));
    cases.emplace_back("CAST(i AS DECIMAL(9, 2))", make_cast(i(int_lowest), dec9_2, false));
    // 1 does not fit DECIMAL(9, 9), so casting TRUE overflows.
    cases.emplace_back("CAST(CAST(i AS BOOLEAN) AS DECIMAL(9, 9))",
                       make_cast(make_cast(i(int_nonzero), bool_t, false), dec9_9, false));
    cases.emplace_back("d + -1",
                       call(function_id::add, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d - 1",
                       call(function_id::sub, dec18_0, d(dec_lowest), make_dec64_const(1, 18, 0)));
    cases.emplace_back("d * -1",
                       call(function_id::mul, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d / -1",
                       call(function_id::div, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("d % -1",
                       call(function_id::mod, dec18_0, d(dec_lowest), dec_col(dec_minus_one)));
    cases.emplace_back("-1 / d",
                       call(function_id::div, dec18_0, dec_col(dec_minus_one), d(dec_zero)));
    cases.emplace_back("-1 % d",
                       call(function_id::mod, dec18_0, dec_col(dec_minus_one), d(dec_zero)));
    cases.emplace_back("-d", call(function_id::negate, dec18_0, d(dec_lowest)));
    cases.emplace_back("abs(d)", call(function_id::abs, dec18_0, d(dec_lowest)));
    cases.emplace_back("CAST(d AS SMALLINT)", make_cast(d(dec_lowest), smallint_t, false));
    cases.emplace_back("CAST(d AS DECIMAL(18, 2))", make_cast(d(dec_lowest), dec18_2, false));
    // The inner cast hands its wrapped product to the cast that drops the scale digits again.
    cases.emplace_back("CAST(CAST(d AS DECIMAL(18, 2)) AS DECIMAL(18, 0))",
                       make_cast(make_cast(d(dec_lowest), dec18_2, false), dec18_0, false));
    cases.emplace_back("f / x", call(function_id::div, dbl_t, f(dbl_huge), dbl_col(dbl_nan)));
    cases.emplace_back("x / f", call(function_id::div, dbl_t, dbl_col(dbl_nan), f(dbl_huge)));
    cases.emplace_back("CAST(f AS INTEGER)", make_cast(f(dbl_huge), int_t, false));
    cases.emplace_back("CAST(NaN AS INTEGER)", make_cast(f(dbl_nan), int_t, false));
    cases.emplace_back("CAST(f AS FLOAT)", make_cast(f(dbl_huge), float_t, false));
    cases.emplace_back("CAST(f AS DECIMAL(9, 2))", make_cast(f(dbl_huge), dec9_2, false));
    cases.emplace_back("CAST(NaN AS DECIMAL(9, 2))", make_cast(f(dbl_nan), dec9_2, false));
    return cases;
  };

  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};

  SECTION("a NULL operand's payload raises nothing and leaves the row NULL")
  {
    for (auto& [name, expr] : make_cases(/*poisoned=*/false)) {
      CAPTURE(name);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor project(*expr, mr, stream, nvrtc);
      std::unique_ptr<cudf::table> projected;
      REQUIRE_NOTHROW(projected = project.evaluate(tv));
      CHECK(copy_valids_to_host(projected->view().column(0)) == std::vector<bool>{false, true});

      // `<expr> IS NULL` keeps the value valid, so the FilterSink sees any poison of row 0.
      auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
      REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
      exp_executor filter(*pred, mr, stream, nvrtc);
      std::unique_ptr<cudf::table> survivors;
      REQUIRE_NOTHROW(survivors = filter.select(tv));
      CHECK(survivors->num_rows() == 1);
    }
  }

  SECTION("every operation hands on the Overflow Poison of a NULL operand")
  {
    for (auto& [name, expr] : make_cases(/*poisoned=*/true)) {
      CAPTURE(name);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor project(*expr, mr, stream, nvrtc);
      CHECK_THROWS_AS(project.evaluate(tv), sirius::invalid_input_exception);

      auto const pred = make_unary(sirius::ast::unary_op::kind::op_is_null, std::move(expr));
      REQUIRE(sirius::nvrtc::plan_filter_sink(*pred, tv).has_value());
      exp_executor filter(*pred, mr, stream, nvrtc);
      CHECK_THROWS_AS(filter.select(tv), sirius::invalid_input_exception);
    }
  }
}

TEST_CASE("nvrtc_jit - comparisons, IS [NOT] DISTINCT FROM, BETWEEN, NOT, and IS [NOT] NULL",
          "[expression_evaluator][nvrtc_jit][ticket6][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Nullable columns to test all comparison operators, DISTINCT FROM, BETWEEN, NOT, IS [NOT] NULL
  std::vector<std::int32_t> a_vals = {10, 20, 30, 99, 99, 50};
  std::vector<bool> a_valids       = {true, true, true, false, false, true};
  std::vector<std::int32_t> b_vals = {10, 25, 20, 99, 30, 50};
  std::vector<bool> b_valids       = {true, true, true, false, true, false};

  auto batch = make_two_int32_batch_with_nulls(*space, a_vals, a_valids, b_vals, b_valids);
  auto ro    = batch->to_read_only();
  auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto const int_t = logical_type::make(type_id::INTEGER);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(
    make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(
    sirius::comparison_type::not_equal, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::le, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(
    sirius::comparison_type::distinct_from, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(sirius::comparison_type::not_distinct_from,
                           make_ref_typed(0, int_t),
                           make_ref_typed(1, int_t)));
  exprs.push_back(
    make_between(make_ref_typed(0, int_t), make_int_const(10), make_int_const(30), true, true));
  exprs.push_back(
    make_between(make_ref_typed(0, int_t), make_int_const(10), make_int_const(30), false, false));
  exprs.push_back(make_unary(
    sirius::ast::unary_op::kind::op_not,
    make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(20))));
  exprs.push_back(make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
  exprs.push_back(
    make_unary(sirius::ast::unary_op::kind::op_is_not_null, make_ref_typed(0, int_t)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);
    auto const jv = copy_bool_column_to_host(jcol);
    auto const mv = copy_bool_column_to_host(mcol);
    for (std::size_t r = 0; r < jv.size(); ++r) {
      if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
    }
  }

  SECTION(
    "narrow-domain comparison and BETWEEN preserve narrow_domain_comparison_count under NVRTC_JIT")
  {
    auto const bigint_t                = logical_type::make(type_id::BIGINT);
    auto const date_t                  = logical_type::make(type_id::DATE);
    std::vector<std::int16_t> narrow_a = {-10, 5, 15, 20, 100};
    std::vector<std::int16_t> narrow_b = {-5, 5, 20, 10, 100};
    auto col_na = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_a);
    auto col_nb = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_b);
    cudf::table_view narrow_tv{{col_na->view(), col_nb->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> narrow_exprs;
    // 1. narrow ref vs constant
    narrow_exprs.push_back(
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, bigint_t), make_bigint_const(10)));
    // 2. narrow ref vs narrow ref
    narrow_exprs.push_back(
      make_cmp(sirius::comparison_type::le, make_ref_typed(0, date_t), make_ref_typed(1, date_t)));
    // 3. narrow BETWEEN
    narrow_exprs.push_back(make_between(
      make_ref_typed(0, bigint_t), make_bigint_const(0), make_bigint_const(20), true, false));

    exp_executor narrow_mat(
      narrow_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    auto n_mat_out = narrow_mat.evaluate(narrow_tv);

    exp_executor narrow_jit(
      narrow_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto n_jit_out = narrow_jit.evaluate(narrow_tv);

    CHECK(narrow_jit.restored_reference_cast_count_for_testing() == 0);
    CHECK(narrow_jit.narrow_domain_comparison_count_for_testing() == 3);
    CHECK(narrow_mat.narrow_domain_comparison_count_for_testing() == 3);

    for (cudf::size_type c = 0; c < 3; ++c) {
      CHECK(copy_bool_column_to_host(n_jit_out->view().column(c)) ==
            copy_bool_column_to_host(n_mat_out->view().column(c)));
    }
  }

  SECTION(
    "select() with NVRTC_JIT evaluates comparison, BETWEEN, NOT, and IS [NOT] NULL predicates")
  {
    auto pred =
      make_between(make_ref_typed(0, int_t), make_int_const(15), make_int_const(50), true, true);
    exp_executor sel_mat(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor sel_jit(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto sel_mat_out = sel_mat.select(tv);
    auto sel_jit_out = sel_jit.select(tv);
    REQUIRE(sel_jit_out->num_rows() == sel_mat_out->num_rows());
    CHECK(copy_column_to_host<std::int32_t>(sel_jit_out->view().column(0)) ==
          copy_column_to_host<std::int32_t>(sel_mat_out->view().column(0)));
  }
}

TEST_CASE("nvrtc_jit - conjunction, case_expr, coalesce, and in_list match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][ticket7]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: nullable INT32 (with Carrier Restoration from INT16!)
  // Column 1: nullable INT32
  std::vector<std::int16_t> col0_vals = {10, 20, 30, 40, 50, 10, 20, 30};
  std::vector<bool> col0_valids       = {true, false, true, false, true, true, false, false};
  std::vector<std::int32_t> col1_vals = {10, 25, 99, 40, 55, 99, 20, 99};
  std::vector<bool> col1_valids       = {true, true, false, false, true, false, true, false};
  auto const n_rows                   = static_cast<cudf::size_type>(col0_vals.size());

  auto mask0             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr0            = static_cast<cudf::bitmask_type*>(mask0.data());
  cudf::size_type nulls0 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col0_valids[i]) {
      cudf::set_null_mask(mptr0, i, i + 1, false, stream);
      ++nulls0;
    }
  }
  auto col0 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, n_rows, std::move(mask0), nulls0, stream, mr);
  REQUIRE(cudaMemcpy(col0->mutable_view().data<std::int16_t>(),
                     col0_vals.data(),
                     n_rows * sizeof(std::int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  auto mask1             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr1            = static_cast<cudf::bitmask_type*>(mask1.data());
  cudf::size_type nulls1 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col1_valids[i]) {
      cudf::set_null_mask(mptr1, i, i + 1, false, stream);
      ++nulls1;
    }
  }
  auto col1 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows, std::move(mask1), nulls1, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int32_t>(),
                     col1_vals.data(),
                     n_rows * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view()}};

  auto const int_t  = logical_type::make(type_id::INTEGER);
  auto const bool_t = logical_type::make(type_id::BOOLEAN);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;

  // 0: Kleene AND: (col0 == 10) AND (col1 == 10)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)));
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(10)));
    exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch)));
  }

  // 1: Kleene OR: (col0 == 10) OR (col1 == 25) OR NULL
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)));
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(25)));
    ch.push_back(make_null_const(bool_t));
    exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch)));
  }

  // 2: CASE WHEN col0 == 10 THEN col1 WHEN col1 == 25 THEN col0 ELSE -1 END
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(
      {make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)),
       make_ref_typed(1, int_t)});
    cases.push_back(
      {make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(25)),
       make_ref_typed(0, int_t)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_int_const(-1), int_t}));
  }

  // 3: COALESCE(col0, col1, 999)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(make_ref_typed(0, int_t));
    ch.push_back(make_ref_typed(1, int_t));
    ch.push_back(make_int_const(999));
    exprs.push_back(make_coalesce(std::move(ch), int_t));
  }

  // 4: COALESCE(col0, col1) (leaving residual nulls)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(make_ref_typed(0, int_t));
    ch.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_coalesce(std::move(ch), int_t));
  }

  // 5: col0 IN (10, 30, 50) (all constants)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_int_const(10));
    vals.push_back(make_int_const(30));
    vals.push_back(make_int_const(50));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false));
  }

  // 6: col0 NOT IN (10, 30, 50) (all constants)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_int_const(10));
    vals.push_back(make_int_const(30));
    vals.push_back(make_int_const(50));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true));
  }

  // 7: col0 IN (col1) (column haystack)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false));
  }

  // 8: col0 NOT IN (col1) (column haystack)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true));
  }

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);
  CHECK(mat_exec.restored_reference_cast_count_for_testing() == 1);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);
  // NVRTC_JIT must compile all 9 expressions in a single kernel and restore col0 in registers!
  CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    REQUIRE(jcol.type() == mcol.type());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);
    if (jcol.type().id() == cudf::type_id::BOOL8) {
      auto const jv = copy_bool_column_to_host(jcol);
      auto const mv = copy_bool_column_to_host(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    } else {
      auto const jv = copy_column_to_host<std::int32_t>(jcol);
      auto const mv = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    }
  }
}

TEST_CASE("nvrtc_jit - lazy branching and poison-safe control flow for CASE, COALESCE, AND/OR, IN",
          "[expression_evaluator][nvrtc_jit][ticket7]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t   = logical_type::make(type_id::INTEGER);
  auto const bool_t  = logical_type::make(type_id::BOOLEAN);
  auto const int_max = std::numeric_limits<std::int32_t>::max();

  // Helper: overflowing sub-expression `col0 + INT_MAX` (overflows whenever col0 > 0)
  auto make_ovf_int = [&]() {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(int_max));
    return make_func(sirius::function_id::add, std::move(args), int_t);
  };

  // Helper: overflowing boolean sub-expression `(col0 + INT_MAX) > 0`
  auto make_ovf_bool = [&]() {
    return make_cmp(sirius::comparison_type::gt, make_ovf_int(), make_int_const(0));
  };

  auto eval_one_col = [&](std::vector<std::int32_t> const& vals,
                          std::vector<bool> const& valids,
                          ast_node const& expr) {
    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(tv);
  };

  // Filters with `expr` as its predicate and returns the number of surviving rows.
  auto select_one_col = [&](std::vector<std::int32_t> const& vals,
                            std::vector<bool> const& valids,
                            ast_node const& expr) {
    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.select(tv)->num_rows();
  };

  SECTION(
    "Kleene AND/OR: a projection evaluates every operand, a filter or CASE WHEN condition skips a "
    "decided one")
  {
    // col0 = {10, 20}: col0 + INT_MAX overflows on both rows! Like DuckDB, a projection evaluates
    // every AND/OR operand on every row, while a filter predicate or a CASE WHEN condition runs a
    // later operand only on the rows the earlier ones leave undecided.
    // 1. FALSE AND (col0 + INT_MAX > 0) throws in a projection and keeps no row in a filter.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }

    // 2. (col0 + INT_MAX > 0) AND FALSE throws: the left operand is evaluated on every row, so its
    // overflow is an error even though the FALSE right operand decides the value.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ovf_bool());
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 3. TRUE OR (col0 + INT_MAX > 0) throws in a projection and keeps every row in a filter.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
    }

    // 4. (col0 + INT_MAX > 0) OR TRUE throws: the left operand is evaluated on every row, so its
    // overflow is an error even though the TRUE right operand decides the value.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ovf_bool());
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 5. Undominated overflow: TRUE AND (col0 + INT_MAX > 0) throws invalid_input_exception!
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 6. NULL AND (col0 + INT_MAX > 0) throws in a projection. A filter runs a later AND operand
    // only on rows where every earlier one is TRUE, as DuckDB does, so it keeps no row.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_null_const(bool_t));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }

    // 7. col0 BETWEEN (col0 + INT_MAX) AND -1 throws: BETWEEN evaluates both bounds on every row,
    // so the lower bound's overflow is an error even though the FALSE upper bound decides the
    // value. The NULL row keeps the input nullable, which takes the three-valued path.
    {
      auto expr = make_between(make_ref_typed(0, int_t),
                               make_ovf_int(),
                               make_int_const(-1),
                               /*lower_inclusive=*/true,
                               /*upper_inclusive=*/true);
      REQUIRE_THROWS_AS(eval_one_col({10, 20, 0}, {true, true, false}, *expr),
                        sirius::invalid_input_exception);
    }

    // 8. CASE WHEN (col0 < 0) AND (col0 + INT_MAX > 0) THEN 1 ELSE 0 END -> 0: the WHEN condition
    // skips the overflowing operand like a filter does.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch)), make_int_const(1)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{0, 0});
    }
  }

  SECTION(
    "a filter runs an operand that can raise only on the rows the earlier operands leave "
    "undecided, whatever the operands between them that cannot raise")
  {
    // An operand that cannot raise runs on every row, decided or not. It must leave an operand that
    // can raise running exactly where DuckDB's Select evaluates it. col0 + INT_MAX overflows for
    // every col0 > 0.
    auto const conj = [&](sirius::ast::conjunction::kind kind, auto... operands) {
      std::vector<std::unique_ptr<ast_node>> ch;
      (ch.push_back(std::move(operands)), ...);
      return make_conj(kind, std::move(ch));
    };
    auto const col0_cmp = [&](sirius::comparison_type op, std::int32_t constant) {
      return make_cmp(op, make_ref_typed(0, int_t), make_int_const(constant));
    };
    constexpr auto op_and = sirius::ast::conjunction::kind::op_and;
    constexpr auto op_or  = sirius::ast::conjunction::kind::op_or;
    constexpr auto lt     = sirius::comparison_type::lt;
    constexpr auto gt     = sirius::comparison_type::gt;

    // 1. AND: the first operand is FALSE on the row that would overflow, TRUE on the other.
    {
      auto expr = conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100), make_ovf_bool());
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
    }
    // 2. AND: the middle operand is the one that decides the row.
    {
      auto expr = conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }
    // 3. AND after a NULL: Select stops at the first operand that is not TRUE, whether the middle
    // operand then makes the Kleene value FALSE or leaves it NULL.
    {
      auto expr = conj(op_and, make_null_const(bool_t), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
      expr = conj(op_and, make_null_const(bool_t), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }
    // 4. AND with every earlier operand TRUE: the operand that can raise runs, and raises.
    {
      auto expr = conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 100), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 5. OR: the first or the middle operand is TRUE, so the last one never runs.
    {
      auto expr = conj(op_or, col0_cmp(gt, 0), col0_cmp(lt, -100), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, col0_cmp(lt, 0), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, make_null_const(bool_t), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
    }
    // 6. OR with no earlier operand TRUE: the operand that can raise runs, and raises.
    {
      auto expr = conj(op_or, col0_cmp(lt, 0), col0_cmp(gt, 100), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      expr = conj(op_or, make_null_const(bool_t), col0_cmp(lt, 0), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 7. Nested: an inner AND or OR of operands that cannot raise decides for the outer one.
    {
      auto expr = conj(
        op_and, conj(op_or, col0_cmp(gt, 0), col0_cmp(lt, -100)), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
      expr = conj(op_or, conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 100)), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100)), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 8. A CASE WHEN condition skips the operand like a filter does.
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100), make_ovf_bool()), make_int_const(1)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, -5}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{0, 1});
    }
  }

  SECTION(
    "an operand that runs on a row the earlier operands decide still raises only for the work it "
    "selects on that row")
  {
    // col0 = {10, -5}: col0 < 0 decides the AND for the first row, the only row on which
    // col0 + INT_MAX overflows.
    auto const decided_and = [&](std::unique_ptr<ast_node> later_value) {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, std::move(later_value), make_int_const(0)));
      return make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
    };
    auto const projected = [&](ast_node const& expr) {
      auto const out = eval_one_col({10, -5}, {true, true}, expr);
      return copy_column_to_host<std::int8_t>(out->view().column(0));
    };

    // 1. TRY turns the overflow into NULL, so the operand cannot raise and a filter runs it on
    // both rows.
    {
      auto expr = decided_and(make_unary(sirius::ast::unary_op::kind::op_try, make_ovf_int()));
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 1});
    }
    // 2. A projection runs a CASE that can raise on both rows. The CASE does not take its
    // overflowing branch on the first row.
    {
      std::vector<sirius::ast::case_expr::when_then> whens;
      whens.push_back(
        {make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ovf_int()});
      auto expr = decided_and(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(whens), make_int_const(0), int_t}));
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 1});
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
    }
    // 3. A projection runs a COALESCE that can raise on both rows. Its first value is never NULL,
    // so it never reaches the overflowing fallback.
    {
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_ref_typed(0, int_t));
      values.push_back(make_ovf_int());
      auto expr = decided_and(make_coalesce(std::move(values), int_t));
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 0});
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 0);
    }
  }

  SECTION("CASE WHEN: overflow in unselected THEN/ELSE or later WHEN does not throw")
  {
    // col0 = {10, 20}: col0 > 0 is TRUE for all rows.
    // 1. Overflow in ELSE branch when WHEN is TRUE -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ref_typed(0, int_t)});
      auto expr =
        std::make_unique<ast_node>(sirius::ast::case_expr{std::move(cases), make_ovf_int(), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 2. Overflow in unselected THEN branch when WHEN is FALSE -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ovf_int()});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 3. Overflow in second WHEN condition after first WHEN matched -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
         make_int_const(100)});
      cases.push_back({make_ovf_bool(), make_int_const(200)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{100, 100});
    }

    // 4. Overflow in SELECTED THEN branch throws invalid_input_exception (unless wrapped in TRY)!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(15)),
         make_ovf_int()});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);

      auto try_expr = make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
      auto try_out  = eval_one_col({10, 20}, {true, true}, *try_expr);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
      CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 10);
    }

    // 5. Overflow in an evaluated WHEN condition before any match throws invalid_input_exception!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({make_ovf_bool(), make_int_const(100)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
  }

  SECTION("COALESCE: overflow in unreached fallback does not throw; selected overflow throws")
  {
    // 1. col0 is non-null on all rows: COALESCE(col0, col0 + INT_MAX) does NOT throw!
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ref_typed(0, int_t));
      ch.push_back(make_ovf_int());
      auto expr = make_coalesce(std::move(ch), int_t);
      auto out  = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 2. When child 0 is NULL on row 1 and child 1 overflows on row 1, throws!
    {
      auto batch = make_two_int32_batch_with_nulls(
        *space, {10, 99}, {true, false}, {0, int_max}, {true, true});
      auto ro = batch->to_read_only();
      auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(1, int_t));
      add_args.push_back(make_int_const(10));
      auto ovf_col1 = make_func(sirius::function_id::add, std::move(add_args), int_t);

      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ref_typed(0, int_t));
      ch.push_back(std::move(ovf_col1));
      auto expr = make_coalesce(std::move(ch), int_t);

      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

      // Wrapped in TRY -> row 0 is 10, row 1 becomes NULL!
      auto try_expr = make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
      exp_executor try_exec(
        *try_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
      CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 10);
    }
  }

  SECTION("CASE WHEN with function_id::error throws when WHEN is true and succeeds when false/null")
  {
    auto make_error_case = [&]() {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(50)),
         make_func(sirius::function_id::error, one(make_str_const("boom")), int_t)});
      return std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
    };

    // All rows have col0 <= 50 or NULL -> WHEN is never true -> succeeds!
    {
      auto expr = make_error_case();
      auto out  = eval_one_col({10, 50, 999}, {true, true, false}, *expr);
      CHECK(out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, true, false});
      auto const vals = copy_column_to_host<std::int32_t>(out->view().column(0));
      CHECK(vals[0] == 10);
      CHECK(vals[1] == 50);
    }

    // One valid row has col0 = 60 > 50 -> the subquery produced more than one row, which is a
    // user-data error (DuckDB's InvalidInputException), not a Sirius invariant violation.
    {
      auto expr = make_error_case();
      REQUIRE_THROWS_AS(eval_one_col({10, 60, 20}, {true, true, true}, *expr),
                        sirius::invalid_input_exception);
    }
  }

  SECTION("IN and NOT IN three-valued SQL semantics with NULL in list and narrow-domain carrier")
  {
    // x IN (10, NULL):
    //   x = 10 -> TRUE
    //   x = 20 -> NULL
    //   x = NULL -> NULL
    {
      std::vector<std::unique_ptr<ast_node>> vals;
      vals.push_back(make_int_const(10));
      vals.push_back(make_null_const(int_t));
      auto in_expr = make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false);
      auto out     = eval_one_col({10, 20, 99}, {true, true, false}, *in_expr);
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_bool_column_to_host(out->view().column(0))[0] == 1U);
    }

    // x NOT IN (10, NULL):
    //   x = 10 -> FALSE
    //   x = 20 -> NULL
    //   x = NULL -> NULL
    {
      std::vector<std::unique_ptr<ast_node>> vals;
      vals.push_back(make_int_const(10));
      vals.push_back(make_null_const(int_t));
      auto not_in_expr = make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true);
      auto out         = eval_one_col({10, 20, 99}, {true, true, false}, *not_in_expr);
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_bool_column_to_host(out->view().column(0))[0] == 0U);
    }

    // x IN (10, col0 + INT_MAX) and x IN (col0 + INT_MAX, 10) throw even where the match 10
    //   decides the value: like DuckDB, an IN evaluates every list value that can overflow on
    //   every row, in a projection and in a filter alike.
    {
      std::vector<std::unique_ptr<ast_node>> vals1;
      vals1.push_back(make_int_const(10));
      vals1.push_back(make_ovf_int());
      auto in1 = make_in(make_ref_typed(0, int_t), std::move(vals1), /*negated=*/false);
      REQUIRE_THROWS_AS(eval_one_col({10, 10}, {true, true}, *in1),
                        sirius::invalid_input_exception);
      REQUIRE_THROWS_AS(select_one_col({10, 10}, {true, true}, *in1),
                        sirius::invalid_input_exception);

      std::vector<std::unique_ptr<ast_node>> vals2;
      vals2.push_back(make_ovf_int());
      vals2.push_back(make_int_const(10));
      auto in2 = make_in(make_ref_typed(0, int_t), std::move(vals2), /*negated=*/false);
      REQUIRE_THROWS_AS(eval_one_col({10, 10}, {true, true}, *in2),
                        sirius::invalid_input_exception);
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *in2),
                        sirius::invalid_input_exception);
    }

    // IN across DATE, TIMESTAMP, DECIMAL64, DOUBLE, and BOOL8 matching MATERIALIZE
    {
      auto const date_t  = logical_type::make(type_id::DATE);
      auto const ts_t    = logical_type::make(type_id::TIMESTAMP);
      auto const dec64_t = logical_type::make_decimal(18, 2);
      auto const dbl_t   = logical_type::make(type_id::DOUBLE);

      auto col_d = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                               3,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      std::vector<std::int32_t> d_v = {18000, 19000, 20000};
      REQUIRE(cudaMemcpy(col_d->mutable_view().data<std::int32_t>(),
                         d_v.data(),
                         3 * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_ts =
        cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                                    3,
                                    cudf::mask_state::UNALLOCATED,
                                    stream,
                                    mr);
      std::vector<std::int64_t> ts_v = {1000000LL, 2000000LL, 3000000LL};
      REQUIRE(cudaMemcpy(col_ts->mutable_view().data<std::int64_t>(),
                         ts_v.data(),
                         3 * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_dec = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                                   3,
                                                   cudf::mask_state::UNALLOCATED,
                                                   stream,
                                                   mr);
      std::vector<std::int64_t> dec_v = {125, 250, 500};
      REQUIRE(cudaMemcpy(col_dec->mutable_view().data<std::int64_t>(),
                         dec_v.data(),
                         3 * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_dbl = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::FLOAT64}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      std::vector<double> dbl_v = {1.5, 2.5, 3.5};
      REQUIRE(cudaMemcpy(col_dbl->mutable_view().data<double>(),
                         dbl_v.data(),
                         3 * sizeof(double),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      cudf::table_view multi_tv{{col_d->view(), col_ts->view(), col_dec->view(), col_dbl->view()}};

      duckdb::vector<std::unique_ptr<ast_node>> in_exprs;
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_date_const(18000));
        v.push_back(make_date_const(20000));
        in_exprs.push_back(make_in(make_ref_typed(0, date_t), std::move(v), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(std::make_unique<ast_node>(
          sirius::ast::constant{sirius::value{sirius::timestamp_us_value{2000000LL}}, ts_t}));
        in_exprs.push_back(make_in(make_ref_typed(1, ts_t), std::move(v), true));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_dec64_const(125, 18, 2));
        v.push_back(make_dec64_const(999, 18, 2));
        in_exprs.push_back(make_in(make_ref_typed(2, dec64_t), std::move(v), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_double_const(2.5));
        v.push_back(make_double_const(3.5));
        in_exprs.push_back(make_in(make_ref_typed(3, dbl_t), std::move(v), false));
      }

      exp_executor m_exec(
        in_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor j_exec(
        in_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto m_out = m_exec.evaluate(multi_tv);
      auto j_out = j_exec.evaluate(multi_tv);
      for (cudf::size_type c = 0; c < 4; ++c) {
        CHECK(copy_bool_column_to_host(j_out->view().column(c)) ==
              copy_bool_column_to_host(m_out->view().column(c)));
      }
    }
  }
}

TEST_CASE("nvrtc_jit - DECIMAL(32/64/128) arithmetic, scale alignment, and comparisons",
          "[expression_evaluator][nvrtc_jit][ticket8][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  SECTION("DECIMAL32, DECIMAL64, DECIMAL128 arithmetic (+, -, *, /, %, abs) and TPC-H Q1 shape")
  {
    // Col 0: DECIMAL32(8, 2) narrowed carrier inside a DECIMAL(15, 2) (DECIMAL64) logical column!
    // Col 1: DECIMAL64(18, 2)
    // Col 2: DECIMAL128(38, 2)
    std::vector<std::int32_t> col0_vals = {10000, -2500, 0, 50000};
    std::vector<std::int64_t> col1_vals = {5, 10, 15, 20};
    std::vector<__int128_t> col2_vals   = {100, -200, 300, 400};
    auto const n_rows                   = static_cast<cudf::size_type>(col0_vals.size());

    auto col0 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL32, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col0->mutable_view().data<std::int32_t>(),
                       col0_vals.data(),
                       n_rows * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto col1 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int64_t>(),
                       col1_vals.data(),
                       n_rows * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto col2 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL128, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col2->mutable_view().data<__int128_t>(),
                       col2_vals.data(),
                       n_rows * sizeof(__int128_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

    auto const dec32_t  = logical_type::make_decimal(8, 2);
    auto const dec64_2  = logical_type::make_decimal(18, 2);
    auto const dec64_4  = logical_type::make_decimal(18, 4);
    auto const dec128_2 = logical_type::make_decimal(38, 2);

    auto make_bin = [&](sirius::function_id fid,
                        std::unique_ptr<ast_node> l,
                        std::unique_ptr<ast_node> r,
                        logical_type ret) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(std::move(l));
      args.push_back(std::move(r));
      return make_func(fid, std::move(args), ret);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 0: DECIMAL32 add: col0 (as dec32) + 0.50
    exprs.push_back(make_bin(
      sirius::function_id::add, make_ref_typed(0, dec32_t), make_dec32_const(50, 8, 2), dec32_t));
    // 1: DECIMAL64 TPC-H Q1 shape: col0 (restored from dec32 to dec64) * (1.00 - col1) ->
    // DECIMAL(18, 4)
    exprs.push_back(make_bin(sirius::function_id::mul,
                             make_ref_typed(0, dec64_2),
                             make_bin(sirius::function_id::sub,
                                      make_dec64_const(100, 18, 2),
                                      make_ref_typed(1, dec64_2),
                                      dec64_2),
                             dec64_4));
    // 2: DECIMAL64 div: col0 (as dec64_2) / 2 (scale 0) -> dec64_2
    exprs.push_back(make_bin(
      sirius::function_id::div, make_ref_typed(0, dec64_2), make_dec64_const(2, 18, 0), dec64_2));
    // 2b: DECIMAL64 div with output scale != s_l - s_r: col0 (scale 2) / 2 (scale 0) -> dec64_4
    // (scale 4)
    exprs.push_back(make_bin(
      sirius::function_id::div, make_ref_typed(0, dec64_2), make_dec64_const(2, 18, 0), dec64_4));
    // 3: DECIMAL64 mod: col0 (as dec64_2) % 0.07 -> dec64_2
    exprs.push_back(make_bin(
      sirius::function_id::mod, make_ref_typed(0, dec64_2), make_dec64_const(7, 18, 2), dec64_2));
    // 4: DECIMAL64 abs: abs(col0)
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, dec64_2));
      exprs.push_back(make_func(sirius::function_id::abs, std::move(args), dec64_2));
    }
    // 5: DECIMAL128 add: col2 + 1.25
    exprs.push_back(make_bin(sirius::function_id::add,
                             make_ref_typed(2, dec128_2),
                             make_dec128_const(125, 38, 2),
                             dec128_2));
    // 6: DECIMAL128 abs: abs(col2)
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(2, dec128_2));
      exprs.push_back(make_func(sirius::function_id::abs, std::move(args), dec128_2));
    }
    // 7: Cross-scale DECIMAL64 comparison: col0 (scale 2) > 50.000 (scale 3)
    exprs.push_back(make_cmp(
      sirius::comparison_type::gt, make_ref_typed(0, dec64_2), make_dec64_const(50000, 18, 3)));

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    auto mat_out = mat_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    // MATERIALIZE allocates a temporary column to restore col0 from DECIMAL32 to DECIMAL64
    CHECK(mat_exec.restored_reference_cast_count_for_testing() == 1);

    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(jit_out != nullptr);
    // NVRTC_JIT restores col0 inline in registers and compiles all 8 expressions in one kernel!
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

    REQUIRE(jit_out->num_columns() == mat_out->num_columns());
    for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(n_rows * elem_size);
      std::vector<std::uint8_t> mbytes(n_rows * elem_size);
      REQUIRE(cudaMemcpy(
                jbytes.data(), jcol.head<std::uint8_t>(), jbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                mbytes.data(), mcol.head<std::uint8_t>(), mbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      CHECK(jbytes == mbytes);
    }
  }

  SECTION("DECIMAL arithmetic overflow throws invalid_input_exception and TRY suppresses it")
  {
    auto const dec32_t = logical_type::make_decimal(9, 2);
    // Carrier max for DECIMAL32 (int32_t) is INT32_MAX (2,147,483,647)
    auto input = make_decimal32_batch(*space, 2, {100, std::numeric_limits<std::int32_t>::max()});
    auto input_ro = input->to_read_only();
    auto tv       = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    std::vector<std::unique_ptr<ast_node>> add_args;
    add_args.push_back(make_ref_typed(0, dec32_t));
    add_args.push_back(make_dec32_const(1, 9, 2));
    auto add_expr = make_func(sirius::function_id::add, std::move(add_args), dec32_t);

    exp_executor exec(
      *add_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

    auto try_add = make_unary(sirius::ast::unary_op::kind::op_try, std::move(add_expr));
    exp_executor try_exec(
      *try_add, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto try_out = try_exec.evaluate(tv);
    CHECK(try_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 101);

    // 128-bit multiplication overflow on DECIMAL128 throws and TRY suppresses it!
    auto const dec128_t = logical_type::make_decimal(38, 2);
    __int128_t const max128 =
      (static_cast<__int128_t>(std::numeric_limits<std::int64_t>::max()) << 64) |
      static_cast<__int128_t>(~0ULL);
    auto input128    = make_decimal128_batch(*space, 2, {100, max128});
    auto input128_ro = input128->to_read_only();
    auto tv128       = input128_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    std::vector<std::unique_ptr<ast_node>> mul128_args;
    mul128_args.push_back(make_ref_typed(0, dec128_t));
    mul128_args.push_back(make_dec128_const(2, 38, 0));
    auto mul128_expr = make_func(sirius::function_id::mul, std::move(mul128_args), dec128_t);

    exp_executor exec128(
      *mul128_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec128.evaluate(tv128), sirius::invalid_input_exception);

    auto try_mul128 = make_unary(sirius::ast::unary_op::kind::op_try, std::move(mul128_expr));
    exp_executor try_exec128(
      *try_mul128, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto try_out128 = try_exec128.evaluate(tv128);
    CHECK(try_out128->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out128->view().column(0)) == std::vector<bool>{true, false});
    CHECK(static_cast<std::int64_t>(
            copy_column_to_host<__int128_t>(try_out128->view().column(0))[0]) == 200);
  }
}

TEST_CASE(
  "nvrtc_jit - checked CAST and TRY_CAST across numeric, boolean, decimal, and temporal types",
  "[expression_evaluator][nvrtc_jit][ticket8][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  SECTION("carrier_restore and valid semantic casts match MATERIALIZE")
  {
    // Col 0: INT16 carrier for DATE
    // Col 1: INT32
    // Col 2: DOUBLE
    // Col 3: DECIMAL64(18, 2)
    std::vector<std::int16_t> c0 = {0, 18000, -100};
    std::vector<std::int32_t> c1 = {0, 42, -7};
    std::vector<double> c2       = {0.0, 12.5, -3.25};
    std::vector<std::int64_t> c3 = {0, 1250, -375};

    auto col0 = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, c0);
    auto col1 = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT32}, c1);
    auto col2 = make_carrier_column(*space, cudf::data_type{cudf::type_id::FLOAT64}, c2);
    auto col3 = cudf::make_fixed_point_column(
      cudf::data_type{cudf::type_id::DECIMAL64, -2}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col3->mutable_view().data<std::int64_t>(),
                       c3.data(),
                       3 * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col0->view(), col1->view(), col2->view(), col3->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 0: carrier_restore INT16 -> DATE
    exprs.push_back(
      std::make_unique<ast_node>(sirius::ast::cast{make_ref(0),
                                                   logical_type::make(type_id::DATE),
                                                   /*try_cast=*/false,
                                                   sirius::ast::cast_kind::carrier_restore}));
    // 1: semantic INT32 -> BIGINT
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::BIGINT),
                              false));
    // 2: semantic INT32 -> DOUBLE
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::DOUBLE),
                              false));
    // 3: semantic INT32 -> BOOLEAN
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::BOOLEAN),
                              false));
    // 4: semantic INT32 -> DECIMAL(9, 2)
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make_decimal(9, 2),
                              false));
    // 5: semantic DECIMAL(18, 2) -> DECIMAL(18, 4) (scale up)
    exprs.push_back(make_cast(make_ref_typed(3, logical_type::make_decimal(18, 2)),
                              logical_type::make_decimal(18, 4),
                              false));
    // 6: semantic DECIMAL(18, 2) -> DOUBLE
    exprs.push_back(make_cast(make_ref_typed(3, logical_type::make_decimal(18, 2)),
                              logical_type::make(type_id::DOUBLE),
                              false));
    // 7: semantic DOUBLE -> DECIMAL(18, 2)
    exprs.push_back(make_cast(make_ref_typed(2, logical_type::make(type_id::DOUBLE)),
                              logical_type::make_decimal(18, 2),
                              false));

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(jit_out->num_columns() == mat_out->num_columns());
    for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(3 * elem_size);
      std::vector<std::uint8_t> mbytes(3 * elem_size);
      REQUIRE(cudaMemcpy(
                jbytes.data(), jcol.head<std::uint8_t>(), jbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                mbytes.data(), mcol.head<std::uint8_t>(), mbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      CHECK(jbytes == mbytes);
    }
  }

  SECTION("TRY_CAST turns only its own conversion failure into NULL")
  {
    auto const int_t             = logical_type::make(type_id::INTEGER);
    auto const smallint_t        = logical_type::make(type_id::SMALLINT);
    auto const try_cast_x_plus_1 = [&] {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, int_t));
      args.push_back(make_int_const(1));
      return make_cast(make_func(sirius::function_id::add, std::move(args), int_t),
                       smallint_t,
                       /*try_cast=*/true);
    };
    auto const evaluate = [&](std::vector<std::int32_t> const& vals,
                              std::vector<bool> const& valids) {
      auto batch = make_int32_batch_with_nulls(*space, vals, valids);
      auto ro    = batch->to_read_only();
      auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
      auto expr  = try_cast_x_plus_1();
      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      return exec.evaluate(tv);
    };

    // TRY_CAST(x + 1 AS SMALLINT): 40000 + 1 does not fit SMALLINT and becomes NULL, and a NULL
    // input stays NULL.
    auto const out = evaluate({40000, 2, 0}, {true, true, false});
    CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{false, true, false});
    CHECK(copy_column_to_host<std::int16_t>(out->view().column(0))[1] == 3);

    // The overflow of x + 1 belongs to the TRY_CAST's input, which DuckDB still raises, so the
    // error names the addition and not the cast.
    REQUIRE_THROWS_WITH(
      evaluate({std::numeric_limits<std::int32_t>::max(), 2, 0}, {true, true, false}),
      "[expression_evaluator]: Overflow in NVRTC evaluation of INTEGER + INTEGER -> INTEGER");
  }

  SECTION("checked integer, float, and decimal CAST overflow throws and TRY_CAST returns NULL")
  {
    auto const int_t     = logical_type::make(type_id::INTEGER);
    auto const tinyint_t = logical_type::make(type_id::TINYINT);
    auto const uint_t    = logical_type::make(type_id::UINTEGER);
    auto const dec4_2    = logical_type::make_decimal(5, 2);  // max 999.99

    // Input INT32: {42, 200, -5}
    //   - CAST to TINYINT: 200 overflows!
    //   - CAST to UINTEGER: -5 overflows!
    //   - CAST to DECIMAL(5, 2): 42 -> 4200, 200 -> 20000, -5 -> -500 (all fit), but 1000
    //   overflows!
    auto batch = make_int32_batch_with_nulls(*space, {42, 200, -5, 1000}, {true, true, true, true});
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();

    // 1. Strict CAST to TINYINT throws
    {
      auto expr = make_cast(make_ref_typed(0, int_t), tinyint_t, /*try_cast=*/false);
      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 2. Strict CAST to UINTEGER throws on -5
    {
      auto expr = make_cast(make_ref_typed(0, int_t), uint_t, /*try_cast=*/false);
      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 3. Strict CAST to DECIMAL(5, 2) throws on 1000
    {
      auto expr = make_cast(make_ref_typed(0, int_t), dec4_2, /*try_cast=*/false);
      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 4. TRY_CAST converts out-of-range rows to NULL without throwing!
    {
      duckdb::vector<std::unique_ptr<ast_node>> try_exprs;
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), tinyint_t, /*try_cast=*/true));
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), uint_t, /*try_cast=*/true));
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), dec4_2, /*try_cast=*/true));

      exp_executor exec(
        try_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto out = exec.evaluate(tv);
      REQUIRE(out != nullptr);
      REQUIRE(out->num_columns() == 3);

      // Col 0 (TINYINT): {42, NULL, -5, NULL}
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) ==
            std::vector<bool>{true, false, true, false});
      auto const c0_vals = copy_column_to_host<std::int8_t>(out->view().column(0));
      CHECK(c0_vals[0] == 42);
      CHECK(c0_vals[2] == -5);

      // Col 1 (UINTEGER): {42, 200, NULL, 1000}
      CHECK(out->view().column(1).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(1)) ==
            std::vector<bool>{true, true, false, true});
      auto const c1_vals = copy_column_to_host<std::uint32_t>(out->view().column(1));
      CHECK(c1_vals[0] == 42U);
      CHECK(c1_vals[1] == 200U);
      CHECK(c1_vals[3] == 1000U);

      // Col 2 (DECIMAL(5, 2)): {4200, 20000, -500, NULL}
      CHECK(out->view().column(2).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(2)) ==
            std::vector<bool>{true, true, true, false});
      auto const c2_vals = copy_column_to_host<std::int32_t>(out->view().column(2));
      CHECK(c2_vals[0] == 4200);
      CHECK(c2_vals[1] == 20000);
      CHECK(c2_vals[2] == -500);
    }

    // 5. Float/Double -> Integer, Float, and Decimal overflow checks and TRY_CAST
    {
      auto const dbl_t           = logical_type::make(type_id::DOUBLE);
      auto const flt_t           = logical_type::make(type_id::FLOAT);
      auto const i64_t           = logical_type::make(type_id::BIGINT);
      auto const u64_t           = logical_type::make(type_id::UBIGINT);
      std::vector<double> d_vals = {
        12.5,
        1e300,                            // overflows FLOAT, BIGINT, DECIMAL(5,2)
        static_cast<double>(1ULL << 63),  // 2^63: exact power of two just above INT64_MAX!
        -1.0                              // negative: overflows UBIGINT!
      };
      auto col_dbl = make_carrier_column(*space, cudf::data_type{cudf::type_id::FLOAT64}, d_vals);
      cudf::table_view d_tv{{col_dbl->view()}};

      // Strict casts throw invalid_input_exception
      {
        auto c_flt = make_cast(make_ref_typed(0, dbl_t), flt_t, false);
        exp_executor ex(
          *c_flt, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }
      {
        auto c_i64 = make_cast(make_ref_typed(0, dbl_t), i64_t, false);
        exp_executor ex(
          *c_i64, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }
      {
        auto c_u64 = make_cast(make_ref_typed(0, dbl_t), u64_t, false);
        exp_executor ex(
          *c_u64, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }

      // TRY_CAST succeeds and turns overflowing elements into NULL
      duckdb::vector<std::unique_ptr<ast_node>> d_try;
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), flt_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), i64_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), u64_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), dec4_2, true));

      exp_executor d_exec(
        d_try, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto d_out = d_exec.evaluate(d_tv);
      // Col 0 (FLOAT): row 1 (1e300) is NULL
      CHECK(copy_valids_to_host(d_out->view().column(0)) ==
            std::vector<bool>{true, false, true, true});
      // Col 1 (BIGINT): row 1 (1e300) and row 2 (2^63) are NULL
      CHECK(copy_valids_to_host(d_out->view().column(1)) ==
            std::vector<bool>{true, false, false, true});
      CHECK(copy_column_to_host<std::int64_t>(d_out->view().column(1))[0] == 12);
      CHECK(copy_column_to_host<std::int64_t>(d_out->view().column(1))[3] == -1);
      // Col 2 (UBIGINT): row 1 (1e300) and row 3 (-1.0) are NULL; row 2 (2^63) fits UBIGINT!
      CHECK(copy_valids_to_host(d_out->view().column(2)) ==
            std::vector<bool>{true, false, true, false});
      CHECK(copy_column_to_host<std::uint64_t>(d_out->view().column(2))[0] == 12ULL);
      CHECK(copy_column_to_host<std::uint64_t>(d_out->view().column(2))[2] == (1ULL << 63));
      // Col 3 (DECIMAL(5,2)): rows 1 and 2 are NULL
      CHECK(copy_valids_to_host(d_out->view().column(3)) ==
            std::vector<bool>{true, false, false, true});
      CHECK(copy_column_to_host<std::int32_t>(d_out->view().column(3))[0] == 1250);
      CHECK(copy_column_to_host<std::int32_t>(d_out->view().column(3))[3] == -100);
    }

    // 6. DECIMAL -> DECIMAL scale down and DECIMAL -> INT / BOOL casts
    {
      auto const dec18_3 = logical_type::make_decimal(18, 3);
      auto const dec5_1  = logical_type::make_decimal(5, 1);  // max 9999.9 (unscaled 99999)
      auto const bool_t  = logical_type::make(type_id::BOOLEAN);
      // Values at scale 3: 12.345 (12345), -99.900 (-99900), 0.000 (0), 50000.000 (50000000 ->
      // overflows dec5_1)
      auto dec_in    = make_decimal64_batch(*space, 3, {12345, -99900, 0, 50000000});
      auto dec_in_ro = dec_in->to_read_only();
      auto dec_tv    = dec_in_ro.get_data()->cast<gpu_table_representation>().get_table_view();

      auto strict_dec = make_cast(make_ref_typed(0, dec18_3), dec5_1, false);
      exp_executor ex_strict(
        *strict_dec, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(ex_strict.evaluate(dec_tv), sirius::invalid_input_exception);

      duckdb::vector<std::unique_ptr<ast_node>> dec_exprs;
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), dec5_1, true));
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), tinyint_t, true));
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), bool_t, false));

      exp_executor ex_dec(
        dec_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto dec_out = ex_dec.evaluate(dec_tv);
      // Col 0 (DECIMAL(5,1)): {123, -999, 0, NULL}
      CHECK(copy_valids_to_host(dec_out->view().column(0)) ==
            std::vector<bool>{true, true, true, false});
      auto const d5_vals = copy_column_to_host<std::int32_t>(dec_out->view().column(0));
      CHECK(d5_vals[0] == 123);
      CHECK(d5_vals[1] == -999);
      CHECK(d5_vals[2] == 0);
      // Col 1 (TINYINT): {12, -100, 0, NULL}; like DuckDB, the cast rounds to the nearest integer.
      CHECK(copy_valids_to_host(dec_out->view().column(1)) ==
            std::vector<bool>{true, true, true, false});
      auto const ti_vals = copy_column_to_host<std::int8_t>(dec_out->view().column(1));
      CHECK(ti_vals[0] == 12);
      CHECK(ti_vals[1] == -100);
      CHECK(ti_vals[2] == 0);
      // Col 2 (BOOLEAN): {1, 1, 0, 1}
      CHECK(copy_bool_column_to_host(dec_out->view().column(2)) ==
            std::vector<std::uint8_t>{1, 1, 0, 1});
    }
  }

  SECTION(
    "temporal CASTs (DATE -> TIMESTAMP and TIMESTAMP_S/MS/NS -> TIMESTAMP_US) under NVRTC_JIT")
  {
    auto const date_t  = logical_type::make(type_id::DATE);
    auto const ts_s_t  = logical_type::make(type_id::TIMESTAMP_SEC);
    auto const ts_ms_t = logical_type::make(type_id::TIMESTAMP_MS);
    auto const ts_us_t = logical_type::make(type_id::TIMESTAMP);
    auto const ts_ns_t = logical_type::make(type_id::TIMESTAMP_NS);

    auto const date_inf = std::numeric_limits<std::int32_t>::max();
    auto const ts_inf   = std::numeric_limits<std::int64_t>::max();

    // 1. DATE -> TIMESTAMP_{S, MS, US, NS} with +/-infinity and finite values
    {
      std::vector<std::int32_t> days = {-date_inf, -1, 0, 18000, date_inf};
      auto col_d = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                               5,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      REQUIRE(cudaMemcpy(col_d->mutable_view().data<std::int32_t>(),
                         days.data(),
                         5 * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      cudf::table_view tv{{col_d->view()}};

      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_s_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_ms_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_us_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_ns_t, false));

      exp_executor mat_exec(
        exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      for (cudf::size_type c = 0; c < 4; ++c) {
        CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(c)) ==
              copy_column_to_host<std::int64_t>(mat_out->view().column(c)));
      }
    }

    // 2. DATE -> TIMESTAMP out-of-range throws on CAST and returns NULL on TRY_CAST
    {
      std::vector<std::int32_t> days = {0, 110'000'000};
      auto col_d = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                               2,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      REQUIRE(cudaMemcpy(col_d->mutable_view().data<std::int32_t>(),
                         days.data(),
                         2 * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      cudf::table_view tv{{col_d->view()}};

      auto strict_cast = make_cast(make_ref_typed(0, date_t), ts_us_t, /*try_cast=*/false);
      exp_executor strict_exec(
        *strict_cast, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);

      auto try_cast = make_cast(make_ref_typed(0, date_t), ts_us_t, /*try_cast=*/true);
      exp_executor try_exec(
        *try_cast, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
    }

    // 3. TIMESTAMP_NS -> TIMESTAMP_US rounds ties away from epoch and preserves +/-infinity
    {
      std::vector<std::int64_t> ns_vals = {
        -ts_inf, -1500, -1499, -500, -499, 0, 499, 500, 1499, 1500, ts_inf};
      auto const n_ns = static_cast<cudf::size_type>(ns_vals.size());
      auto col_ns =
        cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS},
                                    n_ns,
                                    cudf::mask_state::UNALLOCATED,
                                    stream,
                                    mr);
      REQUIRE(cudaMemcpy(col_ns->mutable_view().data<std::int64_t>(),
                         ns_vals.data(),
                         n_ns * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      cudf::table_view tv{{col_ns->view()}};

      auto expr = make_cast(make_ref_typed(0, ts_ns_t), ts_us_t, false);
      exp_executor mat_exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(0)) ==
            copy_column_to_host<std::int64_t>(mat_out->view().column(0)));
    }

    // 4. TIMESTAMP_S -> TIMESTAMP_US overflow throws on CAST and returns NULL on TRY_CAST
    {
      std::vector<std::int64_t> s_vals = {-ts_inf, 100, ts_inf / 1000000 + 1, ts_inf};
      auto col_s = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS},
                                               4,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      REQUIRE(cudaMemcpy(col_s->mutable_view().data<std::int64_t>(),
                         s_vals.data(),
                         4 * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      cudf::table_view tv{{col_s->view()}};

      auto strict_cast = make_cast(make_ref_typed(0, ts_s_t), ts_us_t, /*try_cast=*/false);
      exp_executor strict_exec(
        *strict_cast, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);

      auto try_cast = make_cast(make_ref_typed(0, ts_s_t), ts_us_t, /*try_cast=*/true);
      exp_executor try_exec(
        *try_cast, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) ==
            std::vector<bool>{true, true, false, true});
      auto const out_vals = copy_column_to_host<std::int64_t>(try_out->view().column(0));
      CHECK(out_vals[0] == -ts_inf);
      CHECK(out_vals[1] == 100'000'000LL);
      CHECK(out_vals[3] == ts_inf);
    }
  }
}

TEST_CASE("nvrtc_jit - temporal extraction and date_trunc match MATERIALIZE and fuse in one kernel",
          "[expression_evaluator][nvrtc_jit][ticket9]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const date_t   = logical_type::make(type_id::DATE);
  auto const ts_s_t   = logical_type::make(type_id::TIMESTAMP_SEC);
  auto const ts_ms_t  = logical_type::make(type_id::TIMESTAMP_MS);
  auto const ts_us_t  = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t  = logical_type::make(type_id::TIMESTAMP_NS);
  auto const bigint_t = logical_type::make(type_id::BIGINT);
  auto const int_t    = logical_type::make(type_id::INTEGER);
  auto const bool_t   = logical_type::make(type_id::BOOLEAN);

  auto const date_inf = std::numeric_limits<std::int32_t>::max();
  auto const date_min = std::numeric_limits<std::int32_t>::lowest();
  auto const ts_inf   = std::numeric_limits<std::int64_t>::max();
  auto const ts_min   = std::numeric_limits<std::int64_t>::lowest();

  auto make_ts_col = [&]<typename Rep>(cudf::data_type dt,
                                       std::vector<Rep> const& vals,
                                       std::vector<bool> const& valids) {
    auto const n          = static_cast<cudf::size_type>(vals.size());
    auto mask             = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
    auto* mptr            = static_cast<cudf::bitmask_type*>(mask.data());
    cudf::size_type nulls = 0;
    for (cudf::size_type i = 0; i < n; ++i) {
      if (!valids[i]) {
        cudf::set_null_mask(mptr, i, i + 1, false, stream);
        ++nulls;
      }
    }
    auto col = cudf::make_timestamp_column(dt, n, std::move(mask), nulls, stream, mr);
    REQUIRE(cudaMemcpy(col->mutable_view().data<Rep>(),
                       vals.data(),
                       n * sizeof(Rep),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    return col;
  };

  auto check_tables_match = [&](cudf::table_view jit_tv, cudf::table_view mat_tv) {
    REQUIRE(jit_tv.num_columns() == mat_tv.num_columns());
    REQUIRE(jit_tv.num_rows() == mat_tv.num_rows());
    auto const n_rows = jit_tv.num_rows();
    for (cudf::size_type c = 0; c < jit_tv.num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_tv.column(c);
      auto const mcol = mat_tv.column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const jvalids = copy_valids_to_host(jcol);
      auto const mvalids = copy_valids_to_host(mcol);
      REQUIRE(jvalids == mvalids);
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(n_rows * elem_size);
      std::vector<std::uint8_t> mbytes(n_rows * elem_size);
      REQUIRE(cudaMemcpy(jbytes.data(),
                         jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                         jbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      REQUIRE(cudaMemcpy(mbytes.data(),
                         mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                         mbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      for (cudf::size_type r = 0; r < n_rows; ++r) {
        if (jvalids[r]) {
          CAPTURE(r);
          CHECK(std::memcmp(
                  jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
        }
      }
    }
  };

  SECTION("datetime extraction (year..microsecond) across DATE and all TIMESTAMP precisions")
  {
    // DATE test values:
    // -25509: 1900-02-28 (non-leap century year)
    // -1:     1969-12-31
    // 0:      1970-01-01
    // 11016:  2000-02-29 (leap century year)
    // 19782:  2024-02-29 (leap year)
    // -365:   1969-01-01
    // plus NULL, +/-infinity, and narrowed INT16 DATE carrier
    std::vector<std::int32_t> date_vals = {
      -25509, -365, -1, 0, 11016, 19782, -date_inf, date_inf, 100, 42};
    std::vector<bool> valids = {true, true, true, true, true, true, true, true, false, true};

    // Sub-day timestamps (10 rows matching valids):
    // Row 0: pre-epoch exact day boundary (-25509 * 86400s = 1900-02-28 00:00:00)
    // Row 1: pre-epoch mid-day (-1 tick before epoch: 1969-12-31 23:59:59...)
    // Row 2: pre-epoch with subseconds (-86400 - 3723.040523s = 1969-12-30 22:57:56.959477)
    // Row 3: epoch (0 = 1970-01-01 00:00:00)
    // Row 4: leap day 2000-02-29 12:34:56.789123456
    // Row 5: leap day 2024-02-29 23:59:59.999999999
    // Row 6: ts_min (minimum finite int64)
    // Row 7: ts_inf (+infinity)
    // Row 8: NULL (-ts_inf payload)
    // Row 9: the other infinity for the s/ms columns, whose day count wraps the 32-bit day
    //        count and leaves the time since midnight negative
    std::vector<std::int64_t> ts_s_vals  = {-25509LL * 86400LL,
                                            -1LL,
                                            -86400LL - 3723LL,
                                            0LL,
                                            11016LL * 86400LL + 45296LL,
                                            19782LL * 86400LL + 86399LL,
                                            -2000LL * 365LL * 86400LL - 12345LL,
                                            ts_inf,
                                            -ts_inf,
                                            -ts_inf};
    std::vector<std::int64_t> ts_ms_vals = {-25509LL * 86400'000LL,
                                            -1LL,
                                            -86400'000LL - 3723'040LL,
                                            0LL,
                                            11016LL * 86400'000LL + 45296'789LL,
                                            19782LL * 86400'000LL + 86399'999LL,
                                            -2000LL * 365LL * 86400'000LL - 12345'678LL,
                                            -ts_inf,
                                            ts_inf,
                                            ts_inf};
    std::vector<std::int64_t> ts_us_vals = {-25509LL * 86400'000'000LL,
                                            -1LL,
                                            -86400'000'000LL - 3723'040'523LL,
                                            0LL,
                                            11016LL * 86400'000'000LL + 45296'789'123LL,
                                            19782LL * 86400'000'000LL + 86399'999'999LL,
                                            -2000LL * 365LL * 86400'000'000LL - 12345'678'901LL,
                                            ts_inf,
                                            0LL,
                                            86400'000'000LL + 1LL};
    std::vector<std::int64_t> ts_ns_vals = {-25509LL * 86400'000'000'000LL,
                                            -1LL,
                                            -86400'000'000'000LL - 3723'040'523'789LL,
                                            0LL,
                                            11016LL * 86400'000'000'000LL + 45296'789'123'456LL,
                                            19782LL * 86400'000'000'000LL + 86399'999'999'999LL,
                                            ts_min,
                                            -ts_inf,
                                            0LL,
                                            -1LL};

    // Narrowed INT16 DATE carrier (column 5)
    std::vector<std::int16_t> narrow_date_vals = {
      -25509, -365, -1, 0, 11016, 19782, 1000, -1000, 0, 7};
    auto col_narrow_date = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 10, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow_date->mutable_view().data<std::int16_t>(),
                       narrow_date_vals.data(),
                       10 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto col_d = make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, date_vals, valids);
    auto col_s = make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, ts_s_vals, valids);
    auto col_ms =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, ts_ms_vals, valids);
    auto col_us =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids);
    auto col_ns =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ts_ns_vals, valids);

    cudf::table_view tv{{col_d->view(),
                         col_s->view(),
                         col_ms->view(),
                         col_us->view(),
                         col_ns->view(),
                         col_narrow_date->view()}};

    std::vector<sirius::function_id> const extract_fids = {sirius::function_id::year,
                                                           sirius::function_id::month,
                                                           sirius::function_id::day,
                                                           sirius::function_id::hour,
                                                           sirius::function_id::minute,
                                                           sirius::function_id::second,
                                                           sirius::function_id::millisecond,
                                                           sirius::function_id::microsecond};

    std::vector<std::pair<std::uint32_t, logical_type>> const col_specs = {
      {0, date_t}, {1, ts_s_t}, {2, ts_ms_t}, {3, ts_us_t}, {4, ts_ns_t}, {5, date_t}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& [col_idx, ltype] : col_specs) {
      for (auto const fid : extract_fids) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(col_idx, ltype));
        exprs.push_back(make_func(fid, std::move(args), bigint_t));
      }
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION("date_trunc across all supported units and temporal types matches MATERIALIZE")
  {
    std::vector<std::int32_t> date_vals = {-25509, -1, 0, 11016, 19782, 42};
    std::vector<bool> valids            = {true, true, true, true, true, false};
    std::vector<std::int64_t> ts_s_vals = {
      -86400LL - 3723LL, -1LL, 0LL, 11016LL * 86400LL + 45296LL, 86400LL, 0LL};
    std::vector<std::int64_t> ts_ms_vals = {
      -86400'000LL - 3723'040LL, -1LL, 0LL, 11016LL * 86400'000LL + 45296'789LL, 1234LL, 0LL};
    std::vector<std::int64_t> ts_us_vals = {-86400'000'000LL - 3723'040'523LL,
                                            -1LL,
                                            0LL,
                                            11016LL * 86400'000'000LL + 45296'789'123LL,
                                            -365LL * 86400'000'000LL - 1LL,
                                            0LL};
    std::vector<std::int64_t> ts_ns_vals = {-86400'000'000'000LL - 3723'040'523'789LL,
                                            -1LL,
                                            0LL,
                                            11016LL * 86400'000'000'000LL + 45296'789'123'456LL,
                                            -365LL * 86400'000'000'000LL - 1LL,
                                            0LL};

    auto col_d = make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, date_vals, valids);
    auto col_s = make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, ts_s_vals, valids);
    auto col_ms =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, ts_ms_vals, valids);
    auto col_us =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids);
    auto col_ns =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ts_ns_vals, valids);

    cudf::table_view tv{
      {col_d->view(), col_s->view(), col_ms->view(), col_us->view(), col_ns->view()}};

    std::vector<std::string> const units = {
      "day", "hour", "minute", "second", "millisecond", "microsecond"};
    std::vector<std::pair<std::uint32_t, logical_type>> const col_specs = {
      {0, date_t}, {1, ts_s_t}, {2, ts_ms_t}, {3, ts_us_t}, {4, ts_ns_t}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& [col_idx, ltype] : col_specs) {
      for (auto const& unit : units) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_str_const(unit));
        args.push_back(make_ref_typed(col_idx, ltype));
        exprs.push_back(make_func(sirius::function_id::date_trunc, std::move(args), ltype));
      }
    }
    // Also test DuckDB's DATE -> TIMESTAMP return type on date_trunc('day', date_col)
    for (auto const& unit : units) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_str_const(unit));
      args.push_back(make_ref_typed(0, date_t));
      exprs.push_back(make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t));
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION(
    "compound expressions combining temporal extraction and date_trunc with arithmetic, "
    "comparisons, and CASE")
  {
    std::vector<std::int64_t> ts_us_vals = {
      -86400'000'000LL - 3723'040'523LL,            // 1969-12-30 22:57:56.959477
      0LL,                                          // 1970-01-01 00:00:00.000000
      11016LL * 86400'000'000LL + 45296'789'123LL,  // 2000-02-29 12:34:56.789123
      19782LL * 86400'000'000LL + 86399'999'999LL,  // 2024-02-29 23:59:59.999999
      ts_inf,
      0LL};
    std::vector<bool> valids = {true, true, true, true, true, false};
    auto col_us =
      make_ts_col(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids);
    cudf::table_view tv{{col_us->view()}};

    auto make_extract = [&](sirius::function_id fid) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, ts_us_t));
      return make_func(fid, std::move(args), bigint_t);
    };
    auto make_trunc = [&](std::string const& unit) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_str_const(unit));
      args.push_back(make_ref_typed(0, ts_us_t));
      return make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t);
    };
    auto make_bin_func = [&](sirius::function_id fid,
                             std::unique_ptr<ast_node> lhs,
                             std::unique_ptr<ast_node> rhs,
                             logical_type ret) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(std::move(lhs));
      args.push_back(std::move(rhs));
      return make_func(fid, std::move(args), ret);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 1. year(t) * 10000 + month(t) * 100 + day(t)
    auto y_scaled = make_bin_func(sirius::function_id::mul,
                                  make_extract(sirius::function_id::year),
                                  make_bigint_const(10000),
                                  bigint_t);
    auto m_scaled = make_bin_func(sirius::function_id::mul,
                                  make_extract(sirius::function_id::month),
                                  make_bigint_const(100),
                                  bigint_t);
    auto ym =
      make_bin_func(sirius::function_id::add, std::move(y_scaled), std::move(m_scaled), bigint_t);
    exprs.push_back(make_bin_func(
      sirius::function_id::add, std::move(ym), make_extract(sirius::function_id::day), bigint_t));

    // 2. CASE WHEN year(t) >= 2000 THEN millisecond(t) + microsecond(t) ELSE hour(t) * 60 +
    // minute(t) END
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({make_cmp(sirius::comparison_type::ge,
                              make_extract(sirius::function_id::year),
                              make_bigint_const(2000)),
                     make_bin_func(sirius::function_id::add,
                                   make_extract(sirius::function_id::millisecond),
                                   make_extract(sirius::function_id::microsecond),
                                   bigint_t)});
    auto hm = make_bin_func(sirius::function_id::add,
                            make_bin_func(sirius::function_id::mul,
                                          make_extract(sirius::function_id::hour),
                                          make_bigint_const(60),
                                          bigint_t),
                            make_extract(sirius::function_id::minute),
                            bigint_t);
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), std::move(hm), bigint_t}));

    // 3. date_trunc('hour', t) == date_trunc('day', t)
    exprs.push_back(
      make_cmp(sirius::comparison_type::equal, make_trunc("hour"), make_trunc("day")));

    // 4. hour(date_trunc('day', t)) + minute(date_trunc('hour', t))
    std::vector<std::unique_ptr<ast_node>> h_args;
    h_args.push_back(make_trunc("day"));
    std::vector<std::unique_ptr<ast_node>> min_args;
    min_args.push_back(make_trunc("hour"));
    exprs.push_back(
      make_bin_func(sirius::function_id::add,
                    make_func(sirius::function_id::hour, std::move(h_args), bigint_t),
                    make_func(sirius::function_id::minute, std::move(min_args), bigint_t),
                    bigint_t));

    // Verify NVRTC_JIT compiles and fuses the compound expressions
    std::vector<cudf::column_view> extra_views = {col_us->view()};
    auto narrow_date_col                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 6, cudf::mask_state::UNALLOCATED, stream, mr);
    std::vector<std::int16_t> nd_vals = {-1, 0, 11016, 19782, 100, 0};
    REQUIRE(cudaMemcpy(narrow_date_col->mutable_view().data<std::int16_t>(),
                       nd_vals.data(),
                       6 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    cudf::table_view tv_with_narrow{{col_us->view(), narrow_date_col->view()}};
    std::vector<std::unique_ptr<ast_node>> y_narrow_args;
    y_narrow_args.push_back(make_ref_typed(1, date_t));
    exprs.push_back(make_func(sirius::function_id::year, std::move(y_narrow_args), bigint_t));

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv_with_narrow);
    auto jit_out = jit_exec.evaluate(tv_with_narrow);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }
}

TEST_CASE(
  "nvrtc_jit - string comparisons, functions, substring, and mixed-length strings match "
  "MATERIALIZE",
  "[expression_evaluator][nvrtc_jit][ticket10]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  auto make_str_col = [&](std::vector<std::string> const& rows,
                          std::vector<bool> const& valids = {},
                          bool int64_offsets              = false) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::string chars;
    std::vector<std::int64_t> offsets(rows.size() + 1, 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (valids.empty() || valids[i]) { chars += rows[i]; }
      offsets[i + 1] = static_cast<std::int64_t>(chars.size());
    }

    rmm::device_buffer chars_buf(chars.data(), chars.size(), stream, mr);
    std::unique_ptr<cudf::column> offsets_col;
    if (int64_offsets) {
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT64}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int64_t>(),
                         offsets.data(),
                         offsets.size() * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      std::vector<std::int32_t> offsets32(offsets.begin(), offsets.end());
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int32_t>(),
                         offsets32.data(),
                         offsets32.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }

    auto mask_buf = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
    cudf::size_type null_count = 0;
    if (!valids.empty()) {
      mask_buf   = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask_buf.data());
      for (cudf::size_type i = 0; i < n; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    return cudf::make_strings_column(
      n, std::move(offsets_col), std::move(chars_buf), null_count, std::move(mask_buf));
  };

  auto check_tables_match = [&](cudf::table_view jit_tv, cudf::table_view mat_tv) {
    REQUIRE(jit_tv.num_columns() == mat_tv.num_columns());
    REQUIRE(jit_tv.num_rows() == mat_tv.num_rows());
    auto const n_rows = jit_tv.num_rows();
    for (cudf::size_type c = 0; c < jit_tv.num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_tv.column(c);
      auto const mcol = mat_tv.column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const jvalids = copy_valids_to_host(jcol);
      auto const mvalids = copy_valids_to_host(mcol);
      REQUIRE(jvalids == mvalids);
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(n_rows * elem_size);
      std::vector<std::uint8_t> mbytes(n_rows * elem_size);
      REQUIRE(cudaMemcpy(jbytes.data(),
                         jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                         jbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      REQUIRE(cudaMemcpy(mbytes.data(),
                         mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                         mbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      for (cudf::size_type r = 0; r < n_rows; ++r) {
        if (jvalids[r]) {
          CAPTURE(r);
          CHECK(std::memcmp(
                  jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
        }
      }
    }
  };

  SECTION(
    "string comparisons, BETWEEN, IN, strlen, length (UTF-8), PREFIX, SUFFIX, CONTAINS, LIKE, "
    "NOT LIKE, and CASE/COALESCE over nullable, non-nullable, INT64-offset, and sliced columns")
  {
    std::vector<std::string> rows_a = {
      "",
      "13-456-7890",
      "31-999-0000",
      "http://sirius.db/query",
      "https://nvidia.com/cudf",
      "special requests: handle with care",
      "express packages pending delivery",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",  // 5 UTF-8 chars, 11 bytes (1 + 2 + 3 + 4 + 1)
      "\xC3\xB1"
      "and\xC3\xBA",  // 5 UTF-8 chars, 7 bytes
      "ababa",
      "BUILDING",
      "AUTOMOBILE",
    };
    std::vector<bool> valids_a = {
      true, true, true, true, true, true, true, true, true, true, false, true};

    std::vector<std::string> rows_b = {
      "",
      "13-456-7890",
      "31-000-0000",
      "http://sirius.db/other",
      "https://nvidia.com/cudf",
      "special requests: urgent",
      "regular packages",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",
      "nand",
      "ababa",
      "BUILDING",
      "MACHINERY",
    };
    std::vector<bool> valids_b = {
      true, true, false, true, true, true, true, true, true, false, false, true};

    auto col_a_nullable = make_str_col(rows_a, valids_a, /*int64_offsets=*/false);
    auto col_b_int64    = make_str_col(rows_b, valids_b, /*int64_offsets=*/true);
    auto col_c_nonnull  = make_str_col(rows_a, {}, /*int64_offsets=*/false);

    // Narrowed INT16 column (to verify zero full-column restoration casts in fused kernel)
    std::vector<std::int16_t> narrow_vals = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 12, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       12 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto build_exprs = [&]() {
      duckdb::vector<std::unique_ptr<ast_node>> exprs;

      // 1. All 8 comparison operators (col vs constant and col vs col)
      for (auto const op : {sirius::comparison_type::equal,
                            sirius::comparison_type::not_equal,
                            sirius::comparison_type::lt,
                            sirius::comparison_type::le,
                            sirius::comparison_type::gt,
                            sirius::comparison_type::ge,
                            sirius::comparison_type::distinct_from,
                            sirius::comparison_type::not_distinct_from}) {
        exprs.push_back(make_cmp(op, make_ref_typed(0, varchar_t), make_str_const("AUTOMOBILE")));
        exprs.push_back(make_cmp(op, make_ref_typed(0, varchar_t), make_ref_typed(1, varchar_t)));
      }

      // 2. BETWEEN (inclusive and exclusive)
      exprs.push_back(make_between(make_ref_typed(0, varchar_t),
                                   make_str_const("13-000"),
                                   make_str_const("http://z"),
                                   true,
                                   true));
      exprs.push_back(make_between(make_ref_typed(2, varchar_t),
                                   make_str_const("13-456-7890"),
                                   make_str_const("ababa"),
                                   false,
                                   false));

      // 3. IN and NOT IN (constant list and column operands)
      {
        std::vector<std::unique_ptr<ast_node>> vals;
        vals.push_back(make_str_const("BUILDING"));
        vals.push_back(make_str_const("AUTOMOBILE"));
        vals.push_back(make_str_const("ababa"));
        exprs.push_back(make_in(make_ref_typed(0, varchar_t), std::move(vals), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> vals;
        vals.push_back(make_ref_typed(1, varchar_t));
        exprs.push_back(make_in(make_ref_typed(0, varchar_t), std::move(vals), true));
      }

      // 4. strlen and length (UTF-8 character count vs byte count)
      for (std::uint32_t col_idx : {0U, 1U, 2U}) {
        std::vector<std::unique_ptr<ast_node>> s_args;
        s_args.push_back(make_ref_typed(col_idx, varchar_t));
        exprs.push_back(make_func(sirius::function_id::strlen, std::move(s_args), bigint_t));

        std::vector<std::unique_ptr<ast_node>> l_args;
        l_args.push_back(make_ref_typed(col_idx, varchar_t));
        exprs.push_back(make_func(sirius::function_id::length, std::move(l_args), bigint_t));
      }

      // 5. PREFIX, SUFFIX, CONTAINS
      for (std::string const& needle :
           {"", "http", "https://", "cudf", "requests", "z", "\xE2\x82\xAC"}) {
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::prefix, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::suffix, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::contains, std::move(args), bool_t));
        }
      }

      // 6. LIKE and NOT LIKE (exact, prefix%, %suffix, %lit%, %lit1%lit2%, '_' single-char ASCII &
      // UTF-8)
      for (std::string const& pat : {"",
                                     "%",
                                     "%%%",
                                     "AUTOMOBILE",
                                     "http%",
                                     "%cudf",
                                     "%requests%",
                                     "%special%requests%",
                                     "%express%packages%delivery%",
                                     "%aba",
                                     "13-___-7890",
                                     "a___z",
                                     "_and_",
                                     "%_\xF0\x9F\x98\x8A_%"}) {
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(pat));
          exprs.push_back(make_func(sirius::function_id::like, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(2, varchar_t));
          args.push_back(make_str_const(pat));
          exprs.push_back(make_func(sirius::function_id::not_like, std::move(args), bool_t));
        }
      }

      // 7. CASE / COALESCE over strings consumed in registers + narrowed carrier column
      {
        std::vector<std::unique_ptr<ast_node>> coal_args;
        coal_args.push_back(make_ref_typed(0, varchar_t));
        coal_args.push_back(make_ref_typed(1, varchar_t));
        coal_args.push_back(make_str_const("FALLBACK"));
        auto coal =
          std::make_unique<ast_node>(sirius::ast::coalesce{std::move(coal_args), varchar_t});

        std::vector<std::unique_ptr<ast_node>> len_args;
        len_args.push_back(std::move(coal));
        auto coal_len = make_func(sirius::function_id::length, std::move(len_args), bigint_t);

        std::vector<std::unique_ptr<ast_node>> add_args;
        add_args.push_back(std::move(coal_len));
        add_args.push_back(make_ref_typed(3, bigint_t));
        exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
      }
      {
        std::vector<sirius::ast::case_expr::when_then> cases;
        std::vector<std::unique_ptr<ast_node>> like_args;
        like_args.push_back(make_ref_typed(0, varchar_t));
        like_args.push_back(make_str_const("%http%"));
        cases.push_back({make_func(sirius::function_id::like, std::move(like_args), bool_t),
                         make_ref_typed(0, varchar_t)});
        auto case_str = std::make_unique<ast_node>(
          sirius::ast::case_expr{std::move(cases), make_str_const("non_url"), varchar_t});

        std::vector<std::unique_ptr<ast_node>> pref_args;
        pref_args.push_back(std::move(case_str));
        pref_args.push_back(make_str_const("https"));
        exprs.push_back(make_func(sirius::function_id::prefix, std::move(pref_args), bool_t));
      }

      return exprs;
    };

    // Full table evaluation
    {
      cudf::table_view tv{
        {col_a_nullable->view(), col_b_int64->view(), col_c_nonnull->view(), col_narrow->view()}};
      auto exprs = build_exprs();
      // The SWAR fast path is a per-query setting; enable it so the `%lit%` patterns exercise the
      // multi-literal matcher on both strategies.
      exp_executor mat_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);
      exp_executor jit_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);

      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }

    // Sliced table evaluation (offset = 2, length = 8)
    {
      auto const sliced_a = cudf::slice(col_a_nullable->view(), {2, 10}, stream)[0];
      auto const sliced_b = cudf::slice(col_b_int64->view(), {2, 10}, stream)[0];
      auto const sliced_c = cudf::slice(col_c_nonnull->view(), {2, 10}, stream)[0];
      auto const sliced_n = cudf::slice(col_narrow->view(), {2, 10}, stream)[0];
      cudf::table_view sliced_tv{{sliced_a, sliced_b, sliced_c, sliced_n}};

      auto exprs = build_exprs();
      exp_executor mat_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);
      exp_executor jit_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);

      auto mat_out = mat_exec.evaluate(sliced_tv);
      auto jit_out = jit_exec.evaluate(sliced_tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }
  }

  SECTION("in-kernel substring consumed by downstream IN, comparison, LIKE, strlen, and length")
  {
    std::vector<std::string> phones = {
      "13-456-7890",
      "31-999-0000",
      "23-111-2222",
      "19-888-7777",
      "http://sirius.db/path",
      "https://nvidia.com",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",
      "short",
      "",
    };
    std::vector<bool> valids = {true, true, false, true, true, true, true, true, true};
    auto col_phone           = make_str_col(phones, valids, false);

    // Narrowed INT16 column to confirm fused single-kernel execution
    std::vector<std::int16_t> narrow_vals = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 9, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       9 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_phone->view(), col_narrow->view()}};

    auto make_substr = [&](std::int64_t offset, std::optional<std::int64_t> len = std::nullopt) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, varchar_t));
      args.push_back(make_bigint_const(offset));
      if (len.has_value()) { args.push_back(make_bigint_const(*len)); }
      return make_func(sirius::function_id::substring, std::move(args), varchar_t);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 1. TPC-H Q22 shape: substring(c_phone, 1, 2) IN ('13', '31', '23')
    {
      std::vector<std::unique_ptr<ast_node>> in_vals;
      in_vals.push_back(make_str_const("13"));
      in_vals.push_back(make_str_const("31"));
      in_vals.push_back(make_str_const("23"));
      exprs.push_back(make_in(make_substr(1, 2), std::move(in_vals), false));
    }

    // 2. substring(s, 1, 4) = 'http'
    exprs.push_back(
      make_cmp(sirius::comparison_type::equal, make_substr(1, 4), make_str_const("http")));

    // 3. UTF-8 character slicing: substring(col, 2, 3), strlen = 9, length = 3
    {
      std::vector<std::unique_ptr<ast_node>> sl_args;
      sl_args.push_back(make_substr(2, 3));
      exprs.push_back(make_func(sirius::function_id::strlen, std::move(sl_args), bigint_t));

      std::vector<std::unique_ptr<ast_node>> ln_args;
      ln_args.push_back(make_substr(2, 3));
      exprs.push_back(make_func(sirius::function_id::length, std::move(ln_args), bigint_t));

      exprs.push_back(make_cmp(sirius::comparison_type::equal,
                               make_substr(2, 3),
                               make_str_const("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A")));
    }

    // 4. Two-argument substring(s, 8) and negative offset substring(s, -4, 4)
    {
      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(make_substr(8));
      like_args.push_back(make_str_const("%sirius%"));
      exprs.push_back(make_func(sirius::function_id::like, std::move(like_args), bool_t));

      exprs.push_back(
        make_cmp(sirius::comparison_type::equal, make_substr(-4, 4), make_str_const("7890")));
    }

    // 5. Fused with narrowed carrier column
    {
      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(make_substr(1, 5));
      auto sub_len = make_func(sirius::function_id::length, std::move(len_args), bigint_t);
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(sub_len));
      add_args.push_back(make_ref_typed(1, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    exp_executor mat_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    exp_executor jit_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION(
    "short and long strings across block boundaries match MATERIALIZE and reuse cached kernel")
  {
    // Rows 0..255: normal-length strings (~25 bytes each).
    // Rows 256..511: long strings (~100 bytes each), so one block's rows span far more chars
    // than another's and the kernel's string accesses cross block boundaries.
    std::vector<std::string> rows(520);
    std::vector<bool> valids(520, true);
    for (std::size_t i = 0; i < 256; ++i) {
      if (i % 17 == 0) {
        valids[i] = false;
        rows[i]   = "";
      } else if (i % 3 == 0) {
        rows[i] = "hdr_" + std::to_string(i) + "_special_requests_end";
      } else if (i % 3 == 1) {
        rows[i] = "hdr_" + std::to_string(i) + "_express_packages_end";
      } else {
        rows[i] = "hdr_" + std::to_string(i) + "_ordinary_comment_end";
      }
    }
    std::string const long_pad(80, 'x');
    for (std::size_t i = 256; i < rows.size(); ++i) {
      if (i % 19 == 0) {
        valids[i] = false;
        rows[i]   = "";
      } else if (i % 3 == 0) {
        rows[i] = long_pad + "_special_table_" + std::to_string(i) + "_requests_tail";
      } else if (i % 3 == 1) {
        rows[i] = long_pad + "_express_pkg_" + std::to_string(i) + "_packages_tail";
      } else {
        rows[i] = long_pad + "_normal_row_" + std::to_string(i) + "_nothing_tail";
      }
    }

    auto col_str = make_str_col(rows, valids, false);
    cudf::table_view tv{{col_str->view()}};

    auto make_query = [&](std::string const& like_pat, std::string const& contains_needle) {
      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(like_pat));
        exprs.push_back(make_func(sirius::function_id::like, std::move(args), bool_t));
      }
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(like_pat));
        exprs.push_back(make_func(sirius::function_id::not_like, std::move(args), bool_t));
      }
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(contains_needle));
        exprs.push_back(make_func(sirius::function_id::contains, std::move(args), bool_t));
      }
      return exprs;
    };

    codegen::jit::KernelCache::instance().clear();
    REQUIRE(codegen::jit::KernelCache::instance().size() == 0);

    auto exprs1 = make_query("%special%requests%", "express");
    exp_executor mat1(exprs1,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);
    exp_executor jit1(exprs1,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);

    auto mat_out1 = mat1.evaluate(tv);
    auto jit_out1 = jit1.evaluate(tv);
    CHECK(codegen::jit::KernelCache::instance().size() == 1);
    check_tables_match(jit_out1->view(), mat_out1->view());

    // Changing runtime string constants reuses the compiled kernel without recompiling!
    auto exprs2 = make_query("%express%packages%", "special");
    exp_executor mat2(exprs2,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);
    exp_executor jit2(exprs2,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);

    auto mat_out2 = mat2.evaluate(tv);
    auto jit_out2 = jit2.evaluate(tv);
    CHECK(codegen::jit::KernelCache::instance().size() == 1);
    check_tables_match(jit_out2->view(), mat_out2->view());
  }
}

TEST_CASE(
  "nvrtc_jit - Materialization Boundaries for string and struct sub-trees match MATERIALIZE",
  "[expression_evaluator][nvrtc_jit][ticket11]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);
  auto const struct_t  = logical_type::make(type_id::STRUCT);

  auto make_str_col = [&](std::vector<std::string> const& rows,
                          std::vector<bool> const& valids = {},
                          bool int64_offsets              = false) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::string chars;
    std::vector<std::int64_t> offsets(rows.size() + 1, 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (valids.empty() || valids[i]) { chars += rows[i]; }
      offsets[i + 1] = static_cast<std::int64_t>(chars.size());
    }

    rmm::device_buffer chars_buf(chars.data(), chars.size(), stream, mr);
    std::unique_ptr<cudf::column> offsets_col;
    if (int64_offsets) {
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT64}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int64_t>(),
                         offsets.data(),
                         offsets.size() * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      std::vector<std::int32_t> offsets32(offsets.begin(), offsets.end());
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int32_t>(),
                         offsets32.data(),
                         offsets32.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }

    auto mask_buf = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
    cudf::size_type null_count = 0;
    if (!valids.empty()) {
      mask_buf   = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask_buf.data());
      for (cudf::size_type i = 0; i < n; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    return cudf::make_strings_column(
      n, std::move(offsets_col), std::move(chars_buf), null_count, std::move(mask_buf));
  };

  auto check_column_match =
    [&](auto const& self, cudf::column_view jcol, cudf::column_view mcol) -> void {
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.size() == mcol.size());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const n_rows  = jcol.size();
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);

    if (jcol.type().id() == cudf::type_id::STRING) {
      auto const jstrs = copy_string_column_to_host(jcol);
      auto const mstrs = copy_string_column_to_host(mcol);
      for (cudf::size_type r = 0; r < n_rows; ++r) {
        if (jvalids[r]) {
          CAPTURE(r);
          CHECK(jstrs[r] == mstrs[r]);
        }
      }
      return;
    }

    if (jcol.type().id() == cudf::type_id::STRUCT) {
      REQUIRE(jcol.num_children() == mcol.num_children());
      for (cudf::size_type ch = 0; ch < jcol.num_children(); ++ch) {
        CAPTURE(ch);
        self(self, jcol.child(ch), mcol.child(ch));
      }
      return;
    }

    auto const elem_size = cudf::size_of(jcol.type());
    std::vector<std::uint8_t> jbytes(n_rows * elem_size);
    std::vector<std::uint8_t> mbytes(n_rows * elem_size);
    if (n_rows > 0) {
      REQUIRE(cudaMemcpy(jbytes.data(),
                         jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                         jbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      REQUIRE(cudaMemcpy(mbytes.data(),
                         mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                         mbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    for (cudf::size_type r = 0; r < n_rows; ++r) {
      if (jvalids[r]) {
        CAPTURE(r);
        CHECK(std::memcmp(
                jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
      }
    }
  };

  auto check_tables_match = [&](cudf::table_view jit_tv, cudf::table_view mat_tv) {
    REQUIRE(jit_tv.num_columns() == mat_tv.num_columns());
    REQUIRE(jit_tv.num_rows() == mat_tv.num_rows());
    for (cudf::size_type c = 0; c < jit_tv.num_columns(); ++c) {
      CAPTURE(c);
      check_column_match(check_column_match, jit_tv.column(c), mat_tv.column(c));
    }
  };

  SECTION(
    "in-tree Materialization Boundaries (concat, ||, upper, lower, regexp_replace) fused with "
    "surrounding arithmetic, comparisons, CASE, COALESCE, strlen, and LIKE / CONTAINS")
  {
    std::vector<std::string> rows_s1 = {
      "http://www.sirius.db/path/to/q1",
      "https://nvidia.com/cudf/docs",
      "Special Requests: Handle With Care",
      "EXPRESS PACKAGES PENDING",
      "hello_world",
      "test_null_row",
      "foo_bar_baz",
      "",
    };
    std::vector<bool> valids_s1 = {true, true, true, true, true, false, true, true};

    std::vector<std::string> rows_s2 = {
      "_v1",
      "_v2",
      "_urgent",
      "_fast",
      "_suffix",
      "_kept_by_concat",
      "",
      "_nonempty",
    };
    std::vector<bool> valids_s2 = {true, false, true, true, true, true, true, true};

    auto col_s1 = make_str_col(rows_s1, valids_s1);
    auto col_s2 = make_str_col(rows_s2, valids_s2);

    // Narrowed INT16 column representing a BIGINT column (verifies in-register Carrier Restoration
    // still occurs inside the fused NVRTC kernel even when Materialization Boundaries are present!)
    std::vector<std::int16_t> narrow_vals = {10, 20, 30, 40, 50, 60, 70, 80};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 8, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       8 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_s1->view(), col_s2->view(), col_narrow->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 1. LIKE(upper(s1), '%SPECIAL%REQUESTS%') AND (narrow_col + 5 > 20)
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(std::move(up_node));
      like_args.push_back(make_str_const("%SPECIAL%REQUESTS%"));
      auto like_node = make_func(sirius::function_id::like, std::move(like_args), bool_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_bigint_const(5));
      auto add_node = make_func(sirius::function_id::add, std::move(add_args), bigint_t);
      auto cmp_node =
        make_cmp(sirius::comparison_type::gt, std::move(add_node), make_bigint_const(20));

      std::vector<std::unique_ptr<ast_node>> conj_args;
      conj_args.push_back(std::move(like_node));
      conj_args.push_back(std::move(cmp_node));
      exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_and, std::move(conj_args)));
    }

    // 2. CONTAINS(lower(s1), 'express packages') OR (narrow_col == 10)
    {
      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(0, varchar_t));
      auto lo_node = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> cont_args;
      cont_args.push_back(std::move(lo_node));
      cont_args.push_back(make_str_const("express packages"));
      auto cont_node = make_func(sirius::function_id::contains, std::move(cont_args), bool_t);

      auto cmp_node = make_cmp(
        sirius::comparison_type::equal, make_ref_typed(2, bigint_t), make_bigint_const(10));

      std::vector<std::unique_ptr<ast_node>> conj_args;
      conj_args.push_back(std::move(cont_node));
      conj_args.push_back(std::move(cmp_node));
      exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_or, std::move(conj_args)));
    }

    // 3. strlen(concat(s1, s2, '_end')) * 2 + narrow_col
    {
      std::vector<std::unique_ptr<ast_node>> cat_args;
      cat_args.push_back(make_ref_typed(0, varchar_t));
      cat_args.push_back(make_ref_typed(1, varchar_t));
      cat_args.push_back(make_str_const("_end"));
      auto cat_node = make_func(sirius::function_id::concat, std::move(cat_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(cat_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(std::move(len_node));
      mul_args.push_back(make_bigint_const(2));
      auto mul_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(mul_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    // 4. COALESCE(strlen(s1 || s2), -1) + narrow_col (tests || NULL propagation inside COALESCE)
    {
      std::vector<std::unique_ptr<ast_node>> cat_op_args;
      cat_op_args.push_back(make_ref_typed(0, varchar_t));
      cat_op_args.push_back(make_ref_typed(1, varchar_t));
      auto cat_op_node =
        make_func(sirius::function_id::concat_operator, std::move(cat_op_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(cat_op_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), int_t);

      std::vector<std::unique_ptr<ast_node>> coal_args;
      coal_args.push_back(std::move(len_node));
      coal_args.push_back(make_int_const(-1));
      auto coal_node = make_coalesce(std::move(coal_args), int_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(coal_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    // 5. regexp_replace(s1, '^https?://(?:www\.)?([^/]+)/.*$', '\1') = 'sirius.db'
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const(R"(^https?://(?:www\.)?([^/]+)/.*$)"));
      re_args.push_back(make_str_const(R"(\1)"));
      auto re_node = make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t);

      exprs.push_back(
        make_cmp(sirius::comparison_type::equal, std::move(re_node), make_str_const("sirius.db")));
    }

    // 6. CASE WHEN regexp_replace(s1, '_.*', '') = 'foo' THEN narrow_col * 3 ELSE narrow_col END
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const("_.*"));
      re_args.push_back(make_str_const(""));
      auto re_node = make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t);

      auto cond =
        make_cmp(sirius::comparison_type::equal, std::move(re_node), make_str_const("foo"));

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_bigint_const(3));
      auto then_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({std::move(cond), std::move(then_node)});
      exprs.push_back(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(2, bigint_t), bigint_t}));
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    // Proves the outer fixed-width expressions ran in the fused NVRTC kernel with in-register
    // Carrier Restoration (not falling back to full-column cast_through_rep):
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION(
    "top-level VARCHAR-producing expressions (substring, concat, ||, upper, lower, "
    "regexp_replace, CASE/COALESCE) and row/struct_pack alongside fixed-width expressions match "
    "MATERIALIZE")
  {
    std::vector<std::string> rows_s1 = {
      "alpha_123_beta",
      "GAMMA_456_DELTA",
      "epsilon_789",
      "null_s1",
      "short",
      "http://example.com/page",
    };
    std::vector<bool> valids_s1 = {true, true, true, false, true, true};

    std::vector<std::string> rows_s2 = {
      "_tailA",
      "_tailB",
      "_tailC",
      "_fallback",
      "_tailE",
      "_tailF",
    };
    std::vector<bool> valids_s2 = {true, false, true, true, true, false};

    auto col_s1 = make_str_col(rows_s1, valids_s1);
    auto col_s2 = make_str_col(rows_s2, valids_s2);

    // Narrowed INT16 column representing a BIGINT column
    std::vector<std::int16_t> narrow_a = {5, 15, 25, 35, 45, 55};
    std::vector<std::int16_t> narrow_b = {2, 3, 4, 5, 6, 7};
    auto col_na                        = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 6, cudf::mask_state::UNALLOCATED, stream, mr);
    auto col_nb = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 6, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_na->mutable_view().data<std::int16_t>(),
                       narrow_a.data(),
                       6 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(col_nb->mutable_view().data<std::int16_t>(),
                       narrow_b.data(),
                       6 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_s1->view(), col_s2->view(), col_na->view(), col_nb->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 0. Fixed-width compilable: (na + nb) * 10
    {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_ref_typed(3, bigint_t));
      auto sum_node = make_func(sirius::function_id::add, std::move(add_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(std::move(sum_node));
      mul_args.push_back(make_bigint_const(10));
      exprs.push_back(make_func(sirius::function_id::mul, std::move(mul_args), bigint_t));
    }

    // 1. Top-level substring(s1, 1, 5) -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> sub_args;
      sub_args.push_back(make_ref_typed(0, varchar_t));
      sub_args.push_back(make_bigint_const(1));
      sub_args.push_back(make_bigint_const(5));
      exprs.push_back(make_func(sirius::function_id::substring, std::move(sub_args), varchar_t));
    }

    // 2. Top-level concat(upper(s1), s2, '!') -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> cat_args;
      cat_args.push_back(std::move(up_node));
      cat_args.push_back(make_ref_typed(1, varchar_t));
      cat_args.push_back(make_str_const("!"));
      exprs.push_back(make_func(sirius::function_id::concat, std::move(cat_args), varchar_t));
    }

    // 3. Top-level lower(s1) || s2 -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(0, varchar_t));
      auto lo_node = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> op_args;
      op_args.push_back(std::move(lo_node));
      op_args.push_back(make_ref_typed(1, varchar_t));
      exprs.push_back(
        make_func(sirius::function_id::concat_operator, std::move(op_args), varchar_t));
    }

    // 4. Top-level regexp_replace(s1, '[0-9]+', 'NUM') -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const("[0-9]+"));
      re_args.push_back(make_str_const("NUM"));
      exprs.push_back(
        make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t));
    }

    // 5. Top-level CASE WHEN (na * nb > 50) THEN upper(s1) ELSE COALESCE(s2, 'NONE') END -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_ref_typed(3, bigint_t));
      auto prod_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);
      auto when_cond =
        make_cmp(sirius::comparison_type::gt, std::move(prod_node), make_bigint_const(50));

      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto then_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> coal_args;
      coal_args.push_back(make_ref_typed(1, varchar_t));
      coal_args.push_back(make_str_const("NONE"));
      auto else_node = make_coalesce(std::move(coal_args), varchar_t);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({std::move(when_cond), std::move(then_node)});
      exprs.push_back(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), std::move(else_node), varchar_t}));
    }

    // 6. Top-level struct_pack(na + nb, na * 2, upper(s1)) -> STRUCT
    {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_ref_typed(3, bigint_t));
      auto f0 = make_func(sirius::function_id::add, std::move(add_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_bigint_const(2));
      auto f1 = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto f2 = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> sp_args;
      sp_args.push_back(std::move(f0));
      sp_args.push_back(std::move(f1));
      sp_args.push_back(std::move(f2));
      exprs.push_back(make_func(sirius::function_id::struct_pack, std::move(sp_args), struct_t));
    }

    // 7. Top-level row(na - nb, lower(s2)) -> STRUCT
    {
      std::vector<std::unique_ptr<ast_node>> sub_args;
      sub_args.push_back(make_ref_typed(2, bigint_t));
      sub_args.push_back(make_ref_typed(3, bigint_t));
      auto r0 = make_func(sirius::function_id::sub, std::move(sub_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(1, varchar_t));
      auto r1 = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> row_args;
      row_args.push_back(std::move(r0));
      row_args.push_back(std::move(r1));
      exprs.push_back(make_func(sirius::function_id::row, std::move(row_args), struct_t));
    }

    // 8. Second fixed-width compilable with in-tree boundary: strlen(upper(s1)) + na
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(up_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(len_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    // Run twice to also verify temporary columns are released cleanly between evaluations!
    for (int iter = 0; iter < 2; ++iter) {
      CAPTURE(iter);
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      // Both fixed-width root expressions AND the fixed-width child expressions of CASE /
      // struct_pack / row evaluated via NVRTC_JIT with in-register Carrier Restoration:
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }
  }
}

TEST_CASE("nvrtc_jit - FilterSink select and select_with_survivors across selectivities and blocks",
          "[expression_evaluator][nvrtc_jit][ticket12]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);

  auto make_str_col = [&](std::vector<std::string> const& strs, std::vector<bool> const& valids) {
    std::vector<std::unique_ptr<cudf::column>> rows;
    std::vector<cudf::column_view> views;
    rows.reserve(strs.size());
    views.reserve(strs.size());
    for (std::size_t i = 0; i < strs.size(); ++i) {
      cudf::string_scalar sc(strs[i], valids[i], stream, mr);
      rows.push_back(cudf::make_column_from_scalar(sc, 1, stream, mr));
      views.push_back(rows.back()->view());
    }
    return cudf::concatenate(views, stream, mr);
  };

  auto check_column_matches = [&](cudf::column_view jcol, cudf::column_view mcol) {
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.size() == mcol.size());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jv = copy_valids_to_host(jcol);
    auto const mv = copy_valids_to_host(mcol);
    REQUIRE(jv == mv);
    if (jcol.type().id() == cudf::type_id::INT32) {
      auto const jd = copy_column_to_host<std::int32_t>(jcol);
      auto const md = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::INT64) {
      auto const jd = copy_column_to_host<std::int64_t>(jcol);
      auto const md = copy_column_to_host<std::int64_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::INT16) {
      auto const jd = copy_column_to_host<std::int16_t>(jcol);
      auto const md = copy_column_to_host<std::int16_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::STRING) {
      auto const jd = copy_string_column_to_host(jcol);
      auto const md = copy_string_column_to_host(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    }
  };

  auto check_tables_match = [&](cudf::table_view jtv, cudf::table_view mtv) {
    REQUIRE(jtv.num_columns() == mtv.num_columns());
    REQUIRE(jtv.num_rows() == mtv.num_rows());
    for (cudf::size_type c = 0; c < jtv.num_columns(); ++c) {
      CAPTURE(c);
      check_column_matches(jtv.column(c), mtv.column(c));
    }
  };

  SECTION(
    "single-tile input (1200 rows): 0%, ~1%, ~50%, and 100% selectivities with nullable "
    "predicate, mixed fixed-width + VARCHAR output_indices, and ascending survivors")
  {
    // One partial 4096-row tile: every warp of the 256-thread block handles a mix of live and
    // past-the-end rows across its 16 items. Multi-tile batches are covered in the
    // [filter_tiles] test case.
    constexpr cudf::size_type n_rows = 1200;
    std::vector<std::int32_t> col0_vals(n_rows);
    std::vector<bool> col0_valids(n_rows);
    std::vector<std::int64_t> col1_vals(n_rows);
    std::vector<bool> col1_valids(n_rows);
    std::vector<std::string> col2_strs(n_rows);
    std::vector<bool> col2_valids(n_rows);

    for (cudf::size_type i = 0; i < n_rows; ++i) {
      col0_vals[i]   = i % 100;        // 0..99 repeating
      col0_valids[i] = (i % 17) != 0;  // every 17th row is NULL in predicate column
      col1_vals[i]   = static_cast<std::int64_t>(i) * 1000LL - 50000LL;
      col1_valids[i] = (i % 13) != 0;
      col2_strs[i]   = "row_" + std::to_string(i) + "_payload";
      col2_valids[i] = (i % 19) != 0;
    }

    auto make_nullable_col = [&]<typename T>(cudf::type_id tid,
                                             std::vector<T> const& vals,
                                             std::vector<bool> const& valids) {
      auto mask  = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask.data());
      cudf::size_type nulls = 0;
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++nulls;
        }
      }
      auto col =
        cudf::make_numeric_column(cudf::data_type{tid}, n_rows, std::move(mask), nulls, stream, mr);
      REQUIRE(cudaMemcpy(col->mutable_view().data<T>(),
                         vals.data(),
                         n_rows * sizeof(T),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      return col;
    };

    auto col0 = make_nullable_col(cudf::type_id::INT32, col0_vals, col0_valids);
    auto col1 = make_nullable_col(cudf::type_id::INT64, col1_vals, col1_valids);
    auto col2 = make_str_col(col2_strs, col2_valids);
    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

    // Projections: reorder and select subset (VARCHAR col 2 and BIGINT col 1, omitting filter col
    // 0)
    std::array<cudf::size_type, 2> const proj_indices{2, 1};

    struct selectivity_case {
      char const* name;
      std::unique_ptr<ast_node> pred;
    };
    std::vector<selectivity_case> cases;
    // 0% selectivity: col0 < 0 (all values are 0..99 or NULL)
    cases.push_back(
      {"0% selectivity",
       make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0))});
    // ~1% selectivity: col0 == 42 (~11 rows across the 5 blocks)
    cases.push_back(
      {"~1% selectivity",
       make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(42))});
    // ~50% selectivity: col0 >= 50 (NULL rows in col0 must be filtered out!)
    cases.push_back(
      {"~50% selectivity",
       make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(50))});
    // 100% selectivity (even with NULLs in col0): col0 IS NULL OR col0 >= 0
    {
      std::vector<std::unique_ptr<ast_node>> or_ch;
      or_ch.push_back(std::make_unique<ast_node>(
        sirius::ast::unary_op{sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)}));
      or_ch.push_back(
        make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
      cases.push_back({"100% selectivity",
                       std::make_unique<ast_node>(sirius::ast::conjunction{
                         sirius::ast::conjunction::kind::op_or, std::move(or_ch)})});
    }

    for (auto const& tc : cases) {
      CAPTURE(tc.name);
      exp_executor mat_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

      // 1. select(input) -- all columns
      auto mat_all = mat_exec.select(tv);
      auto jit_all = jit_exec.select(tv);
      REQUIRE(mat_all != nullptr);
      REQUIRE(jit_all != nullptr);
      check_tables_match(jit_all->view(), mat_all->view());

      // 2. select(input, output_indices) -- projected columns
      auto mat_proj = mat_exec.select(tv, proj_indices);
      auto jit_proj = jit_exec.select(tv, proj_indices);
      REQUIRE(mat_proj != nullptr);
      REQUIRE(jit_proj != nullptr);
      check_tables_match(jit_proj->view(), mat_proj->view());

      // 3. select_with_survivors(input, output_indices, survivors)
      std::unique_ptr<cudf::column> mat_survivors;
      std::unique_ptr<cudf::column> jit_survivors;
      auto mat_surv_tbl = mat_exec.select_with_survivors(tv, proj_indices, mat_survivors);
      auto jit_surv_tbl = jit_exec.select_with_survivors(tv, proj_indices, jit_survivors);
      REQUIRE(mat_surv_tbl != nullptr);
      REQUIRE(jit_surv_tbl != nullptr);
      REQUIRE(mat_survivors != nullptr);
      REQUIRE(jit_survivors != nullptr);
      check_tables_match(jit_surv_tbl->view(), mat_surv_tbl->view());
      check_column_matches(jit_survivors->view(), mat_survivors->view());

      // Verify survivors are strictly ascending and non-nullable INT32
      CHECK(jit_survivors->type() == cudf::data_type{cudf::type_id::INT32});
      CHECK(jit_survivors->null_count() == 0);
      auto const h_surv = copy_column_to_host<std::int32_t>(jit_survivors->view());
      REQUIRE(static_cast<cudf::size_type>(h_surv.size()) == jit_surv_tbl->num_rows());
      for (std::size_t k = 1; k < h_surv.size(); ++k) {
        CHECK(h_surv[k - 1] < h_surv[k]);
      }
    }
  }

  SECTION("sliced input views (offset > 0) and 0-row empty input")
  {
    constexpr cudf::size_type total_rows = 600;
    std::vector<std::int32_t> vals(total_rows);
    std::vector<bool> valids(total_rows);
    std::vector<std::string> strs(total_rows);
    std::vector<bool> str_valids(total_rows, true);
    for (cudf::size_type i = 0; i < total_rows; ++i) {
      vals[i]   = i;
      valids[i] = (i % 5) != 0;
      strs[i]   = (i % 3 == 0) ? ("match_" + std::to_string(i)) : ("other_" + std::to_string(i));
    }

    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto col0  = ro.get_data()->cast<gpu_table_representation>().get_table_view().column(0);
    auto col1  = make_str_col(strs, str_valids);

    // Slice from row 37 to 550 (513 rows -> 3 blocks, non-aligned offset 37)
    auto sliced0 = cudf::slice(col0, {37, 550}, stream)[0];
    auto sliced1 = cudf::slice(col1->view(), {37, 550}, stream)[0];
    cudf::table_view sliced_tv{{sliced0, sliced1}};

    // Predicate: col0 >= 100 AND col1 LIKE 'match_%'
    std::vector<std::unique_ptr<ast_node>> like_args;
    like_args.push_back(make_ref_typed(1, varchar_t));
    like_args.push_back(make_str_const("match_%"));
    auto like_node = make_func(
      sirius::function_id::like, std::move(like_args), logical_type::make(type_id::BOOLEAN));

    std::vector<std::unique_ptr<ast_node>> and_ch;
    and_ch.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(100)));
    and_ch.push_back(std::move(like_node));
    auto pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(and_ch)});

    exp_executor mat_exec(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    std::array<cudf::size_type, 2> const indices{1, 0};
    std::unique_ptr<cudf::column> mat_surv;
    std::unique_ptr<cudf::column> jit_surv;
    auto mat_out = mat_exec.select_with_survivors(sliced_tv, indices, mat_surv);
    auto jit_out = jit_exec.select_with_survivors(sliced_tv, indices, jit_surv);
    check_tables_match(jit_out->view(), mat_out->view());
    check_column_matches(jit_surv->view(), mat_surv->view());

    // Also test 0-row sliced input
    auto empty0 = cudf::slice(col0, {50, 50}, stream)[0];
    auto empty1 = cudf::slice(col1->view(), {50, 50}, stream)[0];
    cudf::table_view empty_tv{{empty0, empty1}};
    std::unique_ptr<cudf::column> empty_surv;
    auto empty_out = jit_exec.select_with_survivors(empty_tv, indices, empty_surv);
    REQUIRE(empty_out != nullptr);
    CHECK(empty_out->num_rows() == 0);
    REQUIRE(empty_out->num_columns() == 2);
    CHECK(empty_out->view().column(0).type().id() == cudf::type_id::STRING);
    CHECK(empty_out->view().column(1).type().id() == cudf::type_id::INT32);
    REQUIRE(empty_surv != nullptr);
    CHECK(empty_surv->size() == 0);
    CHECK(empty_surv->type().id() == cudf::type_id::INT32);
  }

  SECTION(
    "FilterSink with narrowed physical carriers (in-register Carrier Restoration & narrow-domain "
    "comparison) and in-tree Materialization Boundaries")
  {
    std::vector<std::int16_t> narrow_vals = {5, 15, 25, 35, 45, 55, 65, 75};
    auto col_narrow =
      make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_vals);
    std::vector<std::string> str_vals = {"aa", "BBB", "cc", "DDD", "ee", "FFF", "gg", "HHH"};
    std::vector<bool> str_valids(8, true);
    auto col_str = make_str_col(str_vals, str_valids);
    cudf::table_view tv{{col_narrow->view(), col_str->view()}};

    // 1. Narrow-domain comparison in filter: narrow_col > 30
    auto narrow_cmp =
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, bigint_t), make_bigint_const(30));
    exp_executor jit_narrow(
      *narrow_cmp, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    exp_executor mat_narrow(
      *narrow_cmp, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});

    auto jit_n_out = jit_narrow.select(tv);
    auto mat_n_out = mat_narrow.select(tv);
    CHECK(jit_narrow.restored_reference_cast_count_for_testing() == 0);
    CHECK(jit_narrow.narrow_domain_comparison_count_for_testing() == 1);
    check_tables_match(jit_n_out->view(), mat_n_out->view());

    // 2. Filter with in-tree Materialization Boundary (upper(s) = 'DDD' OR narrow_col * 2 >= 110)
    std::vector<std::unique_ptr<ast_node>> up_args;
    up_args.push_back(make_ref_typed(1, varchar_t));
    auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);
    auto str_eq =
      make_cmp(sirius::comparison_type::equal, std::move(up_node), make_str_const("DDD"));

    std::vector<std::unique_ptr<ast_node>> mul_args;
    mul_args.push_back(make_ref_typed(0, bigint_t));
    mul_args.push_back(make_bigint_const(2));
    auto mul_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);
    auto num_ge =
      make_cmp(sirius::comparison_type::ge, std::move(mul_node), make_bigint_const(110));

    std::vector<std::unique_ptr<ast_node>> or_ch;
    or_ch.push_back(std::move(str_eq));
    or_ch.push_back(std::move(num_ge));
    auto boundary_pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_or, std::move(or_ch)});

    exp_executor jit_b(
      *boundary_pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    exp_executor mat_b(
      *boundary_pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});

    std::array<cudf::size_type, 1> const out_idx{1};
    std::unique_ptr<cudf::column> jit_surv;
    std::unique_ptr<cudf::column> mat_surv;
    auto jit_b_out = jit_b.select_with_survivors(tv, out_idx, jit_surv);
    auto mat_b_out = mat_b.select_with_survivors(tv, out_idx, mat_surv);
    CHECK(jit_b.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_b_out->view(), mat_b_out->view());
    check_column_matches(jit_surv->view(), mat_surv->view());
  }

  SECTION(
    "overflow in filter predicate throws invalid_input_exception unless guarded by TRY or "
    "short-circuited")
  {
    std::vector<std::int32_t> vals = {10, std::numeric_limits<std::int32_t>::max(), 20};
    std::vector<bool> valids       = {true, true, true};
    auto batch                     = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro                        = batch->to_read_only();
    auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

    auto make_ovf_add = [&]() {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(0, int_t));
      add_args.push_back(make_int_const(1));
      return make_func(sirius::function_id::add, std::move(add_args), int_t);
    };

    // 1. Unguarded overflow in filter predicate (col0 + 1 > 0) -> throws invalid_input_exception
    {
      auto pred = make_cmp(sirius::comparison_type::gt, make_ovf_add(), make_int_const(0));
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(jit_exec.select(tv), sirius::invalid_input_exception);

      std::array<cudf::size_type, 1> const idx{0};
      std::unique_ptr<cudf::column> surv;
      REQUIRE_THROWS_AS(jit_exec.select_with_survivors(tv, idx, surv),
                        sirius::invalid_input_exception);
    }

    // 2. Guarded by TRY: TRY(col0 + 1) > 15 -> row 1 overflows to NULL (filtered out), row 2 (21 >
    // 15) survives!
    {
      auto try_add = std::make_unique<ast_node>(
        sirius::ast::unary_op{sirius::ast::unary_op::kind::op_try, make_ovf_add()});
      auto pred = make_cmp(sirius::comparison_type::gt, std::move(try_add), make_int_const(15));
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      std::array<cudf::size_type, 1> const idx{0};
      std::unique_ptr<cudf::column> surv;
      auto out = jit_exec.select_with_survivors(tv, idx, surv);
      REQUIRE(out != nullptr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{20});
      CHECK(copy_column_to_host<std::int32_t>(surv->view()) == std::vector<std::int32_t>{2});
    }

    // 3. Short-circuited by Kleene AND: (col0 < 100) AND (col0 + 1 > 0) -> row 1 has col0 < 100
    // FALSE, so col0 + 1 is not evaluated!
    {
      std::vector<std::unique_ptr<ast_node>> and_ch;
      and_ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(100)));
      and_ch.push_back(make_cmp(sirius::comparison_type::gt, make_ovf_add(), make_int_const(0)));
      auto pred = std::make_unique<ast_node>(
        sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(and_ch)});
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto out = jit_exec.select(tv);
      REQUIRE(out != nullptr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }
  }
}

// ============================================================================
// Multi-tile compaction, projection tile boundaries, multi-chunk SWAR literals,
// 64-bit boundaries, and the DuckDB rounding contracts
// ============================================================================

namespace {

// Build the column buffers on the host and copy each buffer to the device once.
rmm::device_buffer make_mask_from_valids(std::vector<bool> const& valids,
                                         cudf::size_type& null_count,
                                         rmm::cuda_stream_view stream,
                                         rmm::device_async_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(valids.size());
  // cuDF reads masks in 64-byte padded units, so the buffer must have the padded allocation size.
  std::vector<cudf::bitmask_type> host(
    cudf::bitmask_allocation_size_bytes(n) / sizeof(cudf::bitmask_type), 0u);
  null_count = 0;
  for (cudf::size_type i = 0; i < n; ++i) {
    if (valids[i]) {
      host[i / 32] |= (1u << (i % 32));
    } else {
      ++null_count;
    }
  }
  rmm::device_buffer mask(host.size() * sizeof(cudf::bitmask_type), stream, mr);
  REQUIRE(cudaMemcpy(mask.data(),
                     host.data(),
                     host.size() * sizeof(cudf::bitmask_type),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return mask;
}

template <typename T>
std::unique_ptr<cudf::column> make_bulk_column(cudf::data_type type,
                                               std::vector<T> const& vals,
                                               std::vector<bool> const& valids,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  auto const n               = static_cast<cudf::size_type>(vals.size());
  cudf::size_type null_count = 0;
  rmm::device_buffer mask =
    valids.empty() ? rmm::device_buffer{} : make_mask_from_valids(valids, null_count, stream, mr);
  std::unique_ptr<cudf::column> col;
  if (cudf::is_timestamp(type)) {
    col = cudf::make_timestamp_column(type, n, std::move(mask), null_count, stream, mr);
  } else if (cudf::is_fixed_point(type)) {
    col = cudf::make_fixed_point_column(type, n, std::move(mask), null_count, stream, mr);
  } else {
    col = cudf::make_numeric_column(type, n, std::move(mask), null_count, stream, mr);
  }
  REQUIRE(cudaMemcpy(col->mutable_view().head<T>(),
                     vals.data(),
                     vals.size() * sizeof(T),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return col;
}

/**
 * @brief Device memory resource that hands out every block filled with 0xFF bytes, so that code
 *        which relies on new memory being zero fails whatever the upstream resource returns.
 */
class dirty_memory_resource {
 public:
  explicit dirty_memory_resource(rmm::device_async_resource_ref upstream) : _upstream(upstream) {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    auto* const block = _upstream.allocate(stream, bytes, alignment);
    // A blocking fill, so that it precedes the caller's first use of the block on any stream.
    if (bytes > 0 && cudaMemset(block, 0xFF, bytes) != cudaSuccess) {
      _upstream.deallocate(stream, block, bytes, alignment);
      throw std::runtime_error("dirty_memory_resource: cudaMemset failed");
    }
    return block;
  }

  void deallocate(::cuda::stream_ref stream,
                  void* block,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    _upstream.deallocate(stream, block, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }

  void deallocate_sync(void* block, std::size_t bytes, std::size_t alignment) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, block, bytes, alignment);
  }

  bool operator==(dirty_memory_resource const& other) const noexcept
  {
    return _upstream == other._upstream;
  }

  friend void get_property(dirty_memory_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  rmm::device_async_resource_ref _upstream;
};

std::unique_ptr<cudf::column> make_bulk_strings(std::vector<std::string> const& strs,
                                                std::vector<bool> const& valids,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(strs.size());
  std::vector<std::int32_t> offsets(static_cast<std::size_t>(n) + 1, 0);
  std::string chars;
  for (cudf::size_type i = 0; i < n; ++i) {
    offsets[i] = static_cast<std::int32_t>(chars.size());
    if (valids.empty() || valids[i]) { chars += strs[i]; }
  }
  offsets[n] = static_cast<std::int32_t>(chars.size());
  auto offsets_col =
    make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, offsets, {}, stream, mr);
  rmm::device_buffer chars_buf(chars.size(), stream, mr);
  if (!chars.empty()) {
    REQUIRE(cudaMemcpy(chars_buf.data(), chars.data(), chars.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
  }
  cudf::size_type null_count = 0;
  rmm::device_buffer mask =
    valids.empty() ? rmm::device_buffer{} : make_mask_from_valids(valids, null_count, stream, mr);
  return cudf::make_strings_column(
    n, std::move(offsets_col), std::move(chars_buf), null_count, std::move(mask));
}

// Compares validity and, for valid rows, the payload bytes (fixed width) or the text (strings).
void expect_columns_equal(cudf::column_view const& actual, cudf::column_view const& expected)
{
  REQUIRE(actual.type() == expected.type());
  REQUIRE(actual.size() == expected.size());
  CHECK(actual.null_count() == expected.null_count());
  auto const av = copy_valids_to_host(actual);
  auto const ev = copy_valids_to_host(expected);
  REQUIRE(av == ev);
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

void expect_tables_equal(cudf::table_view const& actual, cudf::table_view const& expected)
{
  REQUIRE(actual.num_columns() == expected.num_columns());
  REQUIRE(actual.num_rows() == expected.num_rows());
  for (cudf::size_type c = 0; c < actual.num_columns(); ++c) {
    CAPTURE(c);
    expect_columns_equal(actual.column(c), expected.column(c));
  }
}

}  // namespace

TEST_CASE(
  "nvrtc_jit - Materialization Boundaries are evaluated only for trees a fused kernel accepts",
  "[expression_evaluator][nvrtc_jit][compile_planning]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const struct_t  = logical_type::make(type_id::STRUCT);

  std::vector<std::string> const strs{"x", "X", "abc", "", "xx", "x", "Abc", "X"};
  std::vector<bool> const str_valids{true, true, true, true, true, false, true, true};
  auto const col_s = make_bulk_strings(strs, str_valids, stream, mr);
  auto const col_a = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {1, 2, 3, 4, 5, 6, 7, 8}, {}, stream, mr);
  auto const col_b = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {10, 0, 10, 0, 10, 0, 10, 0}, {}, stream, mr);
  auto const col_c = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {5, 5, 5, 5, 5, 5, 5, 5}, {}, stream, mr);
  cudf::table_view const tv{{col_s->view(), col_a->view(), col_b->view(), col_c->view()}};

  auto upper_s = [&] {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    return make_func(sirius::function_id::upper, std::move(args), varchar_t);
  };
  auto upper_s_eq_x = [&] {
    return make_cmp(sirius::comparison_type::equal, upper_s(), make_str_const("X"));
  };
  auto binary = [&](sirius::function_id fid,
                    std::unique_ptr<ast_node> l,
                    std::unique_ptr<ast_node> r,
                    logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(fid, std::move(args), ret);
  };
  auto make_policy = [](exp_strategy_enum s) { return sirius::expression_query_policy{s}; };

  SECTION("a tree no fused kernel can compute evaluates none of its boundaries for NVRTC_JIT")
  {
    // row(upper(s)) is STRUCT, so neither it nor its boundary-only child compiles.
    std::vector<std::unique_ptr<ast_node>> row_args;
    row_args.push_back(upper_s());
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_func(sirius::function_id::row, std::move(row_args), struct_t));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    auto const out = jit_exec.evaluate(tv);
    REQUIRE(out->num_columns() == 1);
    CHECK(out->num_rows() == tv.num_rows());
    CHECK(out->get_column(0).type().id() == cudf::type_id::STRUCT);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 0);
  }

  SECTION("a boundary under an uncompilable ancestor is evaluated once")
  {
    // The VARCHAR CASE cannot be a fused kernel's output, but its WHEN can.
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({upper_s_eq_x(), make_ref_typed(0, varchar_t)});
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_str_const("none"), varchar_t}));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(exprs, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    auto const jit_out = jit_exec.evaluate(tv);
    auto const mat_out = mat_exec.evaluate(tv);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("a mixed VARCHAR and fixed-width projection evaluates each boundary once")
  {
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(upper_s());
    std::vector<std::unique_ptr<ast_node>> len_args;
    len_args.push_back(upper_s());
    exprs.push_back(binary(sirius::function_id::add,
                           make_func(sirius::function_id::strlen, std::move(len_args), bigint_t),
                           make_ref_typed(1, bigint_t),
                           bigint_t));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(exprs, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    auto const jit_out = jit_exec.evaluate(tv);
    auto const mat_out = mat_exec.evaluate(tv);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("a filter whose predicate has a boundary is accepted")
  {
    // upper(s) = 'X' AND a + b > c
    std::vector<std::unique_ptr<ast_node>> and_args;
    and_args.push_back(upper_s_eq_x());
    and_args.push_back(make_cmp(sirius::comparison_type::gt,
                                binary(sirius::function_id::add,
                                       make_ref_typed(1, bigint_t),
                                       make_ref_typed(2, bigint_t),
                                       bigint_t),
                                make_ref_typed(3, bigint_t)));
    auto const pred = make_conj(sirius::ast::conjunction::kind::op_and, std::move(and_args));
    REQUIRE(pred->return_type().id() == type_id::BOOLEAN);

    exp_executor jit_exec(*pred, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(*pred, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    std::array<cudf::size_type, 2> const out_idx{0, 1};
    auto const jit_out = jit_exec.select(tv, out_idx);
    auto const mat_out = mat_exec.select(tv, out_idx);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    CHECK(jit_out->num_rows() == 2);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }
}

//===----------------------------------------------------------------------===//
// Poison Scopes: Overflow Poison raised in one kernel and guarded in another
//===----------------------------------------------------------------------===//
namespace {

constexpr auto int32_max = std::numeric_limits<std::int32_t>::max();
constexpr auto int32_min = std::numeric_limits<std::int32_t>::min();

/** One row of a `guard_table`: the guard `g` and the INTEGER operands `a` and `b`. */
struct guard_row {
  std::optional<std::int32_t> g;
  std::int32_t a;
  std::int32_t b;
};

/** A row on which no operation raises: `g` is 1 or 2, `a` is the row number, `b` is small. */
[[nodiscard]] guard_row clean_row(std::size_t i)
{
  return guard_row{i % 3 == 2 ? 2 : 1, static_cast<std::int32_t>(i), 7};
}

/**
 * A row that `g = 1` and `g <> 0` exclude, and on which `a + b` and `CAST(a AS SMALLINT)` overflow
 * and `a % g` and `a // g` divide by zero.
 */
constexpr guard_row guarded_poison{0, int32_max, int32_max};

/** A row whose NULL guard excludes it, and on which `a + b` and `CAST(a AS SMALLINT)` overflow. */
constexpr guard_row null_guarded_poison{std::nullopt, int32_max, int32_max};

/** A row that `g = 1` selects, and on which `a + b` and `CAST(a AS SMALLINT)` overflow. */
constexpr guard_row exposed_poison{1, int32_max, int32_max};

/**
 * The input of the Poison Scope tests: column 0 is `g` (INTEGER, nullable when a row's guard is
 * NULL), 1 is `a`, 2 is `b`, 3 is `s` (VARCHAR, 'ab' on every row) and 4 is `d` (DATE, 2000-01-01
 * on every row).
 */
struct guard_table {
  std::vector<guard_row> rows;
  std::vector<std::unique_ptr<cudf::column>> columns;

  [[nodiscard]] cudf::table_view view() const
  {
    std::vector<cudf::column_view> views;
    for (auto const& column : columns) {
      views.push_back(column->view());
    }
    return cudf::table_view{views};
  }
};

constexpr std::int32_t guard_table_date = 10'957;  // 2000-01-01

[[nodiscard]] guard_table make_guard_table(std::vector<guard_row> rows,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  std::vector<std::int32_t> g;
  std::vector<bool> g_valid;
  std::vector<std::int32_t> a;
  std::vector<std::int32_t> b;
  for (auto const& row : rows) {
    g.push_back(row.g.value_or(0));
    g_valid.push_back(row.g.has_value());
    a.push_back(row.a);
    b.push_back(row.b);
  }
  if (std::ranges::all_of(g_valid, [](bool valid) { return valid; })) { g_valid.clear(); }
  cudf::data_type const int32_type{cudf::type_id::INT32};
  guard_table table;
  table.columns.push_back(make_bulk_column<std::int32_t>(int32_type, g, g_valid, stream, mr));
  table.columns.push_back(make_bulk_column<std::int32_t>(int32_type, a, {}, stream, mr));
  table.columns.push_back(make_bulk_column<std::int32_t>(int32_type, b, {}, stream, mr));
  table.columns.push_back(
    make_bulk_strings(std::vector<std::string>(rows.size(), "ab"), {}, stream, mr));
  table.columns.push_back(
    make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                   std::vector<std::int32_t>(rows.size(), guard_table_date),
                                   {},
                                   stream,
                                   mr));
  table.rows = std::move(rows);
  return table;
}

/** `count` clean rows in which the rows of @p positions that exist are replaced by @p poisoned. */
[[nodiscard]] std::vector<guard_row> guard_rows_with(std::size_t count,
                                                     std::initializer_list<std::size_t> positions,
                                                     guard_row poisoned)
{
  std::vector<guard_row> rows;
  for (std::size_t i = 0; i < count; ++i) {
    rows.push_back(clean_row(i));
  }
  for (auto const position : positions) {
    if (position < count) { rows[position] = poisoned; }
  }
  return rows;
}

// The types and operands of the Poison Scope expressions.
auto const guard_int_t      = logical_type::make(type_id::INTEGER);
auto const guard_smallint_t = logical_type::make(type_id::SMALLINT);
auto const guard_bigint_t   = logical_type::make(type_id::BIGINT);
auto const guard_varchar_t  = logical_type::make(type_id::VARCHAR);
auto const guard_date_t     = logical_type::make(type_id::DATE);

[[nodiscard]] std::unique_ptr<ast_node> ref_g() { return make_ref_typed(0, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_a() { return make_ref_typed(1, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_b() { return make_ref_typed(2, guard_int_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_s() { return make_ref_typed(3, guard_varchar_t); }
[[nodiscard]] std::unique_ptr<ast_node> ref_d() { return make_ref_typed(4, guard_date_t); }

template <typename... Operands>
[[nodiscard]] std::unique_ptr<ast_node> call_of(sirius::function_id function,
                                                logical_type result,
                                                Operands... operands)
{
  std::vector<std::unique_ptr<ast_node>> args;
  (args.push_back(std::move(operands)), ...);
  return make_func(function, std::move(args), std::move(result));
}

/** `CASE WHEN when THEN then ELSE otherwise END`. */
[[nodiscard]] std::unique_ptr<ast_node> case_of(std::unique_ptr<ast_node> when,
                                                std::unique_ptr<ast_node> then,
                                                std::unique_ptr<ast_node> otherwise,
                                                logical_type result)
{
  std::vector<sirius::ast::case_expr::when_then> cases;
  cases.push_back(sirius::ast::case_expr::when_then{std::move(when), std::move(then)});
  return std::make_unique<ast_node>(
    sirius::ast::case_expr{std::move(cases), std::move(otherwise), std::move(result)});
}

template <typename... Operands>
[[nodiscard]] std::unique_ptr<ast_node> conjunction_of(sirius::ast::conjunction::kind kind,
                                                       Operands... operands)
{
  std::vector<std::unique_ptr<ast_node>> children;
  (children.push_back(std::move(operands)), ...);
  return make_conj(kind, std::move(children));
}

[[nodiscard]] std::unique_ptr<ast_node> g_compared(sirius::comparison_type op, std::int32_t value)
{
  return make_cmp(op, ref_g(), make_int_const(value));
}
[[nodiscard]] std::unique_ptr<ast_node> g_is_1()
{
  return g_compared(sirius::comparison_type::equal, 1);
}
[[nodiscard]] std::unique_ptr<ast_node> g_is_not_0()
{
  return g_compared(sirius::comparison_type::not_equal, 0);
}
[[nodiscard]] std::unique_ptr<ast_node> a_plus_b()
{
  return call_of(sirius::function_id::add, guard_int_t, ref_a(), ref_b());
}
[[nodiscard]] std::unique_ptr<ast_node> a_mod_g()
{
  return call_of(sirius::function_id::mod, guard_int_t, ref_a(), ref_g());
}
[[nodiscard]] std::unique_ptr<ast_node> a_mod_g_is_1()
{
  return make_cmp(sirius::comparison_type::equal, a_mod_g(), make_int_const(1));
}
[[nodiscard]] std::unique_ptr<ast_node> as_text(std::unique_ptr<ast_node> value)
{
  return make_cast(std::move(value), guard_varchar_t, false);
}
[[nodiscard]] std::unique_ptr<ast_node> upper_of(std::unique_ptr<ast_node> text)
{
  return call_of(sirius::function_id::upper, guard_varchar_t, std::move(text));
}
[[nodiscard]] std::unique_ptr<ast_node> length_of(std::unique_ptr<ast_node> text)
{
  return call_of(sirius::function_id::strlen, guard_bigint_t, std::move(text));
}

/** The text of DuckDB's value for a row; nullopt for NULL. */
using guard_oracle = std::function<std::optional<std::string>(guard_row const&)>;

/**
 * An expression whose guard and guarded operation no single kernel holds: the operation is under a
 * Materialization Boundary, or the guard is evaluated on the materialize path.
 */
struct split_guard_shape {
  std::string name;
  std::function<std::unique_ptr<ast_node>()> build;
  guard_oracle expected;
  /** What the error names for an `exposed_poison` row; empty when such a row does not raise. */
  std::string exposed_site;
};

[[nodiscard]] std::string digits_of(std::int64_t value) { return std::to_string(value); }
[[nodiscard]] std::int64_t sum_of(guard_row const& row)
{
  return std::int64_t{row.a} + std::int64_t{row.b};
}
[[nodiscard]] bool selects(guard_row const& row, std::int32_t value) { return row.g == value; }
[[nodiscard]] bool has_divisor(guard_row const& row) { return row.g.has_value() && *row.g != 0; }

[[nodiscard]] std::vector<split_guard_shape> split_guard_shapes()
{
  std::string const sum_site  = "INTEGER + INTEGER -> INTEGER";
  std::string const cast_site = "CAST(INTEGER AS SMALLINT)";
  using kind                  = sirius::ast::conjunction::kind;
  std::vector<split_guard_shape> shapes;

  // The guard is in the kernel that reads the boundary.
  shapes.push_back(
    {"CASE WHEN g = 1 THEN strlen(upper(CAST(a + b AS VARCHAR))) ELSE -1 END",
     [] {
       return case_of(
         g_is_1(), length_of(upper_of(as_text(a_plus_b()))), make_bigint_const(-1), guard_bigint_t);
     },
     [](guard_row const& row) {
       return selects(row, 1) ? digits_of(digits_of(sum_of(row)).size()) : "-1";
     },
     sum_site});
  shapes.push_back(
    {"CASE WHEN g = 1 THEN strlen(concat(s, CAST(a + b AS VARCHAR))) ELSE -1 END",
     [] {
       return case_of(
         g_is_1(),
         length_of(
           call_of(sirius::function_id::concat, guard_varchar_t, ref_s(), as_text(a_plus_b()))),
         make_bigint_const(-1),
         guard_bigint_t);
     },
     [](guard_row const& row) {
       return selects(row, 1) ? digits_of(2 + digits_of(sum_of(row)).size()) : "-1";
     },
     sum_site});
  shapes.push_back(
    {"CASE WHEN g = 1 THEN strlen(s || CAST(a + b AS VARCHAR)) ELSE -1 END",
     [] {
       return case_of(
         g_is_1(),
         length_of(call_of(
           sirius::function_id::concat_operator, guard_varchar_t, ref_s(), as_text(a_plus_b()))),
         make_bigint_const(-1),
         guard_bigint_t);
     },
     [](guard_row const& row) {
       return selects(row, 1) ? digits_of(2 + digits_of(sum_of(row)).size()) : "-1";
     },
     sum_site});
  shapes.push_back(
    {"CASE WHEN g = 1 THEN strlen(upper(CAST(CAST(a AS SMALLINT) AS VARCHAR))) ELSE -1 END",
     [] {
       return case_of(g_is_1(),
                      length_of(upper_of(as_text(make_cast(ref_a(), guard_smallint_t, false)))),
                      make_bigint_const(-1),
                      guard_bigint_t);
     },
     [](guard_row const& row) {
       return selects(row, 1) ? digits_of(digits_of(row.a).size()) : "-1";
     },
     cast_site});
  shapes.push_back({"CASE WHEN g <> 0 THEN strlen(upper(CAST(a % g AS VARCHAR))) ELSE 0 END",
                    [] {
                      return case_of(g_is_not_0(),
                                     length_of(upper_of(as_text(a_mod_g()))),
                                     make_bigint_const(0),
                                     guard_bigint_t);
                    },
                    [](guard_row const& row) {
                      return has_divisor(row) ? digits_of(digits_of(row.a % *row.g).size()) : "0";
                    },
                    ""});

  // The CASE has a VARCHAR result, so the materialize path evaluates it and its guard.
  shapes.push_back(
    {"CASE WHEN g = 1 THEN CAST(a + b AS VARCHAR) ELSE 'n' END",
     [] { return case_of(g_is_1(), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t); },
     [](guard_row const& row) { return selects(row, 1) ? digits_of(sum_of(row)) : "n"; },
     sum_site});
  shapes.push_back(
    {"CASE WHEN g = 1 THEN CASE WHEN a < 100 THEN CAST(a + b AS VARCHAR) ELSE 'big' END ELSE 'n' "
     "END",
     [] {
       return case_of(g_is_1(),
                      case_of(make_cmp(sirius::comparison_type::lt, ref_a(), make_int_const(100)),
                              as_text(a_plus_b()),
                              make_str_const("big"),
                              guard_varchar_t),
                      make_str_const("n"),
                      guard_varchar_t);
     },
     [](guard_row const& row) -> std::optional<std::string> {
       if (!selects(row, 1)) { return "n"; }
       return row.a < 100 ? digits_of(sum_of(row)) : "big";
     },
     ""});
  // The arm's kernel reads a boundary of its own, upper(...), whose input is a third kernel.
  shapes.push_back(
    {"CASE WHEN g = 1 THEN CAST(strlen(upper(CAST(a + b AS VARCHAR))) + CAST(a AS BIGINT) AS "
     "VARCHAR) ELSE 'n' END",
     [] {
       return case_of(g_is_1(),
                      as_text(call_of(sirius::function_id::add,
                                      guard_bigint_t,
                                      length_of(upper_of(as_text(a_plus_b()))),
                                      make_cast(ref_a(), guard_bigint_t, false))),
                      make_str_const("n"),
                      guard_varchar_t);
     },
     [](guard_row const& row) -> std::optional<std::string> {
       if (!selects(row, 1)) { return "n"; }
       return digits_of(static_cast<std::int64_t>(digits_of(sum_of(row)).size()) + row.a);
     },
     sum_site});
  // The WHEN is an AND or OR, which one kernel computes as a condition.
  shapes.push_back(
    {"CASE WHEN g <> 0 AND a % g = 1 THEN 'odd' ELSE 'other' END",
     [] {
       return case_of(conjunction_of(kind::op_and, g_is_not_0(), a_mod_g_is_1()),
                      make_str_const("odd"),
                      make_str_const("other"),
                      guard_varchar_t);
     },
     [](guard_row const& row) { return has_divisor(row) && row.a % *row.g == 1 ? "odd" : "other"; },
     ""});
  shapes.push_back(
    {"CASE WHEN g = 0 OR a % g = 1 THEN s ELSE 'other' END",
     [] {
       return case_of(
         conjunction_of(kind::op_or, g_compared(sirius::comparison_type::equal, 0), a_mod_g_is_1()),
         ref_s(),
         make_str_const("other"),
         guard_varchar_t);
     },
     [](guard_row const& row) {
       return selects(row, 0) || (has_divisor(row) && row.a % *row.g == 1) ? "ab" : "other";
     },
     ""});
  shapes.push_back({"COALESCE(CASE WHEN g = 0 THEN s END, CAST(a % g AS VARCHAR))",
                    [] {
                      std::vector<std::unique_ptr<ast_node>> children;
                      children.push_back(case_of(g_compared(sirius::comparison_type::equal, 0),
                                                 ref_s(),
                                                 make_null_const(guard_varchar_t),
                                                 guard_varchar_t));
                      children.push_back(as_text(a_mod_g()));
                      return make_coalesce(std::move(children), guard_varchar_t);
                    },
                    [](guard_row const& row) -> std::optional<std::string> {
                      if (selects(row, 0)) { return "ab"; }
                      if (!row.g.has_value()) { return std::nullopt; }
                      return digits_of(row.a % *row.g);
                    },
                    ""});
  // Guard and operation are both under the boundary.
  shapes.push_back(
    {"strlen(upper(CASE WHEN g <> 0 THEN CAST(a // g AS VARCHAR) ELSE 'none' END))",
     [] {
       return length_of(upper_of(
         case_of(g_is_not_0(),
                 as_text(call_of(sirius::function_id::int_div, guard_int_t, ref_a(), ref_g())),
                 make_str_const("none"),
                 guard_varchar_t)));
     },
     [](guard_row const& row) {
       return has_divisor(row) ? digits_of(digits_of(row.a / *row.g).size()) : "4";
     },
     ""});
  return shapes;
}

/** Requires that @p column holds, row by row, the values and NULLs of @p oracle. */
void require_guard_values(cudf::column_view const& column,
                          std::span<guard_row const> rows,
                          guard_oracle const& oracle)
{
  REQUIRE(static_cast<std::size_t>(column.size()) == rows.size());
  auto const valid = copy_valids_to_host(column);
  std::vector<std::string> text;
  if (column.type().id() == cudf::type_id::STRING) {
    text = copy_string_column_to_host(column);
  } else {
    REQUIRE(column.type().id() == cudf::type_id::INT64);
    for (auto const value : copy_column_to_host<std::int64_t>(column)) {
      text.push_back(std::to_string(value));
    }
  }
  std::size_t mismatches = 0;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    auto const expected = oracle(rows[r]);
    if (valid[r] != expected.has_value() || (expected && text[r] != *expected)) {
      if (mismatches++ == 0) {
        UNSCOPED_INFO("row " << r << ": got " << (valid[r] ? text[r] : "NULL") << ", expected "
                             << expected.value_or("NULL"));
      }
    }
  }
  CHECK(mismatches == 0);
}

sirius::expression_query_policy const nvrtc_policy{exp_strategy_enum::NVRTC_JIT};

}  // namespace

TEST_CASE("nvrtc_jit - Overflow Poison that a guard outside its kernel excludes does not raise",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto rows = guard_rows_with(100, {0, 31, 32, 50, 99}, guarded_poison);
  for (auto const position : {7, 64}) {
    rows[position] = null_guarded_poison;
  }
  auto const table = make_guard_table(std::move(rows), stream, mr);
  auto const tv    = table.view();

  for (auto const& shape : split_guard_shapes()) {
    CAPTURE(shape.name);
    auto const expr = shape.build();
    exp_executor exec(*expr, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> out;
    REQUIRE_NOTHROW(out = exec.evaluate(tv));
    require_guard_values(out->view().column(0), table.rows, shape.expected);
  }
}

TEST_CASE(
  "nvrtc_jit - Overflow Poison raised outside the consuming kernel raises on a row DuckDB "
  "evaluates",
  "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const require_raises =
    [&](ast_node const& expr, guard_table const& table, std::string const& site) {
      exp_executor exec(expr, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(exec.evaluate(table.view()), sirius::invalid_input_exception);
      REQUIRE_THROWS_WITH(exec.evaluate(table.view()), Catch::Matchers::ContainsSubstring(site));
    };

  SECTION("a row its guard selects")
  {
    // Guarded poison surrounds the one row that must raise.
    auto rows        = guard_rows_with(100, {0, 31, 32, 99}, guarded_poison);
    rows[40]         = exposed_poison;
    auto const table = make_guard_table(std::move(rows), stream, mr);
    for (auto const& shape : split_guard_shapes()) {
      CAPTURE(shape.name);
      auto const expr = shape.build();
      if (shape.exposed_site.empty()) {
        exp_executor exec(*expr, mr, stream, nvrtc_policy);
        std::unique_ptr<cudf::table> out;
        REQUIRE_NOTHROW(out = exec.evaluate(table.view()));
        require_guard_values(out->view().column(0), table.rows, shape.expected);
      } else {
        require_raises(*expr, table, shape.exposed_site);
      }
    }
  }

  SECTION("an operation without a guard")
  {
    auto const table = make_guard_table(guard_rows_with(100, {57}, guarded_poison), stream, mr);
    require_raises(
      *length_of(upper_of(as_text(a_plus_b()))), table, "INTEGER + INTEGER -> INTEGER");
    require_raises(*as_text(a_plus_b()), table, "INTEGER + INTEGER -> INTEGER");
    require_raises(*length_of(upper_of(as_text(a_mod_g()))),
                   table,
                   "Overflow or division by zero in NVRTC evaluation of INTEGER % INTEGER");
  }

  SECTION("a guard that selects the rows that raise")
  {
    auto const table  = make_guard_table(guard_rows_with(100, {57}, guarded_poison), stream, mr);
    auto const g_is_0 = [] { return g_compared(sirius::comparison_type::equal, 0); };
    require_raises(
      *case_of(
        g_is_0(), length_of(upper_of(as_text(a_plus_b()))), make_bigint_const(-1), guard_bigint_t),
      table,
      "INTEGER + INTEGER -> INTEGER");
    require_raises(*case_of(g_is_0(), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t),
                   table,
                   "INTEGER + INTEGER -> INTEGER");
    // ELSE is evaluated on the rows no WHEN takes.
    require_raises(*case_of(g_is_1(), make_str_const("n"), as_text(a_plus_b()), guard_varchar_t),
                   table,
                   "INTEGER + INTEGER -> INTEGER");
    // A later COALESCE child is evaluated on the rows that are still NULL.
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      case_of(g_is_1(), ref_s(), make_null_const(guard_varchar_t), guard_varchar_t));
    children.push_back(as_text(a_plus_b()));
    require_raises(
      *make_coalesce(std::move(children), guard_varchar_t), table, "INTEGER + INTEGER -> INTEGER");
  }

  SECTION("a WHEN on a row no earlier WHEN took")
  {
    auto const table     = make_guard_table(guard_rows_with(100, {57}, guarded_poison), stream, mr);
    auto const two_whens = [](std::int32_t first_takes) {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(sirius::ast::case_expr::when_then{
        g_compared(sirius::comparison_type::equal, first_takes), make_str_const("first")});
      cases.push_back(sirius::ast::case_expr::when_then{a_mod_g_is_1(), make_str_const("odd")});
      return std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_str_const("other"), guard_varchar_t});
    };

    // `g = 0` takes the row whose `a % g` divides by zero, so DuckDB never evaluates the second
    // WHEN there.
    auto const guarded = two_whens(0);
    exp_executor exec(*guarded, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> out;
    REQUIRE_NOTHROW(out = exec.evaluate(table.view()));
    require_guard_values(
      out->view().column(0), table.rows, [](guard_row const& row) -> std::optional<std::string> {
        if (selects(row, 0)) { return "first"; }
        return row.a % *row.g == 1 ? "odd" : "other";
      });

    require_raises(*two_whens(5), table, "INTEGER % INTEGER");
  }

  SECTION("an operation whose value is NULL")
  {
    // `g + abs(a)` is NULL on row 1, where abs(a) overflows: DuckDB raises all the same.
    auto rows        = guard_rows_with(4, {}, guarded_poison);
    rows[1]          = guard_row{std::nullopt, int32_min, 0};
    auto const table = make_guard_table(std::move(rows), stream, mr);
    require_raises(*length_of(upper_of(
                     as_text(call_of(sirius::function_id::add,
                                     guard_int_t,
                                     ref_g(),
                                     call_of(sirius::function_id::abs, guard_int_t, ref_a()))))),
                   table,
                   "abs(INTEGER) -> INTEGER");
  }
}

TEST_CASE("nvrtc_jit - a constant WHEN keeps or drops the Overflow Poison of a whole branch",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const table  = make_guard_table(guard_rows_with(40, {0, 33}, guarded_poison), stream, mr);
  auto const bool_t = logical_type::make(type_id::BOOLEAN);
  auto const bool_const = [&](bool value) {
    return std::make_unique<ast_node>(sirius::ast::constant{sirius::value{value}, bool_t});
  };
  auto const all_rows_are = [&](ast_node const& expr, std::string const& value) {
    exp_executor exec(expr, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> out;
    REQUIRE_NOTHROW(out = exec.evaluate(table.view()));
    require_guard_values(out->view().column(0), table.rows, [&](guard_row const&) {
      return std::optional<std::string>{value};
    });
  };

  // DuckDB folds a constant WHEN away; the planner can still hand one to the evaluator.
  all_rows_are(
    *case_of(bool_const(true), make_str_const("x"), as_text(a_plus_b()), guard_varchar_t), "x");
  all_rows_are(
    *case_of(bool_const(false), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t), "n");
  all_rows_are(
    *case_of(make_null_const(bool_t), as_text(a_plus_b()), make_str_const("n"), guard_varchar_t),
    "n");

  auto const exposed =
    case_of(bool_const(false), make_str_const("x"), as_text(a_plus_b()), guard_varchar_t);
  exp_executor exec(*exposed, mr, stream, nvrtc_policy);
  REQUIRE_THROWS_AS(exec.evaluate(table.view()), sirius::invalid_input_exception);
}

TEST_CASE("nvrtc_jit - a guarded abs of the lowest INTEGER under a boundary does not raise",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const expr =
    case_of(g_is_1(),
            length_of(upper_of(as_text(call_of(sirius::function_id::abs, guard_int_t, ref_a())))),
            make_bigint_const(-1),
            guard_bigint_t);
  auto const oracle = [](guard_row const& row) {
    return selects(row, 1) ? digits_of(digits_of(std::abs(std::int64_t{row.a})).size()) : "-1";
  };

  auto rows          = guard_rows_with(40, {}, guarded_poison);
  rows[3]            = guard_row{0, int32_min, 0};
  rows[4]            = guard_row{1, -12345, 0};
  auto const guarded = make_guard_table(rows, stream, mr);
  exp_executor exec(*expr, mr, stream, nvrtc_policy);
  std::unique_ptr<cudf::table> out;
  REQUIRE_NOTHROW(out = exec.evaluate(guarded.view()));
  require_guard_values(out->view().column(0), guarded.rows, oracle);

  rows[3]            = guard_row{1, int32_min, 0};
  auto const exposed = make_guard_table(rows, stream, mr);
  REQUIRE_THROWS_WITH(exec.evaluate(exposed.view()),
                      Catch::Matchers::ContainsSubstring("abs(INTEGER) -> INTEGER"));
}

TEST_CASE("nvrtc_jit - TRY turns the Overflow Poison of a boundary into NULL",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const table = make_guard_table(guard_rows_with(70, {0, 32, 69}, guarded_poison), stream, mr);
  auto const expr =
    make_unary(sirius::ast::unary_op::kind::op_try, length_of(upper_of(as_text(a_plus_b()))));
  exp_executor exec(*expr, mr, stream, nvrtc_policy);
  std::unique_ptr<cudf::table> out;
  REQUIRE_NOTHROW(out = exec.evaluate(table.view()));
  require_guard_values(
    out->view().column(0), table.rows, [](guard_row const& row) -> std::optional<std::string> {
      if (sum_of(row) > int32_max) { return std::nullopt; }
      return digits_of(digits_of(sum_of(row)).size());
    });
}

TEST_CASE("nvrtc_jit - a projection list keeps guarded Overflow Poison apart per expression",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // One fused root with a boundary, and one VARCHAR root that takes the materialize path.
  auto const shapes = split_guard_shapes();
  auto const& fused = shapes.at(0);
  auto const& text  = shapes.at(5);
  REQUIRE(fused.name == "CASE WHEN g = 1 THEN strlen(upper(CAST(a + b AS VARCHAR))) ELSE -1 END");
  REQUIRE(text.name == "CASE WHEN g = 1 THEN CAST(a + b AS VARCHAR) ELSE 'n' END");
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(fused.build());
  exprs.push_back(text.build());
  exp_executor exec(exprs, mr, stream, nvrtc_policy);

  auto rows          = guard_rows_with(100, {0, 31, 32, 99}, guarded_poison);
  auto const guarded = make_guard_table(rows, stream, mr);
  std::unique_ptr<cudf::table> out;
  REQUIRE_NOTHROW(out = exec.evaluate(guarded.view()));
  require_guard_values(out->view().column(0), guarded.rows, fused.expected);
  require_guard_values(out->view().column(1), guarded.rows, text.expected);

  rows[40]           = exposed_poison;
  auto const exposed = make_guard_table(rows, stream, mr);
  REQUIRE_THROWS_AS(exec.evaluate(exposed.view()), sirius::invalid_input_exception);
}

TEST_CASE("nvrtc_jit - a Poison Mask names the poisoned rows of any batch shape",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const count = GENERATE(std::size_t{1},
                              std::size_t{31},
                              std::size_t{32},
                              std::size_t{33},
                              std::size_t{1023},
                              std::size_t{1024},
                              std::size_t{1025},
                              std::size_t{4097});
  // Where the poisoned rows are: the first row, the last row (which the items past the end of the
  // batch evaluate again), or the rows on either side of a bitmask word and of a kernel tile.
  enum class placement { first, last, edges };
  auto const where = GENERATE(placement::first, placement::last, placement::edges);
  auto const lead  = GENERATE(std::size_t{0}, std::size_t{5});
  CAPTURE(count, static_cast<int>(where), lead);

  auto const rows_with = [&](guard_row poisoned) {
    std::vector<guard_row> body;
    switch (where) {
      case placement::first: body = guard_rows_with(count, {0}, poisoned); break;
      case placement::last: body = guard_rows_with(count, {count - 1}, poisoned); break;
      case placement::edges:
        body = guard_rows_with(count, {31, 32, 63, 64, 1023, 1024, 4095, 4096}, poisoned);
        break;
    }
    // The rows before a sliced input raise if anything reads them.
    std::vector<guard_row> rows(lead, exposed_poison);
    rows.insert(rows.end(), body.begin(), body.end());
    return rows;
  };
  auto const sliced = [&](guard_table const& table) {
    return cudf::slice(
             table.view(),
             {static_cast<cudf::size_type>(lead), static_cast<cudf::size_type>(lead + count)},
             stream)
      .front();
  };

  auto const shapes = split_guard_shapes();
  for (auto const index : {std::size_t{0}, std::size_t{5}}) {
    auto const& shape = shapes.at(index);
    CAPTURE(shape.name);
    auto const expr = shape.build();
    exp_executor exec(*expr, mr, stream, nvrtc_policy);

    auto const guarded = make_guard_table(rows_with(guarded_poison), stream, mr);
    std::unique_ptr<cudf::table> out;
    REQUIRE_NOTHROW(out = exec.evaluate(sliced(guarded)));
    require_guard_values(
      out->view().column(0), std::span{guarded.rows}.subspan(lead), shape.expected);

    if (where != placement::edges || count > 31) {
      auto const exposed = make_guard_table(rows_with(exposed_poison), stream, mr);
      REQUIRE_THROWS_AS(exec.evaluate(sliced(exposed)), sirius::invalid_input_exception);
    }
  }
}

TEST_CASE("nvrtc_jit - an empty batch raises nothing and reports nothing",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const table = make_guard_table({}, stream, mr);
  for (auto const& shape : split_guard_shapes()) {
    CAPTURE(shape.name);
    auto const expr = shape.build();
    exp_executor exec(*expr, mr, stream, nvrtc_policy);
    std::unique_ptr<cudf::table> out;
    REQUIRE_NOTHROW(out = exec.evaluate(table.view()));
    CHECK(out->num_rows() == 0);
  }
}

TEST_CASE("nvrtc_jit - a filter drops the Overflow Poison of the rows an earlier operand decides",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);
  using kind  = sirius::ast::conjunction::kind;

  auto rows = guard_rows_with(100, {0, 31, 32, 50, 99}, guarded_poison);
  for (auto const position : {7, 64}) {
    rows[position] = null_guarded_poison;
  }
  auto const table = make_guard_table(rows, stream, mr);
  auto const tv    = table.view();

  struct guarded_filter {
    std::string name;
    std::unique_ptr<ast_node> predicate;
    bool fused;  ///< Whether a FilterSink kernel computes the predicate.
    std::function<bool(guard_row const&)> passes;
  };
  std::vector<guarded_filter> filters;
  filters.push_back({"g = 1 AND upper(CAST(a + b AS VARCHAR)) <> 'X'",
                     conjunction_of(kind::op_and,
                                    g_is_1(),
                                    make_cmp(sirius::comparison_type::not_equal,
                                             upper_of(as_text(a_plus_b())),
                                             make_str_const("X"))),
                     true,
                     [](guard_row const& row) { return selects(row, 1); }});
  filters.push_back(
    {"g = 0 OR upper(CAST(a % g AS VARCHAR)) = '1'",
     conjunction_of(
       kind::op_or,
       g_compared(sirius::comparison_type::equal, 0),
       make_cmp(sirius::comparison_type::equal, upper_of(as_text(a_mod_g())), make_str_const("1"))),
     true,
     [](guard_row const& row) {
       return selects(row, 0) || (has_divisor(row) && row.a % *row.g == 1);
     }});
  // DATE + INTEGER keeps the predicate out of every kernel, so the materialize path evaluates the
  // AND and a kernel of its own computes `a % g`.
  filters.push_back(
    {"g <> 0 AND d + (a % g) > DATE '2000-01-01'",
     conjunction_of(kind::op_and,
                    g_is_not_0(),
                    make_cmp(sirius::comparison_type::gt,
                             call_of(sirius::function_id::add, guard_date_t, ref_d(), a_mod_g()),
                             make_date_const(guard_table_date))),
     false,
     [](guard_row const& row) { return has_divisor(row) && row.a % *row.g > 0; }});
  filters.push_back(
    {"g = 0 OR d + (a % g) > DATE '2000-01-01'",
     conjunction_of(kind::op_or,
                    g_compared(sirius::comparison_type::equal, 0),
                    make_cmp(sirius::comparison_type::gt,
                             call_of(sirius::function_id::add, guard_date_t, ref_d(), a_mod_g()),
                             make_date_const(guard_table_date))),
     false,
     [](guard_row const& row) {
       return selects(row, 0) || (has_divisor(row) && row.a % *row.g > 0);
     }});

  for (auto const& filter : filters) {
    CAPTURE(filter.name);
    REQUIRE(sirius::nvrtc::plan_filter_sink(*filter.predicate, tv).has_value() == filter.fused);
    std::vector<std::int32_t> expected;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      if (filter.passes(rows[r])) { expected.push_back(static_cast<std::int32_t>(r)); }
    }
    // The values of `b`, the output column, at the surviving rows.
    std::vector<std::int32_t> expected_b;
    for (auto const r : expected) {
      expected_b.push_back(rows[static_cast<std::size_t>(r)].b);
    }
    std::array<cudf::size_type, 1> const output{2};
    exp_executor exec(*filter.predicate, mr, stream, nvrtc_policy);

    std::unique_ptr<cudf::table> all_columns;
    REQUIRE_NOTHROW(all_columns = exec.select(tv));
    CHECK(all_columns->num_columns() == tv.num_columns());
    CHECK(copy_column_to_host<std::int32_t>(all_columns->view().column(2)) == expected_b);

    std::unique_ptr<cudf::table> projected;
    REQUIRE_NOTHROW(projected = exec.select(tv, output));
    CHECK(copy_column_to_host<std::int32_t>(projected->view().column(0)) == expected_b);

    std::unique_ptr<cudf::column> survivors;
    std::unique_ptr<cudf::table> with_survivors;
    REQUIRE_NOTHROW(with_survivors = exec.select_with_survivors(tv, output, survivors));
    CHECK(copy_column_to_host<std::int32_t>(with_survivors->view().column(0)) == expected_b);
    REQUIRE(survivors != nullptr);
    CHECK(copy_column_to_host<std::int32_t>(survivors->view()) == expected);
  }

  SECTION("a row the earlier operand leaves undecided raises")
  {
    auto exposed_rows  = rows;
    exposed_rows[40]   = exposed_poison;
    auto const exposed = make_guard_table(exposed_rows, stream, mr);
    exp_executor fused(*filters[0].predicate, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_WITH(fused.select(exposed.view()),
                        Catch::Matchers::ContainsSubstring("INTEGER + INTEGER -> INTEGER"));

    // Without the guard every row evaluates `a % g`.
    auto const unguarded =
      make_cmp(sirius::comparison_type::gt,
               call_of(sirius::function_id::add, guard_date_t, ref_d(), a_mod_g()),
               make_date_const(guard_table_date));
    exp_executor unfused(*unguarded, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_WITH(unfused.select(tv),
                        Catch::Matchers::ContainsSubstring("INTEGER % INTEGER"));
  }

  SECTION("an AND evaluated as a value runs every operand on every row")
  {
    // The same AND in a projection list is a value, which DuckDB computes with `Execute`.
    exp_executor exec(*filters[2].predicate, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_WITH(exec.evaluate(tv), Catch::Matchers::ContainsSubstring("INTEGER % INTEGER"));
  }
}

TEST_CASE("nvrtc_jit - poison under a boundary compiles one more kernel, and only once it occurs",
          "[expression_evaluator][nvrtc_jit][sql_errors][poison_scope]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const shape    = split_guard_shapes().at(0);
  auto const expr     = shape.build();
  auto const clean    = make_guard_table(guard_rows_with(100, {}, guarded_poison), stream, mr);
  auto const poisoned = make_guard_table(guard_rows_with(100, {3, 64}, guarded_poison), stream, mr);
  auto& cache         = codegen::jit::KernelCache::instance();
  exp_executor exec(*expr, mr, stream, nvrtc_policy);

  cache.clear();
  REQUIRE(cache.size() == 0);
  // The kernel of `a + b`, which reports, and the kernel of the CASE, which reads upper(...).
  (void)exec.evaluate(clean.view());
  CHECK(cache.size() == 2);
  // Poison is part of the boundary column the CASE's kernel reads, as nullability is.
  (void)exec.evaluate(poisoned.view());
  CHECK(cache.size() == 3);
  (void)exec.evaluate(clean.view());
  (void)exec.evaluate(poisoned.view());
  CHECK(cache.size() == 3);
}

TEST_CASE("nvrtc_jit - multi-tile FilterSink compaction (scatter kernel) matches MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // 20,000 rows: 4 full 4096-row tiles and a 3,616-row partial tile. 100,003 rows: 24 full tiles
  // and a 1,699-row partial tile whose row count is not a multiple of 32, so the last ballot
  // word is partial too.
  for (cudf::size_type const n_rows : {20'000, 100'003}) {
    CAPTURE(n_rows);
    std::vector<std::int32_t> col0_vals(n_rows);
    std::vector<bool> col0_valids(n_rows);
    std::vector<std::int64_t> col1_vals(n_rows);
    std::vector<std::string> col2_strs(n_rows);
    std::vector<bool> col2_valids(n_rows);
    for (cudf::size_type i = 0; i < n_rows; ++i) {
      col0_vals[i]   = i % 1000;
      col0_valids[i] = (i % 97) != 0;
      col1_vals[i]   = static_cast<std::int64_t>(i) * 7 - 1000;
      col2_strs[i]   = "row_" + std::to_string(i) + "_v";
      col2_valids[i] = (i % 53) != 0;
    }
    auto col0 = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, col0_vals, col0_valids, stream, mr);
    auto col1 = make_bulk_column<std::int64_t>(
      cudf::data_type{cudf::type_id::INT64}, col1_vals, {}, stream, mr);
    auto col2 = make_bulk_strings(col2_strs, col2_valids, stream, mr);
    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};
    std::array<cudf::size_type, 2> const proj_indices{2, 1};

    struct selectivity_case {
      char const* name;
      std::unique_ptr<ast_node> pred;
    };
    std::vector<selectivity_case> cases;
    cases.push_back(
      {"0%", make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0))});
    cases.push_back(
      {"sparse ~0.1%",
       make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(7))});
    cases.push_back(
      {"~50%",
       make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(500))});
    cases.push_back(
      {"dense ~99.9%",
       make_cmp(sirius::comparison_type::not_equal, make_ref_typed(0, int_t), make_int_const(3))});
    {
      std::vector<std::unique_ptr<ast_node>> or_ch;
      or_ch.push_back(
        make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
      or_ch.push_back(
        make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
      cases.push_back({"100%", make_conj(sirius::ast::conjunction::kind::op_or, std::move(or_ch))});
    }
    {
      // A string predicate (generic LIKE) and a 64-bit comparison in one multi-tile filter.
      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(make_ref_typed(2, varchar_t));
      like_args.push_back(make_str_const("row_1%"));
      std::vector<std::unique_ptr<ast_node>> and_ch;
      and_ch.push_back(make_func(sirius::function_id::like, std::move(like_args), bool_t));
      and_ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(1, bigint_t), make_bigint_const(0)));
      cases.push_back({"string LIKE and INT64 compare",
                       make_conj(sirius::ast::conjunction::kind::op_and, std::move(and_ch))});
    }

    for (auto const& tc : cases) {
      CAPTURE(tc.name);
      exp_executor mat_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

      expect_tables_equal(jit_exec.select(tv)->view(), mat_exec.select(tv)->view());
      expect_tables_equal(jit_exec.select(tv, proj_indices)->view(),
                          mat_exec.select(tv, proj_indices)->view());

      std::unique_ptr<cudf::column> mat_survivors;
      std::unique_ptr<cudf::column> jit_survivors;
      auto mat_tbl = mat_exec.select_with_survivors(tv, proj_indices, mat_survivors);
      auto jit_tbl = jit_exec.select_with_survivors(tv, proj_indices, jit_survivors);
      expect_tables_equal(jit_tbl->view(), mat_tbl->view());
      REQUIRE(jit_survivors != nullptr);
      REQUIRE(mat_survivors != nullptr);
      expect_columns_equal(jit_survivors->view(), mat_survivors->view());
      CHECK(jit_survivors->null_count() == 0);
      auto const h_surv = copy_column_to_host<std::int32_t>(jit_survivors->view());
      REQUIRE(static_cast<cudf::size_type>(h_surv.size()) == jit_tbl->num_rows());
      std::size_t descents = 0;
      for (std::size_t k = 1; k < h_surv.size(); ++k) {
        if (h_surv[k - 1] >= h_surv[k]) { ++descents; }
      }
      CHECK(descents == 0);
      if (!h_surv.empty()) {
        CHECK(h_surv.front() >= 0);
        CHECK(h_surv.back() < n_rows);
      }
    }
  }
}

TEST_CASE("nvrtc_jit - FilterSink matches MATERIALIZE at every tile and warp boundary",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // A ballot word covers 32 rows, a warp's 16 ballot words cover 512 rows, and a tile is 4096 rows:
  // the row counts sit on and around each of those edges, down to a single row. Up to 4095 rows
  // only the last-tile loop runs, at 4096 and 8192 only the full-tile loop, otherwise both. From
  // 4097 rows on, the survivors are written by the scatter kernel, whose last tile ends on a warp
  // edge at 4608 rows.
  auto const n_rows = GENERATE(as<cudf::size_type>{},
                               1,
                               31,
                               32,
                               33,
                               255,
                               256,
                               257,
                               511,
                               512,
                               513,
                               4095,
                               4096,
                               4097,
                               4607,
                               4608,
                               4609,
                               8192,
                               9000);
  // `no_mask` columns carry no null mask, so the predicate is statically non-null; `none` columns
  // carry a mask with every row valid.
  enum class null_pattern { no_mask, none, every_eleventh, last_row, all };
  auto const pattern = GENERATE(null_pattern::no_mask,
                                null_pattern::none,
                                null_pattern::every_eleventh,
                                null_pattern::last_row,
                                null_pattern::all);
  CAPTURE(n_rows, static_cast<int>(pattern));

  std::vector<std::int32_t> col0_vals(n_rows);
  std::vector<std::string> col1_strs(n_rows);
  std::vector<bool> valids(pattern == null_pattern::no_mask ? 0 : n_rows);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    col0_vals[i] = i % 1000;
    col1_strs[i] = "row_" + std::to_string(i % 40) + "_v" + std::to_string(i % 7);
    switch (pattern) {
      case null_pattern::no_mask: break;
      case null_pattern::none: valids[i] = true; break;
      case null_pattern::every_eleventh: valids[i] = (i % 11) != 0; break;
      case null_pattern::last_row: valids[i] = i != n_rows - 1; break;
      case null_pattern::all: valids[i] = false; break;
    }
  }
  auto col0 = make_bulk_column<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, col0_vals, valids, stream, mr);
  auto col1 = make_bulk_strings(col1_strs, valids, stream, mr);
  cudf::table_view tv{{col0->view(), col1->view()}};

  auto const string_call = [&](sirius::function_id fid, std::string const& constant) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(1, varchar_t));
    args.push_back(make_str_const(constant));
    return make_func(fid, std::move(args), bool_t);
  };

  struct predicate_case {
    char const* name;
    std::unique_ptr<ast_node> pred;
  };
  std::vector<predicate_case> cases;
  cases.push_back(
    {"integer comparison",
     make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(500))});
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    cases.push_back({"comparison of a sum that can overflow",
                     make_cmp(sirius::comparison_type::gt,
                              make_func(sirius::function_id::add, std::move(args), int_t),
                              make_int_const(250))});
  }
  cases.push_back(
    {"string equality",
     make_cmp(
       sirius::comparison_type::equal, make_ref_typed(1, varchar_t), make_str_const("row_17_v3"))});
  cases.push_back({"multi-literal LIKE", string_call(sirius::function_id::like, "%w_1%v%")});
  cases.push_back({"backtracking LIKE", string_call(sirius::function_id::like, "row_3%_v_")});
  {
    std::vector<std::unique_ptr<ast_node>> or_ch;
    or_ch.push_back(make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
    or_ch.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
    cases.push_back(
      {"every row survives", make_conj(sirius::ast::conjunction::kind::op_or, std::move(or_ch))});
  }

  std::array<cudf::size_type, 2> const out_indices{1, 0};
  for (auto const& tc : cases) {
    CAPTURE(tc.name);
    exp_executor mat_exec(*tc.pred,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/false);
    exp_executor jit_exec(*tc.pred,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    std::unique_ptr<cudf::column> mat_survivors;
    std::unique_ptr<cudf::column> jit_survivors;
    auto mat_tbl = mat_exec.select_with_survivors(tv, out_indices, mat_survivors);
    auto jit_tbl = jit_exec.select_with_survivors(tv, out_indices, jit_survivors);
    expect_tables_equal(jit_tbl->view(), mat_tbl->view());
    REQUIRE(jit_survivors != nullptr);
    REQUIRE(mat_survivors != nullptr);
    expect_columns_equal(jit_survivors->view(), mat_survivors->view());
  }
}

TEST_CASE("nvrtc_jit - FilterSink keeps the survivors of a batch of many tiles in row order",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  // The predicate kernel adds to the status words and to the group totals of its workspace, which
  // therefore must not rely on the memory it is given being zero.
  dirty_memory_resource dirty{get_resource_ref(*space)};
  rmm::device_async_resource_ref mr{dirty};

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  // A scatter block finds where its tile's survivors start from the totals of the groups of 256
  // tiles before its group and the counts of the tiles before it in its group. 256 tiles make one
  // group and one more row starts a second. The batch that does not end on a tile edge ends in a
  // partial tile and a partial ballot word.
  constexpr cudf::size_type tile_rows = 4096;
  auto const n_rows                   = GENERATE_COPY(as<cudf::size_type>{},
                                    255 * tile_rows,
                                    256 * tile_rows,
                                    256 * tile_rows + 1,
                                    513 * tile_rows + 1699);
  CAPTURE(n_rows);

  // The value is 0 in every row of each fifth tile and spread over [0, 1024) elsewhere, so the
  // tile counts differ widely. Every seventh row of the nullable column is NULL.
  std::vector<std::int32_t> vals(static_cast<std::size_t>(n_rows));
  std::vector<bool> valids(static_cast<std::size_t>(n_rows));
  std::vector<std::string> strs(static_cast<std::size_t>(n_rows));
  std::vector<std::int32_t> expected_small;
  std::vector<std::int32_t> expected_small_valid;
  std::vector<std::int32_t> expected_zero;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    auto const scrambled = (static_cast<std::uint32_t>(i) * 2654435761U) >> 22U;
    vals[i]              = (i / tile_rows) % 5 == 0 ? 0 : static_cast<std::int32_t>(scrambled);
    valids[i]            = i % 7 != 0;
    strs[i]              = "v" + std::to_string(vals[i]);
    if (vals[i] < 32) { expected_small.push_back(i); }
    if (vals[i] < 32 && valids[i]) { expected_small_valid.push_back(i); }
    if (vals[i] == 0) { expected_zero.push_back(i); }
  }
  auto const int32_type = cudf::data_type{cudf::type_id::INT32};
  auto col0             = make_bulk_column<std::int32_t>(int32_type, vals, {}, stream, mr);
  auto col1             = make_bulk_column<std::int32_t>(int32_type, vals, valids, stream, mr);
  auto col2             = make_bulk_strings(strs, {}, stream, mr);
  cudf::table_view const tv{{col0->view(), col1->view(), col2->view()}};

  struct predicate_case {
    char const* name;
    std::unique_ptr<ast_node> pred;
    std::vector<std::int32_t> const* expected;
  };
  std::vector<predicate_case> cases;
  cases.push_back(
    {"integer comparison",
     make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(32)),
     &expected_small});
  cases.push_back(
    {"nullable integer comparison",
     make_cmp(sirius::comparison_type::lt, make_ref_typed(1, int_t), make_int_const(32)),
     &expected_small_valid});
  cases.push_back(
    {"string equality",
     make_cmp(sirius::comparison_type::equal, make_ref_typed(2, varchar_t), make_str_const("v0")),
     &expected_zero});

  std::array<cudf::size_type, 1> const out_indices{0};
  for (auto const& tc : cases) {
    CAPTURE(tc.name);
    exp_executor jit_exec(
      *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    std::unique_ptr<cudf::column> survivors;
    auto const filtered = jit_exec.select_with_survivors(tv, out_indices, survivors);
    REQUIRE(survivors != nullptr);
    REQUIRE(filtered->num_rows() == static_cast<cudf::size_type>(tc.expected->size()));
    CHECK(copy_column_to_host<std::int32_t>(survivors->view()) == *tc.expected);
  }
}

// Hidden: the batch needs about 1.5 GB of device memory, which the test memory space does not
// have, so the test allocates outside it. Run it with `sirius_unittest "[.filter_tile_groups]"`.
TEST_CASE(
  "nvrtc_jit - FilterSink keeps the survivors of a batch of more than 65536 tiles in row "
  "order",
  "[expression_evaluator][nvrtc_jit][filter_tiles][.filter_tile_groups]")
{
  auto stream = cudf::get_default_stream();
  rmm::mr::cuda_memory_resource device_memory;
  dirty_memory_resource dirty{device_memory};
  rmm::device_async_resource_ref mr{dirty};

  // Each thread of a scatter block reads every 256th total of the groups of 256 tiles before the
  // block's group, so only from the 258th group on does a thread read a second total.
  constexpr cudf::size_type tile_rows = 4096;
  constexpr cudf::size_type n_rows    = (257 * 256 + 1) * tile_rows + 1699;

  // Every row of each 997th tile survives and about 0.2 % of the rows elsewhere.
  std::vector<std::int8_t> vals(static_cast<std::size_t>(n_rows));
  std::vector<std::int32_t> expected;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    auto const scrambled = (static_cast<std::uint32_t>(i) * 2654435761U) >> 22U;
    vals[i]              = ((i / tile_rows) % 997 == 0 || scrambled < 2) ? 1 : 0;
    if (vals[i] != 0) { expected.push_back(i); }
  }
  auto col =
    make_bulk_column<std::int8_t>(cudf::data_type{cudf::type_id::BOOL8}, vals, {}, stream, mr);
  auto const pred = make_ref_typed(0, logical_type::make(type_id::BOOLEAN));
  exp_executor jit_exec(
    *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  std::array<cudf::size_type, 1> const out_indices{0};
  std::unique_ptr<cudf::column> survivors;
  auto const filtered =
    jit_exec.select_with_survivors(cudf::table_view{{col->view()}}, out_indices, survivors);
  REQUIRE(survivors != nullptr);
  REQUIRE(filtered->num_rows() == static_cast<cudf::size_type>(expected.size()));
  CHECK(copy_column_to_host<std::int32_t>(survivors->view()) == expected);
}

TEST_CASE("nvrtc_jit - FilterSink raises an overflow exactly when a row of the batch overflows",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // Up to 4095 rows only the partial-tile loop runs, at 4096 and 8192 only the full-tile loop,
  // otherwise both: 4097 and 9000 rows end in a partial tile that follows full ones.
  auto const n_rows = GENERATE(as<cudf::size_type>{}, 1, 33, 4095, 4096, 4097, 8192, 9000);
  CAPTURE(n_rows);

  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(make_ref_typed(0, int_t));
  args.push_back(make_int_const(1));
  auto const pred = make_cmp(sirius::comparison_type::gt,
                             make_func(sirius::function_id::add, std::move(args), int_t),
                             make_int_const(0));
  exp_executor jit_exec(
    *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  auto const int_max = std::numeric_limits<std::int32_t>::max();
  auto const select  = [&](std::vector<std::int32_t> const& vals, std::vector<bool> const& valids) {
    auto col = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, vals, valids, stream, mr);
    return jit_exec.select(cudf::table_view{{col->view()}});
  };

  SECTION("the first row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.front() = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("a row in the middle overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals[n_rows / 2] = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("the last row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.back() = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("NULL rows whose payload would overflow raise nothing")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    std::vector<bool> valids(n_rows, true);
    for (auto const null_row : {cudf::size_type{0}, n_rows / 2, n_rows - 1}) {
      vals[null_row]   = int_max;
      valids[null_row] = false;
    }
    CHECK(select(vals, valids)->num_rows() == std::ranges::count(valids, true));
  }
  SECTION("overflowing rows of the column outside a sliced batch raise nothing")
  {
    // The batch is a slice with a full tile of overflowing rows after it, which a partial tile's
    // items past the end of the batch would read if the row guard were missing.
    constexpr cudf::size_type rows_before = 7;
    constexpr cudf::size_type rows_after  = 4096;
    std::vector<std::int32_t> vals(rows_before + n_rows + rows_after, int_max);
    std::fill_n(vals.begin() + rows_before, n_rows, 0);
    auto col =
      make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, vals, {}, stream, mr);
    auto const batch = cudf::slice(col->view(), {rows_before, rows_before + n_rows}, stream)[0];
    CHECK(jit_exec.select(cudf::table_view{{batch}})->num_rows() == n_rows);
  }
}

TEST_CASE("nvrtc_jit - word-wise LIKE matches up to the last character byte of a column",
          "[expression_evaluator][nvrtc_jit][like_swar]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  auto const add_match = [&](sirius::function_id fid, std::string const& constant) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    args.push_back(make_str_const(constant));
    exprs.push_back(make_func(fid, std::move(args), bool_t));
  };
  add_match(sirius::function_id::contains, "needle");
  add_match(sirius::function_id::like, "%ne%dle%");
  add_match(sirius::function_id::contains, "le");
  add_match(sirius::function_id::like, "%twelve-bytes%le%");
  auto const expected_of = [](std::string const& s) {
    auto const twelve = s.find("twelve-bytes");
    return std::array<bool, 4>{
      s.find("needle") != std::string::npos,
      s.find("needle") != std::string::npos,
      s.find("le") != std::string::npos,
      twelve != std::string::npos && s.find("le", twelve + 12) != std::string::npos};
  };

  auto const expect_matches = [&](cudf::column_view const& col, std::span<std::string const> strs) {
    cudf::table_view tv{{col}};
    exp_executor jit_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    auto const out = jit_exec.evaluate(tv);
    REQUIRE(out->num_rows() == static_cast<cudf::size_type>(strs.size()));
    for (cudf::size_type c = 0; c < out->num_columns(); ++c) {
      auto const hits = copy_bool_column_to_host(out->view().column(c));
      for (std::size_t r = 0; r < strs.size(); ++r) {
        CAPTURE(c, r, strs[r]);
        CHECK((hits[r] != 0) == expected_of(strs[r])[static_cast<std::size_t>(c)]);
      }
    }
  };

  SECTION("a column of one string shorter than or just past one word")
  {
    // 2 to 9 character bytes in the whole column: its only word, or its second, is cut short.
    auto const len = GENERATE(as<std::size_t>{}, 2, 3, 4, 5, 6, 7, 8, 9);
    CAPTURE(len);
    for (std::string const& ending : {std::string{"le"}, std::string{"lx"}}) {
      std::vector<std::string> const strs{std::string(len - 2, 'e') + ending};
      auto const col = make_bulk_strings(strs, {}, stream, mr);
      expect_matches(col->view(), strs);
    }
  }

  SECTION("a match that ends at the last character byte, for every length of the last word")
  {
    // `tail` is the number of character bytes in the column's last 8-byte word (0: a whole word).
    // The last row ends with the literal, so the match's final bytes come from that word: a word
    // put together wrongly at any `tail` changes a result. The sliced column drops the last row,
    // which moves the end of the characters into the row before it. Results cannot show whether a
    // byte at or after the end of the characters was loaded, because a match that runs past the
    // end of its row is rejected whatever those bytes hold.
    auto const tail = GENERATE(as<std::size_t>{}, 0, 1, 2, 3, 4, 5, 6, 7);
    CAPTURE(tail);
    std::vector<std::string> strs{
      "", "twelve-bytes then needle", "no match here", "twelve-bytes", "xxneed", "le-needle"};
    std::size_t chars = 0;
    for (auto const& s : strs) {
      chars += s.size();
    }
    strs.front()   = std::string((8 + tail - chars % 8) % 8, 'p');
    auto const col = make_bulk_strings(strs, {}, stream, mr);
    expect_matches(col->view(), strs);

    auto const sliced =
      cudf::slice(col->view(), {0, static_cast<cudf::size_type>(strs.size()) - 1}, stream);
    expect_matches(sliced.front(), std::span{strs}.first(strs.size() - 1));
  }
}

TEST_CASE("nvrtc_jit - ProjectSink matches MATERIALIZE at every tile and warp boundary",
          "[expression_evaluator][nvrtc_jit][project_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t    = logical_type::make(type_id::INTEGER);
  auto const bigint_t = logical_type::make(type_id::BIGINT);
  auto const dbl_t    = logical_type::make(type_id::DOUBLE);
  auto const dec38_2  = logical_type::make_decimal(38, 2);

  // A validity word covers 32 rows, a thread's items are 256 rows apart, and a tile is 1024 rows:
  // the row counts sit on and around each of those edges, down to a single row.
  auto const n_rows = GENERATE(
    as<cudf::size_type>{}, 1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2048, 2500, 4133);
  enum class null_pattern { none, every_eleventh, last_row, all };
  auto const pattern = GENERATE(
    null_pattern::none, null_pattern::every_eleventh, null_pattern::last_row, null_pattern::all);
  CAPTURE(n_rows, static_cast<int>(pattern));

  std::vector<std::int32_t> col0_vals(n_rows);
  std::vector<bool> col0_valids(n_rows);
  std::vector<std::int64_t> col1_vals(n_rows);
  std::vector<double> col2_vals(n_rows);
  std::vector<__int128_t> col3_vals(n_rows);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    col0_vals[i] = i % 1000;
    switch (pattern) {
      case null_pattern::none: col0_valids[i] = true; break;
      case null_pattern::every_eleventh: col0_valids[i] = (i % 11) != 0; break;
      case null_pattern::last_row: col0_valids[i] = i != n_rows - 1; break;
      case null_pattern::all: col0_valids[i] = false; break;
    }
    col1_vals[i] = static_cast<std::int64_t>(i) - 2000;
    col2_vals[i] = static_cast<double>(i) * 0.25;
    col3_vals[i] = static_cast<__int128_t>(i) * 1'000'000'000'000LL - 50'000;
  }
  auto const col0_nulls = static_cast<cudf::size_type>(std::ranges::count(col0_valids, false));
  auto col0             = make_bulk_column<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, col0_vals, col0_valids, stream, mr);
  auto col1 = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, col1_vals, {}, stream, mr);
  auto col2 =
    make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, col2_vals, {}, stream, mr);
  auto col3 = make_bulk_column<__int128_t>(
    cudf::data_type{cudf::type_id::DECIMAL128, -2}, col3_vals, {}, stream, mr);
  cudf::table_view tv{{col0->view(), col1->view(), col2->view(), col3->view()}};

  // CASE WHEN col1 <cmp> -5000 THEN col1 ELSE NULL END: a nullable output whose rows are all
  // valid (gt) or all NULL (lt), since every col1 value is above -5000.
  auto const bigint_or_null = [&](sirius::comparison_type cmp) {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(cmp, make_ref_typed(1, bigint_t), make_bigint_const(-5000)),
      make_ref_typed(1, bigint_t)});
    return std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(bigint_t), bigint_t});
  };

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), int_t));  // nullable
  }
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(1, bigint_t));
    args.push_back(make_bigint_const(2));
    exprs.push_back(make_func(sirius::function_id::mul, std::move(args), bigint_t));  // non-null
  }
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)),
      make_ref_typed(0, int_t)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(int_t), int_t}));  // nullable
  }
  exprs.push_back(
    make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));  // non-null
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_double_const(0.5));
    exprs.push_back(make_func(sirius::function_id::mul, std::move(args), dbl_t));  // non-null
  }
  exprs.push_back(bigint_or_null(sirius::comparison_type::gt));
  exprs.push_back(bigint_or_null(sirius::comparison_type::lt));
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(3, dec38_2));
    args.push_back(make_dec128_const(125, 38, 2));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), dec38_2));  // non-null
  }
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)),
      make_ref_typed(3, dec38_2)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(dec38_2), dec38_2}));  // nullable
  }
  exprs.push_back(make_cmp(
    sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)));  // nullable

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());
  CHECK(jit_out->view().column(0).null_count() == col0_nulls);
  CHECK(jit_out->view().column(1).null_count() == 0);
  CHECK(jit_out->view().column(3).null_count() == 0);
  CHECK(jit_out->view().column(5).null_count() == 0);
  CHECK(jit_out->view().column(6).null_count() == n_rows);
  CHECK(jit_out->view().column(7).null_count() == 0);
  CHECK(jit_out->view().column(9).null_count() == col0_nulls);
}

TEST_CASE("nvrtc_jit - ProjectSink raises an overflow exactly when a row of the batch overflows",
          "[expression_evaluator][nvrtc_jit][project_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // 1025 and 2500 rows end in a tile whose items past the batch evaluate the last row again.
  auto const n_rows = GENERATE(as<cudf::size_type>{}, 1, 33, 1024, 1025, 2500);
  CAPTURE(n_rows);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), int_t));
  }
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  auto const int_max  = std::numeric_limits<std::int32_t>::max();
  auto const evaluate = [&](std::vector<std::int32_t> const& vals,
                            std::vector<bool> const& valids) {
    auto col = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, vals, valids, stream, mr);
    return jit_exec.evaluate(cudf::table_view{{col->view()}});
  };

  SECTION("the first row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.front() = int_max;
    REQUIRE_THROWS_AS(evaluate(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("the last row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.back() = int_max;
    REQUIRE_THROWS_AS(evaluate(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("a NULL last row whose payload would overflow raises nothing")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    std::vector<bool> valids(n_rows, true);
    vals.back()    = int_max;
    valids.back()  = false;
    auto const out = evaluate(vals, valids);
    CHECK(out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out->view().column(0)) == valids);
  }
  SECTION("overflowing rows of the column outside a sliced batch raise nothing")
  {
    // The batch is a slice with a full tile of overflowing rows after it, where an item past the
    // end of the batch would land if it read the row at its own position.
    constexpr cudf::size_type rows_before = 7;
    constexpr cudf::size_type rows_after  = 1024;
    std::vector<std::int32_t> vals(rows_before + n_rows + rows_after, int_max);
    std::fill_n(vals.begin() + rows_before, n_rows, 0);
    auto col =
      make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, vals, {}, stream, mr);
    auto const batch = cudf::slice(col->view(), {rows_before, rows_before + n_rows}, stream)[0];
    auto const out   = jit_exec.evaluate(cudf::table_view{{batch}});
    CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
          std::vector<std::int32_t>(n_rows, 1));
  }
}

TEST_CASE("nvrtc_jit - sliced DECIMAL128 and sliced nullable BOOL8 inputs match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dec38_2                   = logical_type::make_decimal(38, 2);
  auto const bool_t                    = logical_type::make(type_id::BOOLEAN);
  constexpr cudf::size_type total_rows = 300;
  std::vector<__int128_t> dec_vals(total_rows);
  std::vector<std::uint8_t> bool_vals(total_rows);
  std::vector<bool> bool_valids(total_rows);
  for (cudf::size_type i = 0; i < total_rows; ++i) {
    dec_vals[i]    = static_cast<__int128_t>(i) * 1'000'000'000'000LL - 50'000;
    bool_vals[i]   = static_cast<std::uint8_t>(i % 3 == 0);
    bool_valids[i] = (i % 7) != 0;
  }
  auto col_dec = make_bulk_column<__int128_t>(
    cudf::data_type{cudf::type_id::DECIMAL128, -2}, dec_vals, {}, stream, mr);
  auto col_bool = make_bulk_column<std::uint8_t>(
    cudf::data_type{cudf::type_id::BOOL8}, bool_vals, bool_valids, stream, mr);
  // Offset 37 is neither word- nor byte-group aligned, so the mask bit offset is exercised.
  auto const sliced_dec  = cudf::slice(col_dec->view(), {37, 263}, stream)[0];
  auto const sliced_bool = cudf::slice(col_bool->view(), {37, 263}, stream)[0];
  cudf::table_view tv{{sliced_dec, sliced_bool}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, dec38_2));
    args.push_back(make_dec128_const(125, 38, 2));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), dec38_2));
  }
  exprs.push_back(make_unary(sirius::ast::unary_op::kind::op_not, make_ref_typed(1, bool_t)));
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(
      sirius::ast::case_expr::when_then{make_ref_typed(1, bool_t), make_ref_typed(0, dec38_2)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_dec128_const(0, 38, 2), dec38_2}));
  }

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());
  CHECK(jit_out->view().column(1).null_count() == sliced_bool.null_count());
}

TEST_CASE(
  "nvrtc_jit - SWAR LIKE with multi-chunk literals and four literals matches the generic matcher",
  "[expression_evaluator][nvrtc_jit][swar_like]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // Literal lengths of 9, 25 and 32 bytes (2, 4 and 4 chunks of the SWAR verifier), near misses
  // in a later chunk, a literal ending exactly at the string end and one cut short by a byte, and
  // a varying prefix so literals start at every alignment within an 8-byte word.
  std::string const lit25          = "the-quick-brown-fox-jumps";
  std::string const lit32          = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
  constexpr cudf::size_type n_rows = 3'000;
  std::vector<std::string> rows(n_rows);
  std::vector<bool> valids(n_rows, true);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    std::string const pad(static_cast<std::size_t>(i % 13), 'x');
    switch (i % 9) {
      case 0: rows[i] = pad + lit25 + "-tail"; break;
      case 1: rows[i] = pad + "the-quick-brown-fox-jumpz-tail"; break;
      case 2: rows[i] = pad + "alpha...beta...gamma...delta"; break;
      case 3: rows[i] = pad + "alpha beta gamma"; break;
      case 4: rows[i] = pad + lit32; break;
      case 5: rows[i] = pad + lit32.substr(0, 31); break;
      case 6: rows[i] = pad + "zz-nine-byte-" + lit25; break;
      case 7: rows[i] = ""; break;
      default: rows[i] = pad + "nine-byte" + pad; break;
    }
    if (i % 17 == 0) { valids[i] = false; }
  }
  auto col = make_bulk_strings(rows, valids, stream, mr);
  cudf::table_view tv{{col->view()}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  auto add_match = [&](sirius::function_id fid, std::string const& pattern) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    args.push_back(make_str_const(pattern));
    exprs.push_back(make_func(fid, std::move(args), bool_t));
  };
  std::vector<std::string> const patterns{"%" + lit25 + "%",
                                          "%alpha%beta%gamma%delta%",
                                          "%" + lit32 + "%",
                                          "%nine-byte%",
                                          "%nine-byte%" + lit25 + "%",
                                          "%brown-fox%alpha%",
                                          "%xx%nine%byte%xx%"};
  for (std::string const& pat : patterns) {
    add_match(sirius::function_id::like, pat);
    add_match(sirius::function_id::not_like, pat);
  }
  add_match(sirius::function_id::contains, "quick-brown-fox-jumps");
  add_match(sirius::function_id::contains, lit32);

  // The generated kernel binds one SWAR descriptor per pattern when the fast path is enabled.
  {
    sirius::nvrtc::translation_context ctx(tv, nullptr, sirius::nvrtc::like_policy{true});
    (void)ctx.produce(*exprs[0]);
    (void)ctx.produce(*exprs[2]);
    (void)ctx.produce(*exprs.back());
    CHECK(ctx.like_patterns().size() == 3);
    CHECK(ctx.like_patterns()[0].descriptor.literals[0].nchunks == 4);
    CHECK(ctx.like_patterns()[1].descriptor.n == 4);
  }

  // Reference: cudf::strings::like (the SWAR fast path disabled on the materialize side).
  exp_executor mat_exec(exprs,
                        mr,
                        stream,
                        sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                        exp_executor::default_min_ast_size,
                        /*like_swar_fastpath=*/false);
  exp_executor jit_exec(exprs,
                        mr,
                        stream,
                        sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                        exp_executor::default_min_ast_size,
                        /*like_swar_fastpath=*/true);
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());

  // The row kinds 0 and 6 (and only those) contain the 25-byte literal.
  auto const hit25 = copy_bool_column_to_host(jit_out->view().column(0));
  auto const jv    = copy_valids_to_host(jit_out->view().column(0));
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!jv[i]) { continue; }
    bool const expected = (i % 9 == 0) || (i % 9 == 6);
    if ((hit25[i] != 0) != expected) { FAIL("row " << i << " SWAR 25-byte literal mismatch"); }
  }
}

TEST_CASE("nvrtc_jit - integer arithmetic under TRY is exact up to the edges of every integer type",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  // The exact result of each operation, or nothing where DuckDB raises an error or returns NULL.
  struct exact {
    static std::optional<__int128_t> apply(function_id fid,
                                           __int128_t a,
                                           __int128_t b,
                                           __int128_t lowest)
    {
      __int128_t result = 0;
      switch (fid) {
        case function_id::add: return a + b;
        case function_id::sub: return a - b;
        case function_id::mul:
          if (__builtin_mul_overflow(a, b, &result)) { return std::nullopt; }
          return result;
        case function_id::div:
          if (b == 0) { return std::nullopt; }
          return a / b;
        case function_id::mod:
          // DuckDB raises for the lowest value modulo -1 as it does for their quotient.
          if (b == 0 || (a == lowest && b == -1)) { return std::nullopt; }
          return a % b;
        case function_id::negate: return -a;
        default: return a < 0 ? -a : a;
      }
    }
  };

  auto const check = [&]<typename T>(cudf::type_id carrier, type_id sql_type) {
    CAPTURE(cudf::type_to_name(cudf::data_type{carrier}));
    using limits            = std::numeric_limits<T>;
    __int128_t const lowest = limits::min();
    __int128_t const max    = limits::max();
    // root * root is 2^bits, and for a signed type (root / 2) * root is one past the maximum while
    // its negation is the lowest value.
    __int128_t const root = __int128_t{1} << (sizeof(T) * 4);
    std::vector<__int128_t> edges;
    for (__int128_t const e : {__int128_t{0},
                               __int128_t{1},
                               __int128_t{2},
                               __int128_t{3},
                               root / 2 - 1,
                               root / 2,
                               root / 2 + 1,
                               root - 1,
                               root,
                               root + 1,
                               max / 2,
                               max / 2 + 1,
                               max - 1,
                               max}) {
      if (e <= max) { edges.push_back(e); }
      if (limits::is_signed && e != 0) { edges.push_back(-e); }
    }
    if (limits::is_signed) { edges.push_back(lowest); }

    std::vector<T> lhs;
    std::vector<T> rhs;
    for (__int128_t const a : edges) {
      for (__int128_t const b : edges) {
        lhs.push_back(static_cast<T>(a));
        rhs.push_back(static_cast<T>(b));
      }
    }
    auto col_a = make_bulk_column<T>(cudf::data_type{carrier}, lhs, {}, stream, mr);
    auto col_b = make_bulk_column<T>(cudf::data_type{carrier}, rhs, {}, stream, mr);
    cudf::table_view const tv{{col_a->view(), col_b->view()}};

    auto const type = logical_type::make(sql_type);
    std::vector<function_id> operations{
      function_id::add, function_id::sub, function_id::mul, function_id::div, function_id::mod};
    if (limits::is_signed) {
      operations.push_back(function_id::negate);
      operations.push_back(function_id::abs);
    }
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (function_id const fid : operations) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, type));
      if (fid != function_id::negate && fid != function_id::abs) {
        args.push_back(make_ref_typed(1, type));
      }
      exprs.push_back(
        make_unary(sirius::ast::unary_op::kind::op_try, make_func(fid, std::move(args), type)));
    }
    exp_executor exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto const out = exec.evaluate(tv);

    for (std::size_t op = 0; op < operations.size(); ++op) {
      CAPTURE(static_cast<int>(operations[op]));
      auto const column = out->view().column(static_cast<cudf::size_type>(op));
      auto const valids = copy_valids_to_host(column);
      auto const values = copy_column_to_host<T>(column);
      for (std::size_t row = 0; row < lhs.size(); ++row) {
        auto const expected = exact::apply(operations[op], lhs[row], rhs[row], lowest);
        bool const fits     = expected && *expected >= lowest && *expected <= max;
        if (valids[row] != fits || (fits && values[row] != static_cast<T>(*expected))) {
          FAIL("operation " << static_cast<int>(operations[op]) << " on row " << row << ": lhs "
                            << static_cast<long double>(lhs[row]) << ", rhs "
                            << static_cast<long double>(rhs[row]) << ", valid " << valids[row]
                            << ", expected valid " << fits);
        }
      }
    }
  };
  check.template operator()<std::int8_t>(cudf::type_id::INT8, type_id::TINYINT);
  check.template operator()<std::int16_t>(cudf::type_id::INT16, type_id::SMALLINT);
  check.template operator()<std::int32_t>(cudf::type_id::INT32, type_id::INTEGER);
  check.template operator()<std::int64_t>(cudf::type_id::INT64, type_id::BIGINT);
  check.template operator()<std::uint8_t>(cudf::type_id::UINT8, type_id::UTINYINT);
  check.template operator()<std::uint16_t>(cudf::type_id::UINT16, type_id::USMALLINT);
  check.template operator()<std::uint32_t>(cudf::type_id::UINT32, type_id::UINTEGER);
  check.template operator()<std::uint64_t>(cudf::type_id::UINT64, type_id::UBIGINT);
}

TEST_CASE("nvrtc_jit - arithmetic and casts are exact up to the limits of their types",
          "[expression_evaluator][nvrtc_jit][decimal][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  using int128     = __int128_t;
  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const pow10 = [](int exponent) {
    int128 value = 1;
    for (int i = 0; i < exponent; ++i) {
      value *= 10;
    }
    return value;
  };
  // A SQL type together with the cuDF column type that carries it. `max` and `lowest` are the
  // limits of the SQL type: a DECIMAL holds fewer than 10^precision in magnitude, which is less
  // than its carrier holds, and DuckDB raises for a result outside it.
  struct carried {
    logical_type sql;
    cudf::data_type column;
    int scale;
    int precision;  // 0 for an integer type

    [[nodiscard]] int bits() const { return static_cast<int>(cudf::size_of(column)) * 8; }
    [[nodiscard]] bool is_signed() const { return !cudf::is_unsigned(column); }
    [[nodiscard]] int128 max() const
    {
      if (precision > 0) {
        int128 limit = 1;
        for (int i = 0; i < precision; ++i) {
          limit *= 10;
        }
        return limit - 1;
      }
      if (!is_signed()) { return (int128{1} << bits()) - 1; }
      return ((int128{1} << (bits() - 2)) - 1) * 2 + 1;
    }
    [[nodiscard]] int128 lowest() const
    {
      if (precision > 0) { return -max(); }
      return is_signed() ? -(int128{1} << (bits() - 2)) * 2 : 0;
    }
    [[nodiscard]] bool holds(int128 v) const { return v >= lowest() && v <= max(); }
  };
  auto const decimal = [](int precision, int scale) {
    auto const id = precision <= 9    ? cudf::type_id::DECIMAL32
                    : precision <= 18 ? cudf::type_id::DECIMAL64
                                      : cudf::type_id::DECIMAL128;
    return carried{
      logical_type::make_decimal(precision, scale), cudf::data_type{id, -scale}, scale, precision};
  };
  auto const integer = [](type_id sql, cudf::type_id column) {
    return carried{logical_type::make(sql), cudf::data_type{column}, 0, 0};
  };
  auto const upload = [&](carried const& type, std::vector<int128> const& values) {
    auto const as = [&]<typename T>() {
      std::vector<T> narrowed(values.begin(), values.end());
      return make_bulk_column<T>(type.column, narrowed, {}, stream, mr);
    };
    switch (cudf::size_of(type.column)) {
      case 1:
        return type.is_signed() ? as.template operator()<std::int8_t>()
                                : as.template operator()<std::uint8_t>();
      case 2:
        return type.is_signed() ? as.template operator()<std::int16_t>()
                                : as.template operator()<std::uint16_t>();
      case 4:
        return type.is_signed() ? as.template operator()<std::int32_t>()
                                : as.template operator()<std::uint32_t>();
      case 8:
        return type.is_signed() ? as.template operator()<std::int64_t>()
                                : as.template operator()<std::uint64_t>();
      default: return as.template operator()<int128>();
    }
  };
  auto const download = [](cudf::column_view const& column) {
    auto const as = [&]<typename T>() {
      auto const host = copy_column_to_host<T>(column);
      return std::vector<int128>(host.begin(), host.end());
    };
    switch (cudf::size_of(column.type())) {
      case 2: return as.template operator()<std::int16_t>();
      case 4: return as.template operator()<std::int32_t>();
      case 8: return as.template operator()<std::int64_t>();
      default: return as.template operator()<int128>();
    }
  };
  // Evaluates @p expr, which is NULL exactly where the operation under test fails, and compares
  // every row with @p expected.
  auto const check = [&](std::unique_ptr<ast_node> expr,
                         cudf::table_view const& tv,
                         std::vector<std::optional<int128>> const& expected) {
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(*expr, mr, stream, nvrtc);
    auto const out    = exec.evaluate(tv);
    auto const valids = copy_valids_to_host(out->view().column(0));
    auto const values = download(out->view().column(0));
    for (std::size_t row = 0; row < expected.size(); ++row) {
      if (valids[row] != expected[row].has_value() ||
          (expected[row] && values[row] != *expected[row])) {
        FAIL("row " << row << ": valid " << valids[row] << ", expected valid "
                    << expected[row].has_value());
      }
    }
  };
  // Values at both ends of @p type, around the square root of its range, and around @p bound.
  auto const edges = [](carried const& type, int128 bound = 0) {
    int128 const root = int128{1} << (type.bits() / 2);
    std::vector<int128> values;
    for (int128 const e : {int128{0},
                           int128{1},
                           int128{2},
                           int128{3},
                           root / 2 - 1,
                           root / 2,
                           root / 2 + 1,
                           root - 1,
                           root,
                           root + 1,
                           type.max() / 2,
                           type.max() / 2 + 1,
                           type.max() - 1,
                           type.max(),
                           bound - 1,
                           bound,
                           bound + 1}) {
      if (e < 0) { continue; }
      if (type.holds(e)) { values.push_back(e); }
      if (e != 0 && type.holds(-e)) { values.push_back(-e); }
    }
    values.push_back(type.lowest());
    return values;
  };

  SECTION("addition, subtraction and multiplication")
  {
    struct shape {
      function_id operation;
      carried lhs;
      carried rhs;
      carried result;
    };
    std::vector<shape> shapes;
    for (function_id const operation : {function_id::add, function_id::sub}) {
      shapes.push_back({operation, decimal(9, 2), decimal(9, 2), decimal(9, 2)});
      shapes.push_back({operation, decimal(9, 2), decimal(9, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(18, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(9, 0), decimal(18, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(18, 4), decimal(18, 4)});
      shapes.push_back({operation, decimal(38, 2), decimal(38, 2), decimal(38, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(38, 2), decimal(38, 2)});
      shapes.push_back({operation, decimal(38, 2), decimal(38, 4), decimal(38, 4)});
      shapes.push_back({operation, decimal(38, 0), decimal(18, 2), decimal(38, 2)});
      // An operand wider than the result.
      shapes.push_back({operation, decimal(18, 2), decimal(9, 2), decimal(9, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(38, 2), decimal(18, 2)});
    }
    shapes.push_back({function_id::mul, decimal(9, 0), decimal(9, 0), decimal(18, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(18, 0), decimal(18, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(18, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(18, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(38, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(9, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(38, 0), decimal(38, 0)});

    for (std::size_t index = 0; index < shapes.size(); ++index) {
      auto const& [operation, lhs, rhs, result] = shapes[index];
      CAPTURE(index);
      std::vector<int128> left;
      std::vector<int128> right;
      std::vector<std::optional<int128>> expected;
      int const common     = std::max(lhs.scale, rhs.scale);
      int128 const f_left  = pow10(common - lhs.scale);
      int128 const f_right = pow10(common - rhs.scale);
      for (int128 const a : edges(lhs)) {
        for (int128 const b : edges(rhs)) {
          left.push_back(a);
          right.push_back(b);
          int128 exact  = 0;
          bool overflow = false;
          if (operation == function_id::mul) {
            overflow = __builtin_mul_overflow(a, b, &exact);
          } else {
            int128 scaled_a = 0;
            int128 scaled_b = 0;
            overflow =
              __builtin_mul_overflow(a, f_left, &scaled_a) ||
              __builtin_mul_overflow(b, f_right, &scaled_b) ||
              (operation == function_id::add ? __builtin_add_overflow(scaled_a, scaled_b, &exact)
                                             : __builtin_sub_overflow(scaled_a, scaled_b, &exact));
          }
          expected.push_back(!overflow && result.holds(exact) ? std::optional{exact}
                                                              : std::nullopt);
        }
      }
      auto col_l = upload(lhs, left);
      auto col_r = upload(rhs, right);
      cudf::table_view const tv{{col_l->view(), col_r->view()}};
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, lhs.sql));
      args.push_back(make_ref_typed(1, rhs.sql));
      check(make_unary(sirius::ast::unary_op::kind::op_try,
                       make_func(operation, std::move(args), result.sql)),
            tv,
            expected);
    }
  }

  SECTION("a cast to a DECIMAL fails exactly from its limit on")
  {
    struct shape {
      carried source;
      carried target;
      int precision;
    };
    std::vector<shape> const shapes{
      {decimal(9, 2), decimal(9, 4), 9},
      {decimal(9, 0), decimal(18, 9), 18},
      {decimal(9, 2), decimal(18, 2), 18},
      {decimal(18, 2), decimal(9, 2), 9},
      {decimal(18, 0), decimal(38, 20), 38},
      {decimal(38, 0), decimal(38, 37), 38},
      {decimal(38, 1), decimal(38, 2), 38},
      {decimal(38, 2), decimal(18, 4), 18},
      {integer(type_id::TINYINT, cudf::type_id::INT8), decimal(9, 7), 9},
      {integer(type_id::SMALLINT, cudf::type_id::INT16), decimal(9, 5), 9},
      {integer(type_id::INTEGER, cudf::type_id::INT32), decimal(9, 2), 9},
      {integer(type_id::INTEGER, cudf::type_id::INT32), decimal(18, 9), 18},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(18, 0), 18},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(38, 20), 38},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(9, 0), 9},
      {integer(type_id::UINTEGER, cudf::type_id::UINT32), decimal(9, 0), 9},
      {integer(type_id::UBIGINT, cudf::type_id::UINT64), decimal(38, 19), 38}};
    for (std::size_t index = 0; index < shapes.size(); ++index) {
      auto const& [source, target, precision] = shapes[index];
      CAPTURE(index);
      // The cast multiplies by `factor` and fails from the first source value whose product has
      // more than `precision` digits.
      int128 const factor = pow10(target.scale - source.scale);
      int128 const bound  = pow10(precision) / factor;
      auto const values   = edges(source, bound);
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(v > -bound && v < bound ? std::optional{v * factor} : std::nullopt);
      }
      auto col = upload(source, values);
      cudf::table_view const tv{{col->view()}};
      check(make_cast(make_ref_typed(0, source.sql), target.sql, /*try_cast=*/true), tv, expected);
    }
  }

  // The sections below run operations whose operands cannot make them overflow, at both ends of
  // those operands, next to the nearest operation that can, at the first value that overflows.
  auto const int32  = integer(type_id::INTEGER, cudf::type_id::INT32);
  auto const bigint = integer(type_id::BIGINT, cudf::type_id::INT64);
  auto const hugeint =
    carried{logical_type::make(type_id::HUGEINT), cudf::data_type{cudf::type_id::DECIMAL128}, 0, 0};
  auto const try_of = [](std::unique_ptr<ast_node> expr) {
    return make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
  };
  auto const binary = [](function_id operation,
                         std::unique_ptr<ast_node> l,
                         std::unique_ptr<ast_node> r,
                         logical_type const& result) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(operation, std::move(args), result);
  };
  auto const widened = [&](std::uint32_t column) {
    return make_cast(make_ref_typed(column, int32.sql), bigint.sql, /*try_cast=*/false);
  };
  auto const in_type = [](carried const& type, int128 exact) {
    return type.holds(exact) ? std::optional{exact} : std::nullopt;
  };

  SECTION("integers widened by a cast multiply exactly")
  {
    std::vector<int128> left;
    std::vector<int128> right;
    std::vector<std::optional<int128>> expected;
    for (int128 const a : edges(int32)) {
      for (int128 const b : edges(int32)) {
        left.push_back(a);
        right.push_back(b);
        expected.emplace_back(a * b);
      }
    }
    auto col_l = upload(int32, left);
    auto col_r = upload(int32, right);
    cudf::table_view const tv{{col_l->view(), col_r->view()}};
    check(try_of(binary(function_id::mul, widened(0), widened(1), bigint.sql)), tv, expected);
  }

  SECTION("division and modulo by a literal")
  {
    auto const values = edges(int32);
    auto col          = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    for (std::int32_t const divisor : {3, -3, 7, 1, -1}) {
      CAPTURE(divisor);
      for (function_id const operation : {function_id::int_div, function_id::mod}) {
        std::vector<std::optional<int128>> expected;
        for (int128 const v : values) {
          // The lowest value by -1 raises for the quotient and for the remainder.
          if (v == int32.lowest() && divisor == -1) {
            expected.emplace_back(std::nullopt);
          } else {
            expected.emplace_back(operation == function_id::mod ? v % divisor : v / divisor);
          }
        }
        check(try_of(binary(
                operation, make_ref_typed(0, int32.sql), make_int_const(divisor), int32.sql)),
              tv,
              expected);
      }
    }
  }

  SECTION("a BIGINT column carried in 16 bits")
  {
    auto const carrier = carried{bigint.sql, cudf::data_type{cudf::type_id::INT16}, 0, 0};
    auto const values  = edges(carrier);
    auto col           = upload(carrier, values);
    cudf::table_view const tv{{col->view()}};
    auto const column = [&] { return make_ref_typed(0, bigint.sql); };
    auto const run = [&](std::unique_ptr<ast_node> expr, auto const& exact, carried const& type) {
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(in_type(type, exact(v)));
      }
      check(try_of(std::move(expr)), tv, expected);
    };
    auto const smallint = integer(type_id::SMALLINT, cudf::type_id::INT16);
    run(
      binary(function_id::mul, column(), column(), bigint.sql),
      [](int128 v) { return v * v; },
      bigint);
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(column());
      run(
        make_func(function_id::abs, std::move(args), bigint.sql),
        [](int128 v) { return v < 0 ? -v : v; },
        bigint);
    }
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(column());
      run(
        make_func(function_id::negate, std::move(args), bigint.sql),
        [](int128 v) { return -v; },
        bigint);
    }
    run(make_cast(column(), int32.sql, false), [](int128 v) { return v; }, int32);
    run(make_cast(column(), smallint.sql, false), [](int128 v) { return v; }, smallint);
    // One more than the largest 16-bit value does not fit SMALLINT: this addition keeps its check.
    run(
      make_cast(
        binary(function_id::add, column(), make_bigint_const(1), bigint.sql), smallint.sql, false),
      [](int128 v) { return v + 1; },
      smallint);
  }

  SECTION("a DECIMAL difference and its product are exact up to the precision of their types")
  {
    auto const price    = decimal(15, 2);
    auto const factor   = decimal(16, 2);
    auto const revenue  = decimal(18, 4);
    auto const one      = [&] { return make_dec64_const(100, 16, 2); };
    auto const discount = [&](std::uint32_t column) {
      return binary(function_id::sub, one(), make_ref_typed(column, price.sql), factor.sql);
    };
    std::vector<int128> prices;
    std::vector<int128> discounts;
    for (int128 const a : edges(price, pow10(9))) {
      for (int128 const b : edges(price, 100 - pow10(9))) {
        prices.push_back(a);
        discounts.push_back(b);
      }
    }
    // 999999999 * 1000000001 is the largest 18-digit value; 10^9 * 10^9 has 19 digits and fits
    // the 64-bit carrier.
    prices.push_back(999999999);
    discounts.push_back(100 - 1000000001);
    auto col_p = upload(price, prices);
    auto col_d = upload(price, discounts);
    cudf::table_view const tv{{col_p->view(), col_d->view()}};

    std::vector<std::optional<int128>> differences;
    std::vector<std::optional<int128>> products;
    for (std::size_t row = 0; row < prices.size(); ++row) {
      differences.emplace_back(100 - discounts[row]);
      int128 exact        = 0;
      bool const overflow = __builtin_mul_overflow(prices[row], 100 - discounts[row], &exact);
      products.push_back(overflow ? std::nullopt : in_type(revenue, exact));
    }
    REQUIRE(products.back() == std::optional{pow10(18) - 1});
    check(try_of(discount(1)), tv, differences);
    check(try_of(binary(function_id::mul, make_ref_typed(0, price.sql), discount(1), revenue.sql)),
          tv,
          products);
  }

  SECTION("a product by a literal overflows from the first literal that leaves the precision")
  {
    auto const dec14_0 = decimal(14, 0);
    auto const dec18_3 = decimal(18, 3);
    auto const values  = edges(int32);
    auto col           = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    // 2^31 * 465661287 is the last product of 18 digits, so the next literal overflows.
    for (std::int64_t const literal : {1000LL, 465661287LL, 465661288LL, 99999999999999LL}) {
      CAPTURE(literal);
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(in_type(dec18_3, v * literal));
      }
      check(try_of(binary(function_id::mul,
                          make_cast(make_ref_typed(0, int32.sql), dec14_0.sql, false),
                          make_dec64_const(literal, 14, 3),
                          dec18_3.sql)),
            tv,
            expected);
    }
  }

  SECTION("a product over COALESCE or CASE overflows by the values of every arm")
  {
    auto const values = edges(int32);
    std::vector<std::int32_t> payloads(values.begin(), values.end());
    std::vector<bool> valids(values.size(), true);
    // NULL rows keep an extreme payload under the cleared validity bit.
    for (std::size_t row = 0; row < valids.size(); row += 3) {
      valids[row] = false;
    }
    auto col_n = make_bulk_column<std::int32_t>(int32.column, payloads, valids, stream, mr);
    auto col_v = upload(int32, values);
    cudf::table_view const tv{{col_n->view(), col_v->view()}};
    // 2^31 * 2^32 is the lowest BIGINT, so that product never overflows; with 2^33 every value
    // from 2^30 on does, whichever arm it comes from.
    for (std::int64_t const multiplier : {std::int64_t{1} << 32, std::int64_t{1} << 33}) {
      CAPTURE(multiplier);
      std::vector<std::optional<int128>> coalesced;
      std::vector<std::optional<int128>> selected;
      for (std::size_t row = 0; row < values.size(); ++row) {
        coalesced.push_back(in_type(bigint, (valids[row] ? values[row] : 7) * multiplier));
        // CASE WHEN c1 > 0 THEN c1 ELSE c0 END is NULL where it selects a NULL c0.
        bool const takes_first = values[row] > 0;
        selected.push_back(takes_first || valids[row] ? in_type(bigint, values[row] * multiplier)
                                                      : std::nullopt);
      }
      std::vector<std::unique_ptr<ast_node>> children;
      children.push_back(widened(0));
      children.push_back(make_bigint_const(7));
      check(try_of(binary(function_id::mul,
                          make_coalesce(std::move(children), bigint.sql),
                          make_bigint_const(multiplier),
                          bigint.sql)),
            tv,
            coalesced);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(1, int32.sql), make_int_const(0)),
         widened(1)});
      check(try_of(binary(function_id::mul,
                          std::make_unique<ast_node>(
                            sirius::ast::case_expr{std::move(cases), widened(0), bigint.sql}),
                          make_bigint_const(multiplier),
                          bigint.sql)),
            tv,
            selected);
    }
  }

  SECTION("an operation that cannot overflow passes on the Overflow Poison of its operand")
  {
    // abs overflows for the lowest INTEGER; the cast and the product after it cannot.
    std::vector<int128> const values{0, -5, int32.lowest(), int32.max()};
    auto col = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    auto const expr = [&] {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, int32.sql));
      return binary(
        function_id::mul,
        make_cast(make_func(function_id::abs, std::move(args), int32.sql), bigint.sql, false),
        make_bigint_const(2),
        bigint.sql);
    };
    check(try_of(expr()), tv, {0, 10, std::nullopt, 2 * int32.max()});
    auto const unguarded = expr();
    exp_executor exec(*unguarded, mr, stream, nvrtc);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
  }

  SECTION("a column that holds more digits than its DECIMAL type overflows like any value")
  {
    // Nothing holds a column to its precision: this evaluator's DECIMAL division and the
    // materialize path pass on what the carrier holds. The second row has 19 digits.
    auto const dec18_2 = decimal(18, 2);
    auto col           = upload(dec18_2, {100, 1'999'999'999'999'999'998});
    cudf::table_view const tv{{col->view()}};
    auto const times_500 = [&] {
      return binary(function_id::mul,
                    make_cast(make_ref_typed(0, dec18_2.sql), bigint.sql, false),
                    make_bigint_const(500),
                    bigint.sql);
    };
    // 20000000000000000 * 500 does not fit a BIGINT.
    check(try_of(times_500()), tv, {500, std::nullopt});
    auto const unguarded = times_500();
    exp_executor exec(*unguarded, mr, stream, nvrtc);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

    // DuckDB negates the storage integer and does not look at the precision.
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, dec18_2.sql));
    check(try_of(make_func(function_id::negate, std::move(args), dec18_2.sql)),
          tv,
          {-100, -1'999'999'999'999'999'998});
  }

  SECTION("a negation or absolute value passes on more digits than its type has")
  {
    auto const unary =
      [](function_id operation, std::unique_ptr<ast_node> operand, logical_type const& result) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(std::move(operand));
        return make_func(operation, std::move(args), result);
      };
    for (function_id const operation : {function_id::negate, function_id::abs}) {
      CAPTURE(static_cast<int>(operation));
      int128 const sign = operation == function_id::negate ? -1 : 1;
      {
        // 1.5 * 10^38 is a HUGEINT and has one digit too many for a DECIMAL(38,0).
        auto col = upload(hugeint, {5, 15 * pow10(37), -15 * pow10(37)});
        cudf::table_view const tv{{col->view()}};
        check(make_cast(unary(operation, make_ref_typed(0, hugeint.sql), hugeint.sql),
                        logical_type::make_decimal(38, 0),
                        /*try_cast=*/true),
              tv,
              {sign * 5, std::nullopt, std::nullopt});
      }
      {
        // 9999999999999999.99 / 0.50 has 19 digits in a DECIMAL(18,2), which the division does
        // not check, and its integer part times 500 does not fit a BIGINT.
        auto const dec18_2 = decimal(18, 2);
        auto col           = upload(dec18_2, {100, dec18_2.max()});
        cudf::table_view const tv{{col->view()}};
        auto quotient = binary(function_id::div,
                               make_ref_typed(0, dec18_2.sql),
                               make_dec64_const(50, 18, 2),
                               dec18_2.sql);
        check(try_of(binary(
                function_id::mul,
                make_cast(unary(operation, std::move(quotient), dec18_2.sql), bigint.sql, false),
                make_bigint_const(500),
                bigint.sql)),
              tv,
              {sign * 1000, std::nullopt});
      }
    }
  }

  SECTION("HUGEINT arithmetic raises exactly where DuckDB does")
  {
    int128 const max    = hugeint.max();
    int128 const lowest = hugeint.lowest();
    int128 const pow126 = int128{1} << 126;
    int128 const pow64  = int128{1} << 64;
    int128 const pow63  = int128{1} << 63;
    std::vector<std::array<int128, 2>> const rows{{6 * pow10(37), 6 * pow10(37)},
                                                  {pow10(19), pow10(19)},
                                                  {3 * pow10(19), 3 * pow10(19)},
                                                  {max, 0},
                                                  {max, 1},
                                                  {max, -1},
                                                  {-max, 1},
                                                  {-max, -1},
                                                  {lowest, 0},
                                                  {0, lowest},
                                                  {lowest, 1},
                                                  {1, lowest},
                                                  {lowest, -1},
                                                  {-1, lowest},
                                                  {lowest, 2},
                                                  {lowest, lowest},
                                                  {pow126, 2},
                                                  {pow126 - 1, 2},
                                                  {-pow126, 2},
                                                  {2, -pow126},
                                                  {-pow126, -2},
                                                  {pow63, pow64},
                                                  {-pow63, pow64},
                                                  {pow64, pow64},
                                                  {pow64 - 1, pow63},
                                                  {-(pow64 - 1), pow63}};
    std::vector<int128> left;
    std::vector<int128> right;
    for (auto const& row : rows) {
      left.push_back(row[0]);
      right.push_back(row[1]);
    }
    auto col_l = upload(hugeint, left);
    auto col_r = upload(hugeint, right);
    cudf::table_view const tv{{col_l->view(), col_r->view()}};
    // DuckDB returns every sum and difference its 128 bits hold (`Hugeint::TryAddInPlace`,
    // `Hugeint::TrySubtractInPlace`). It multiplies magnitudes (`Hugeint::TryMultiply`), so the
    // lowest value, of magnitude 2^127, is a product only of itself by 1.
    auto const duckdb_returns = [&](function_id operation, int128 l, int128 r) {
      int128 exact = 0;
      if (operation == function_id::add) {
        return __builtin_add_overflow(l, r, &exact) ? std::nullopt : std::optional{exact};
      }
      if (operation == function_id::sub) {
        return __builtin_sub_overflow(l, r, &exact) ? std::nullopt : std::optional{exact};
      }
      bool const overflow = __builtin_mul_overflow(l, r, &exact);
      return overflow || (exact == lowest && l != lowest && r != lowest) ? std::nullopt
                                                                         : std::optional{exact};
    };
    for (function_id const operation : {function_id::add, function_id::sub, function_id::mul}) {
      CAPTURE(static_cast<int>(operation));
      std::vector<std::optional<int128>> expected;
      for (auto const& row : rows) {
        expected.push_back(duckdb_returns(operation, row[0], row[1]));
      }
      check(
        try_of(binary(
          operation, make_ref_typed(0, hugeint.sql), make_ref_typed(1, hugeint.sql), hugeint.sql)),
        tv,
        expected);
    }
    // More than 38 digits, and the lowest value as a sum, a difference and a product.
    REQUIRE(duckdb_returns(function_id::add, rows[0][0], rows[0][1]) == 12 * pow10(37));
    REQUIRE(duckdb_returns(function_id::mul, rows[1][0], rows[1][1]) == pow10(38));
    REQUIRE(duckdb_returns(function_id::add, -max, -1) == lowest);
    REQUIRE(duckdb_returns(function_id::sub, -max, 1) == lowest);
    REQUIRE(duckdb_returns(function_id::mul, lowest, 1) == lowest);
    REQUIRE_FALSE(duckdb_returns(function_id::mul, -pow126, 2).has_value());
  }

  SECTION("without TRY the first value past a limit raises and the last one inside returns")
  {
    auto const raises_only_past = [&](std::unique_ptr<ast_node> expr,
                                      carried const& type,
                                      std::array<int128, 2> inside,
                                      std::array<int128, 2> outside) {
      exp_executor exec(*expr, mr, stream, nvrtc);
      // The first row is 1 and 1, which raise under no operation, a modulo included.
      auto const evaluate = [&](std::array<int128, 2> row) {
        auto col_l = upload(type, {1, row[0]});
        auto col_r = upload(type, {1, row[1]});
        return exec.evaluate(cudf::table_view{{col_l->view(), col_r->view()}});
      };
      CHECK_NOTHROW(evaluate(inside));
      CHECK_THROWS_AS(evaluate(outside), sirius::invalid_input_exception);
    };
    auto const columns = [&](function_id operation, carried const& type, carried const& result) {
      return binary(
        operation, make_ref_typed(0, type.sql), make_ref_typed(1, type.sql), result.sql);
    };
    // A difference of 10^38 fits the 128-bit carrier and not the 38 digits.
    auto const dec38 = decimal(38, 2);
    raises_only_past(
      columns(function_id::sub, dec38, dec38), dec38, {dec38.max(), 0}, {dec38.max(), -1});
    raises_only_past(
      columns(function_id::add, dec38, dec38), dec38, {dec38.lowest(), 0}, {dec38.lowest(), -1});
    auto const dec18 = decimal(18, 0);
    raises_only_past(columns(function_id::add, dec18, dec18),
                     dec18,
                     {5 * pow10(17), 5 * pow10(17) - 1},
                     {5 * pow10(17), 5 * pow10(17)});
    raises_only_past(columns(function_id::mul, dec18, dec18),
                     dec18,
                     {999999999, 1000000001},
                     {pow10(9), pow10(9)});
    raises_only_past(
      columns(function_id::mod, int32, int32), int32, {int32.lowest(), 1}, {int32.lowest(), -1});
    raises_only_past(columns(function_id::mod, bigint, bigint),
                     bigint,
                     {bigint.lowest(), 1},
                     {bigint.lowest(), -1});
    raises_only_past(columns(function_id::mod, hugeint, hugeint),
                     hugeint,
                     {hugeint.lowest(), 1},
                     {hugeint.lowest(), -1});
    raises_only_past(columns(function_id::mod, hugeint, hugeint),
                     hugeint,
                     {hugeint.lowest() + 1, -1},
                     {hugeint.lowest(), -1});
    // A HUGEINT sum and difference raise only past the 128-bit carrier, far beyond 38 digits.
    raises_only_past(
      columns(function_id::add, hugeint, hugeint), hugeint, {hugeint.max(), 0}, {hugeint.max(), 1});
    raises_only_past(columns(function_id::add, hugeint, hugeint),
                     hugeint,
                     {-hugeint.max(), -1},
                     {hugeint.lowest(), -1});
    raises_only_past(columns(function_id::sub, hugeint, hugeint),
                     hugeint,
                     {-hugeint.max(), 1},
                     {hugeint.lowest(), 1});
    raises_only_past(columns(function_id::sub, hugeint, hugeint),
                     hugeint,
                     {hugeint.max(), 0},
                     {hugeint.max(), -1});
    // A HUGEINT product raises from a magnitude of 2^127 on, unless an operand has it.
    int128 const pow126 = int128{1} << 126;
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {pow126 - 1, 2}, {pow126, 2});
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {hugeint.lowest(), 1}, {-pow126, 2});
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {-hugeint.max(), 1}, {-pow126, 2});
  }
}

TEST_CASE("nvrtc_jit - a zero divisor raises on the rows where the division is evaluated",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  using sirius::ast::unary_op;
  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  enum column : std::uint32_t { dividend, divisor, zero, dividend_null_at_zero };

  // `dividend` by `divisor` is 20 by 4, 20 by 0, NULL by 0, 20 by NULL (a NULL is loaded with the
  // payload 0) and 15 by 2. `dividend_null_at_zero` is also NULL in the second row, which leaves no
  // zero divisor on a row whose operands are both valid. `zero` holds no NULL.
  auto const run = [&]<typename T>(
                     char const* type_name, logical_type const& sql, cudf::data_type carrier) {
    std::vector<T> const dividends{T(20), T(20), T(99), T(20), T(15)};
    std::vector<T> const divisors{T(4), T(0), T(0), T(0), T(2)};
    std::vector<T> const zeros(dividends.size(), T(0));
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      make_bulk_column<T>(carrier, dividends, {true, true, false, true, true}, stream, mr));
    columns.push_back(
      make_bulk_column<T>(carrier, divisors, {true, true, true, false, true}, stream, mr));
    columns.push_back(make_bulk_column<T>(carrier, zeros, {}, stream, mr));
    columns.push_back(
      make_bulk_column<T>(carrier, dividends, {true, false, false, true, true}, stream, mr));
    std::vector<cudf::column_view> views;
    for (auto const& col : columns) {
      views.push_back(col->view());
    }
    cudf::table_view const tv{views};

    auto const ref    = [&](column c) { return make_ref_typed(c, sql); };
    auto const divide = [&](function_id operation, column left, column right) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(ref(left));
      args.push_back(ref(right));
      return make_func(operation, std::move(args), sql);
    };
    auto const project = [&](std::unique_ptr<ast_node> const& expr) {
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, nvrtc);
      return exec.evaluate(tv);
    };
    auto const raises_division_by_zero = [&](auto const& evaluate) {
      REQUIRE_THROWS_AS(evaluate(), sirius::invalid_input_exception);
      REQUIRE_THROWS_WITH(evaluate(), Catch::Matchers::ContainsSubstring("division by zero"));
    };

    bool const floating = cudf::is_floating_point(carrier);
    for (function_id const operation : {function_id::div, function_id::int_div, function_id::mod}) {
      CAPTURE(type_name, sirius::to_duckdb_function_name(operation));
      // DuckDB raises for `//` in every type, and for `/` and `%` in every type but DOUBLE and
      // FLOAT, where they follow IEEE 754.
      bool const raises = operation == function_id::int_div || !floating;
      T const first     = operation == function_id::mod ? T(0) : T(5);
      T const last      = operation == function_id::mod ? T(1) : floating ? T(7.5) : T(7);
      auto const check  = [&](std::unique_ptr<cudf::table> const& out,
                             std::vector<bool> const& valid) {
        auto const col = out->view().column(0);
        CHECK(copy_valids_to_host(col) == valid);
        auto const values = copy_column_to_host<T>(col);
        CHECK(values.front() == first);
        CHECK(values.back() == last);
        return values;
      };

      // A zero divisor decides nothing on a row where an operand is NULL.
      check(project(divide(operation, dividend_null_at_zero, divisor)),
            {true, false, false, false, true});

      if (raises) {
        raises_division_by_zero([&] {
          auto const expr = divide(operation, dividend, divisor);
          exp_executor exec(*expr, mr, stream, nvrtc);
          return exec.evaluate(tv);
        });
      } else {
        auto const values =
          check(project(divide(operation, dividend, divisor)), {true, true, false, false, true});
        CHECK((operation == function_id::div ? std::isinf(static_cast<double>(values[1]))
                                             : std::isnan(static_cast<double>(values[1]))));
      }

      // TRY turns the raising row, and no other, into NULL.
      check(project(make_unary(unary_op::kind::op_try, divide(operation, dividend, divisor))),
            {true, !raises, false, false, true});

      if (!raises) { continue; }

      // DuckDB runs the later operand of a filter's AND only where the earlier one is TRUE, and a
      // CASE branch only on the rows that select it, so a guard on the divisor keeps the division
      // from the rows where it would raise. The same operands in the other order raise.
      auto const divisor_is_not_zero = [&] {
        return make_cmp(sirius::comparison_type::not_equal, ref(divisor), ref(zero));
      };
      auto const quotient_is_not_null = [&] {
        return make_unary(unary_op::kind::op_is_not_null, divide(operation, dividend, divisor));
      };
      {
        std::vector<std::unique_ptr<ast_node>> operands;
        operands.push_back(divisor_is_not_zero());
        operands.push_back(quotient_is_not_null());
        auto const guarded = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
        exp_executor exec(*guarded, mr, stream, nvrtc);
        std::unique_ptr<cudf::table> kept;
        REQUIRE_NOTHROW(kept = exec.select(tv));
        CHECK(kept->num_rows() == 2);
      }
      raises_division_by_zero([&] {
        std::vector<std::unique_ptr<ast_node>> operands;
        operands.push_back(quotient_is_not_null());
        operands.push_back(divisor_is_not_zero());
        auto const unguarded =
          make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
        exp_executor exec(*unguarded, mr, stream, nvrtc);
        return exec.select(tv);
      });
      {
        std::vector<sirius::ast::case_expr::when_then> cases;
        cases.push_back(sirius::ast::case_expr::when_then{divisor_is_not_zero(),
                                                          divide(operation, dividend, divisor)});
        std::unique_ptr<ast_node> const guarded =
          std::make_unique<ast_node>(sirius::ast::case_expr{std::move(cases), ref(zero), sql});
        auto const values = check(project(guarded), {true, true, true, true, true});
        CHECK(values[1] == T(0));
        CHECK(values[2] == T(0));
        CHECK(values[3] == T(0));
      }
    }
  };

  run.template operator()<std::int32_t>(
    "INTEGER", logical_type::make(type_id::INTEGER), cudf::data_type{cudf::type_id::INT32});
  run.template operator()<std::uint64_t>(
    "UBIGINT", logical_type::make(type_id::UBIGINT), cudf::data_type{cudf::type_id::UINT64});
  run.template operator()<std::int64_t>("DECIMAL(18,0)",
                                        logical_type::make_decimal(18, 0),
                                        cudf::data_type{cudf::type_id::DECIMAL64, 0});
  run.template operator()<__int128_t>("DECIMAL(38,0)",
                                      logical_type::make_decimal(38, 0),
                                      cudf::data_type{cudf::type_id::DECIMAL128, 0});
  run.template operator()<double>(
    "DOUBLE", logical_type::make(type_id::DOUBLE), cudf::data_type{cudf::type_id::FLOAT64});
  run.template operator()<float>(
    "FLOAT", logical_type::make(type_id::FLOAT), cudf::data_type{cudf::type_id::FLOAT32});
}

TEST_CASE("nvrtc_jit - UINT64 add carry, sub underflow, and mul overflow at the 2^64 boundary",
          "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const u64_t                  = logical_type::make(type_id::UBIGINT);
  auto const u64_max                = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::uint64_t> a_vals = {u64_max - 1, 0ULL, u64_max, 1ULL << 63};
  std::vector<std::uint64_t> b_vals = {1ULL, 1ULL, 2ULL, 2ULL};
  auto col_a =
    make_bulk_column<std::uint64_t>(cudf::data_type{cudf::type_id::UINT64}, a_vals, {}, stream, mr);
  auto col_b =
    make_bulk_column<std::uint64_t>(cudf::data_type{cudf::type_id::UINT64}, b_vals, {}, stream, mr);
  cudf::table_view tv{{col_a->view(), col_b->view()}};

  auto make_try = [&](sirius::function_id fid) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, u64_t));
    args.push_back(make_ref_typed(1, u64_t));
    return make_unary(sirius::ast::unary_op::kind::op_try, make_func(fid, std::move(args), u64_t));
  };
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_try(sirius::function_id::add));
  exprs.push_back(make_try(sirius::function_id::sub));
  exprs.push_back(make_try(sirius::function_id::mul));

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto out = jit_exec.evaluate(tv);

  // add: (2^64 - 2) + 1 fits exactly; 0 + 1; 2^64 - 1 + 2 carries; 2^63 + 2 fits.
  CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, true, false, true});
  auto const add_vals = copy_column_to_host<std::uint64_t>(out->view().column(0));
  CHECK(add_vals[0] == u64_max);
  CHECK(add_vals[1] == 1ULL);
  CHECK(add_vals[3] == (1ULL << 63) + 2ULL);
  // sub: 0 - 1 underflows; every other row is non-negative.
  CHECK(copy_valids_to_host(out->view().column(1)) == std::vector<bool>{true, false, true, true});
  auto const sub_vals = copy_column_to_host<std::uint64_t>(out->view().column(1));
  CHECK(sub_vals[0] == u64_max - 2);
  CHECK(sub_vals[2] == u64_max - 2);
  // mul: (2^64 - 2) * 1 fits; (2^64 - 1) * 2 and 2^63 * 2 overflow.
  CHECK(copy_valids_to_host(out->view().column(2)) == std::vector<bool>{true, true, false, false});
  auto const mul_vals = copy_column_to_host<std::uint64_t>(out->view().column(2));
  CHECK(mul_vals[0] == u64_max - 1);
  CHECK(mul_vals[1] == 0ULL);
}

TEST_CASE("nvrtc_jit - FLOAT/DOUBLE to integer casts round to nearest even like DuckDB",
          "[expression_evaluator][nvrtc_jit][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dbl_t     = logical_type::make(type_id::DOUBLE);
  auto const flt_t     = logical_type::make(type_id::FLOAT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const tinyint_t = logical_type::make(type_id::TINYINT);

  SECTION("DOUBLE -> INTEGER and FLOAT -> BIGINT: rounded values match MATERIALIZE and DuckDB")
  {
    std::vector<double> d_vals = {12.7, -2.5, 2.5, 3.5, -12.7, 0.49999, -0.5, 1e9 + 0.5};
    std::vector<float> f_vals  = {12.7f, -2.5f, 2.5f, 3.5f, -12.7f, 0.49999f, -0.5f, 1024.5f};
    auto col_d =
      make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, d_vals, {}, stream, mr);
    auto col_f =
      make_bulk_column<float>(cudf::data_type{cudf::type_id::FLOAT32}, f_vals, {}, stream, mr);
    cudf::table_view tv{{col_d->view(), col_f->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), int_t, false));
    exprs.push_back(make_cast(make_ref_typed(1, flt_t), bigint_t, false));

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    expect_tables_equal(jit_out->view(), mat_out->view());

    // DuckDB: SELECT CAST(x AS INTEGER) -> 13, -2, 2, 4, -13, 0, 0, 1000000000
    CHECK(copy_column_to_host<std::int32_t>(jit_out->view().column(0)) ==
          std::vector<std::int32_t>{13, -2, 2, 4, -13, 0, 0, 1'000'000'000});
    CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(1)) ==
          std::vector<std::int64_t>{13, -2, 2, 4, -13, 0, 0, 1024});
  }

  SECTION("the rounded value decides the range check")
  {
    // 2147483647.5 rounds to 2^31 (overflow); -2147483648.5 rounds to -2^31 (fits, ties to
    // even); 127.6 rounds to 128 (TINYINT overflow); -128.4 rounds to -128 (fits).
    std::vector<double> d_vals = {2147483647.5, -2147483648.5, 127.6, -128.4};
    auto col_d =
      make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, d_vals, {}, stream, mr);
    cudf::table_view tv{{col_d->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), int_t, true));
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), tinyint_t, true));
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto out = jit_exec.evaluate(tv);
    CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{false, true, true, true});
    auto const ints = copy_column_to_host<std::int32_t>(out->view().column(0));
    CHECK(ints[1] == std::numeric_limits<std::int32_t>::min());
    CHECK(ints[2] == 128);
    CHECK(ints[3] == -128);
    CHECK(copy_valids_to_host(out->view().column(1)) ==
          std::vector<bool>{false, false, false, true});
    CHECK(copy_column_to_host<std::int8_t>(out->view().column(1))[3] == -128);

    auto strict = make_cast(make_ref_typed(0, dbl_t), int_t, false);
    exp_executor strict_exec(
      *strict, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);
  }
}

TEST_CASE(
  "nvrtc_jit - every timestamp precision decrease rounds half away from the epoch like DuckDB",
  "[expression_evaluator][nvrtc_jit][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const ts_s_t  = logical_type::make(type_id::TIMESTAMP_SEC);
  auto const ts_ms_t = logical_type::make(type_id::TIMESTAMP_MS);
  auto const ts_us_t = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t = logical_type::make(type_id::TIMESTAMP_NS);
  auto const ts_inf  = std::numeric_limits<std::int64_t>::max();

  // DuckDB's TryCastTimestampBase: value / (scale / 2), +-1 away from zero, / 2.
  std::vector<std::int64_t> us_vals = {
    -1500, -1499, -500, -499, 0, 499, 500, 1499, 1500, -ts_inf, ts_inf};
  std::vector<std::int64_t> ns_vals = {
    -1'500'000'000, 499'999'999, 500'000'000, -500'000'000, 1, ts_inf, -ts_inf, 0, 0, 0, 0};
  auto col_us = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, us_vals, {}, stream, mr);
  auto col_ns = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ns_vals, {}, stream, mr);
  cudf::table_view tv{{col_us->view(), col_ns->view()}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_cast(make_ref_typed(0, ts_us_t), ts_ms_t, false));
  exprs.push_back(make_cast(make_ref_typed(0, ts_us_t), ts_s_t, false));
  exprs.push_back(make_cast(make_ref_typed(1, ts_ns_t), ts_s_t, false));
  exprs.push_back(make_cast(make_ref_typed(1, ts_ns_t), ts_ms_t, false));

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto out = jit_exec.evaluate(tv);
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(0)) ==
        std::vector<std::int64_t>{-2, -1, -1, 0, 0, 0, 1, 1, 2, -ts_inf, ts_inf});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(1)) ==
        std::vector<std::int64_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, -ts_inf, ts_inf});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(2)) ==
        std::vector<std::int64_t>{-2, 0, 1, -1, 0, ts_inf, -ts_inf, 0, 0, 0, 0});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(3)) ==
        std::vector<std::int64_t>{-1500, 500, 500, -500, 0, ts_inf, -ts_inf, 0, 0, 0, 0});
}

//===----------NVRTC numeric and temporal casts against DuckDB's own cast operators----------===//
namespace {

// DuckDB's scalar cast operators, called on the host: the oracle of the NVRTC cast tests below.
namespace duckdb_oracle {

[[nodiscard]] duckdb::hugeint_t to_hugeint(__int128_t v)
{
  return duckdb::hugeint_t{static_cast<std::int64_t>(v >> 64), static_cast<std::uint64_t>(v)};
}

[[nodiscard]] __int128_t from_hugeint(duckdb::hugeint_t v)
{
  return static_cast<__int128_t>(
    (static_cast<unsigned __int128>(static_cast<std::uint64_t>(v.upper)) << 64) | v.lower);
}

// CAST(DECIMAL(precision, scale) AS FLOAT or DOUBLE) of the DECIMAL's integer.
template <typename Float, typename Rep>
[[nodiscard]] Float decimal_to_float(Rep unscaled, int precision, int scale)
{
  duckdb::CastParameters parameters;
  Float result{};
  auto const width  = static_cast<std::uint8_t>(precision);
  auto const digits = static_cast<std::uint8_t>(scale);
  bool ok           = false;
  if constexpr (sizeof(Rep) == 16) {
    ok = duckdb::TryCastFromDecimal::Operation(
      to_hugeint(unscaled), result, parameters, width, digits);
  } else {
    ok = duckdb::TryCastFromDecimal::Operation(unscaled, result, parameters, width, digits);
  }
  if (!ok) { FAIL("DuckDB failed to cast a DECIMAL to a floating-point type"); }
  return result;
}

// TRY_CAST(value AS DECIMAL(precision, scale)): the DECIMAL's integer, or nothing where DuckDB
// fails.
template <typename Float>
[[nodiscard]] std::optional<__int128_t> float_to_decimal(Float value, int precision, int scale)
{
  std::string error;
  duckdb::CastParameters parameters{false, &error};
  auto const width  = static_cast<std::uint8_t>(precision);
  auto const digits = static_cast<std::uint8_t>(scale);
  auto const cast   = [&]<typename Rep>(Rep result) -> std::optional<__int128_t> {
    if (!duckdb::TryCastToDecimal::Operation(value, result, parameters, width, digits)) {
      return std::nullopt;
    }
    if constexpr (std::is_same_v<Rep, duckdb::hugeint_t>) {
      return from_hugeint(result);
    } else {
      return static_cast<__int128_t>(result);
    }
  };
  if (precision <= 9) { return cast(std::int32_t{}); }
  if (precision <= 18) { return cast(std::int64_t{}); }
  return cast(duckdb::hugeint_t{});
}

// TRY_CAST(value AS HUGEINT).
template <typename Float>
[[nodiscard]] std::optional<__int128_t> float_to_hugeint(Float value)
{
  duckdb::hugeint_t result{};
  if (!duckdb::TryCast::Operation(value, result, false)) { return std::nullopt; }
  return from_hugeint(result);
}

// TRY_CAST of a timestamp of type Src, given in its own ticks, to the precision of Dst.
template <typename Src, typename Dst>
[[nodiscard]] std::optional<std::int64_t> timestamp(std::int64_t ticks)
{
  Dst result{};
  if (!duckdb::TryCast::Operation(Src{ticks}, result, false)) { return std::nullopt; }
  return result.value;
}

}  // namespace duckdb_oracle

// 10^exponent for 0 <= exponent <= 38.
[[nodiscard]] __int128_t int128_pow10(int exponent)
{
  __int128_t value = 1;
  for (int i = 0; i < exponent; ++i) {
    value *= 10;
  }
  return value;
}

// unscaled / 10^scale as decimal text, which std::from_chars converts with correct rounding.
[[nodiscard]] std::string decimal_text(__int128_t unscaled, int scale)
{
  auto magnitude = unscaled < 0 ? -static_cast<unsigned __int128>(unscaled)
                                : static_cast<unsigned __int128>(unscaled);
  std::string digits;
  do {
    digits.push_back(static_cast<char>('0' + static_cast<int>(magnitude % 10)));
    magnitude /= 10;
  } while (magnitude != 0);
  if (unscaled < 0) { digits.push_back('-'); }
  std::reverse(digits.begin(), digits.end());
  return digits + "e-" + std::to_string(scale);
}

template <typename Float>
[[nodiscard]] Float nearest_float(std::string const& text)
{
  Float value{};
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    FAIL("std::from_chars rejected " << text);
  }
  return value;
}

// floor(a * b * 2^e) for the e that gives the product target_bits bits (at most 127).
[[nodiscard]] __int128_t product_of_bit_length(std::uint64_t a,
                                               unsigned __int128 b,
                                               int target_bits)
{
  auto const low = static_cast<unsigned __int128>(a) * static_cast<std::uint64_t>(b);
  auto const high =
    static_cast<unsigned __int128>(a) * static_cast<std::uint64_t>(b >> 64) + (low >> 64);
  // The product is high * 2^64 + the low 64 bits of `low`.
  auto const low_limb    = static_cast<std::uint64_t>(low);
  auto const high_top    = static_cast<std::uint64_t>(high >> 64);
  int const high_length  = high_top != 0 ? 64 + std::bit_width(high_top)
                                         : std::bit_width(static_cast<std::uint64_t>(high));
  int const length       = high != 0 ? 64 + high_length : std::bit_width(low_limb);
  int const right_shift  = length - target_bits;
  unsigned __int128 bits = 0;
  if (right_shift <= 0) {
    bits = ((high << 64) | low_limb) << -right_shift;
  } else if (right_shift >= 64) {
    bits = high >> (right_shift - 64);
  } else {
    bits = (high << (64 - right_shift)) | (low_limb >> right_shift);
  }
  return static_cast<__int128_t>(bits);
}

template <typename Float>
[[nodiscard]] auto float_bits(Float value)
{
  using bits = std::conditional_t<sizeof(Float) == 4, std::uint32_t, std::uint64_t>;
  return std::bit_cast<bits>(value);
}

}  // namespace

TEST_CASE("nvrtc_jit - CAST(DECIMAL AS DOUBLE or FLOAT) is the value nearest to the exact decimal",
          "[expression_evaluator][nvrtc_jit][decimal][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const dbl_t = logical_type::make(type_id::DOUBLE);
  auto const flt_t = logical_type::make(type_id::FLOAT);
  std::mt19937_64 rng{20261123};

  // Evaluates CAST(column AS DOUBLE) and CAST(column AS FLOAT) in one kernel.
  auto const evaluate =
    [&]<typename Rep>(
      std::vector<Rep> const& values, cudf::type_id carrier, int precision, int scale) {
      auto col = make_bulk_column<Rep>(cudf::data_type{carrier, -scale}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      auto const source = logical_type::make_decimal(precision, scale);
      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      exprs.push_back(make_cast(make_ref_typed(0, source), dbl_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, source), flt_t, false));
      std::array<sirius::ast::node const*, 2> const in = {exprs[0].get(), exprs[1].get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(exprs, mr, stream, nvrtc);
      auto const out = exec.evaluate(tv);
      return std::pair{copy_column_to_host<double>(out->view().column(0)),
                       copy_column_to_host<float>(out->view().column(1))};
    };

  SECTION("every scale of every carrier, at the declared precisions that select each code path")
  {
    // The payloads hold every bit length of the carrier, the bounds of the integers a FLOAT and a
    // DOUBLE hold exactly, multiples of 10^scale and their neighbors, and, for a random odd
    // integer m of 25 and of 54 bits, the integers at and next to m * 2^k * 10^scale: their
    // quotients lie at and next to the middle of two neighboring FLOATs or DOUBLEs, where a
    // conversion that rounds twice goes wrong.
    auto const payloads = [&]<typename Rep>(int scale, __int128_t bound, bool with_lowest) {
      int const bits         = static_cast<int>(sizeof(Rep)) * 8;
      __int128_t const pow10 = int128_pow10(scale);
      std::vector<__int128_t> magnitudes{0,
                                         1,
                                         5,
                                         pow10 - 1,
                                         pow10,
                                         pow10 + 1,
                                         (__int128_t{1} << 24) - 1,
                                         __int128_t{1} << 24,
                                         (__int128_t{1} << 24) + 1,
                                         (__int128_t{1} << 53) - 1,
                                         __int128_t{1} << 53,
                                         (__int128_t{1} << 53) + 1,
                                         47959521,
                                         455579121,
                                         bound};
      unsigned __int128 pow5 = 1;
      for (int i = 0; i < scale; ++i) {
        pow5 *= 5;
      }
      for (int i = 0; i < 256; ++i) {
        auto const wide = (static_cast<unsigned __int128>(rng()) << 64) | rng();
        magnitudes.push_back(static_cast<__int128_t>(wide >> (128 - 1 - (i % (bits - 1)))));
        for (int const significand_bits : {24, 53}) {
          std::uint64_t const odd =
            ((rng() >> (64 - significand_bits)) | (std::uint64_t{1} << (significand_bits - 1))) *
              2 +
            1;
          __int128_t const middle =
            product_of_bit_length(odd, pow5, 1 + static_cast<int>(rng() % (bits - 1)));
          magnitudes.insert(magnitudes.end(), {middle - 1, middle, middle + 1});
        }
      }
      std::vector<Rep> values;
      for (__int128_t const magnitude : magnitudes) {
        if (magnitude < 0 || magnitude > bound) { continue; }
        values.push_back(static_cast<Rep>(magnitude));
        if (magnitude != 0) { values.push_back(static_cast<Rep>(-magnitude)); }
      }
      if (with_lowest) { values.push_back(std::numeric_limits<Rep>::min()); }
      return values;
    };
    // `within_precision` keeps the payloads inside the declared precision, which the cast trusts
    // where that precision alone makes the integer exact in the destination type.
    auto const check = [&]<typename Rep>(
                         cudf::type_id carrier, int precision, bool within_precision) {
      for (int scale = 0; scale <= precision; ++scale) {
        CAPTURE(precision, scale);
        __int128_t const bound = within_precision
                                   ? int128_pow10(precision) - 1
                                   : static_cast<__int128_t>(std::numeric_limits<Rep>::max());
        auto const values      = payloads.template operator()<Rep>(scale, bound, !within_precision);
        auto const [doubles, floats] =
          evaluate.template operator()<Rep>(values, carrier, precision, scale);
        std::size_t wrong = 0;
        for (std::size_t row = 0; row < values.size(); ++row) {
          Rep const v                 = values[row];
          auto const text             = decimal_text(v, scale);
          double const nearest_double = nearest_float<double>(text);
          float const nearest_single  = nearest_float<float>(text);
          // A scale of 0 converts the integer directly: DuckDB rounds a 128-bit integer twice
          // there, which the kernel does not reproduce. DuckDB cannot negate the lowest 128-bit
          // value either, which no DECIMAL holds, so the nearest value is expected for it.
          double expected_double = nearest_double;
          float expected_float   = nearest_single;
          if (scale == 0) {
            expected_double = static_cast<double>(v);
            expected_float  = static_cast<float>(v);
          } else if (sizeof(Rep) != 16 || v != std::numeric_limits<Rep>::min()) {
            expected_double = duckdb_oracle::decimal_to_float<double>(v, precision, scale);
            expected_float  = duckdb_oracle::decimal_to_float<float>(v, precision, scale);
          }
          // Every expected value, DuckDB's included, is the correctly rounded one.
          if (float_bits(expected_double) != float_bits(nearest_double) ||
              float_bits(expected_float) != float_bits(nearest_single)) {
            FAIL("the expected cast of " << text << " is not the nearest value");
          }
          if (float_bits(doubles[row]) != float_bits(expected_double) ||
              float_bits(floats[row]) != float_bits(expected_float)) {
            if (++wrong <= 5) {
              UNSCOPED_INFO(text << ": DOUBLE " << doubles[row] << " expected " << expected_double
                                 << ", FLOAT " << floats[row] << " expected " << expected_float);
            }
          }
        }
        CHECK(wrong == 0);
      }
    };
    // The precision of the carrier: nothing about the integer is known in advance.
    check.template operator()<std::int32_t>(cudf::type_id::DECIMAL32, 9, false);
    check.template operator()<std::int64_t>(cudf::type_id::DECIMAL64, 18, false);
    check.template operator()<__int128_t>(cudf::type_id::DECIMAL128, 38, false);
    // 7 and 15 digits are exact in a FLOAT and in a DOUBLE.
    check.template operator()<std::int32_t>(cudf::type_id::DECIMAL32, 7, true);
    check.template operator()<std::int64_t>(cudf::type_id::DECIMAL64, 15, true);
  }

  SECTION("values that a conversion followed by a division gets wrong")
  {
    {
      // 479595.21 and -4555791.21 as DECIMAL(9,2): the integers are not exact in a FLOAT.
      auto const [doubles, floats] = evaluate.template operator()<std::int32_t>(
        {47959521, -455579121}, cudf::type_id::DECIMAL32, 9, 2);
      CHECK(floats == std::vector<float>{479595.21875F, -4555791.0F});
      CHECK(doubles == std::vector<double>{479595.21, -4555791.21});
    }
    {
      // 10^-38 is a subnormal FLOAT.
      auto const [doubles, floats] =
        evaluate.template operator()<__int128_t>({1, -1}, cudf::type_id::DECIMAL128, 38, 38);
      CHECK(floats == std::vector<float>{1e-38F, -1e-38F});
      CHECK(doubles == std::vector<double>{1e-38, -1e-38});
    }
    {
      // 2 as DECIMAL(38,30): 10^30 is not exact in a DOUBLE.
      auto const [doubles, floats] = evaluate.template operator()<__int128_t>(
        {2 * int128_pow10(30), 7 * int128_pow10(30)}, cudf::type_id::DECIMAL128, 38, 30);
      CHECK(doubles == std::vector<double>{2.0, 7.0});
      CHECK(floats == std::vector<float>{2.0F, 7.0F});
    }
  }
}

TEST_CASE(
  "nvrtc_jit - CAST(FLOAT or DOUBLE AS DECIMAL) rounds half away from zero and checks the "
  "rounded value like DuckDB",
  "[expression_evaluator][nvrtc_jit][decimal][cast][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  struct decimal_type {
    int precision;
    int scale;
  };
  auto const download = [](cudf::column_view const& column) {
    auto const as = [&]<typename T>() {
      auto const host = copy_column_to_host<T>(column);
      return std::vector<__int128_t>(host.begin(), host.end());
    };
    switch (cudf::size_of(column.type())) {
      case 4: return as.template operator()<std::int32_t>();
      case 8: return as.template operator()<std::int64_t>();
      default: return as.template operator()<__int128_t>();
    }
  };
  // Evaluates TRY_CAST(column AS target) for every target in one kernel and requires DuckDB's
  // value or NULL in every row.
  auto const check = [&]<typename Float>(std::vector<Float> const& values,
                                         std::vector<decimal_type> const& targets) {
    auto const source_id = sizeof(Float) == 4 ? cudf::type_id::FLOAT32 : cudf::type_id::FLOAT64;
    auto const source = logical_type::make(sizeof(Float) == 4 ? type_id::FLOAT : type_id::DOUBLE);
    auto col          = make_bulk_column<Float>(cudf::data_type{source_id}, values, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& target : targets) {
      exprs.push_back(make_cast(make_ref_typed(0, source),
                                logical_type::make_decimal(target.precision, target.scale),
                                /*try_cast=*/true));
    }
    exp_executor exec(exprs, mr, stream, nvrtc);
    auto const out = exec.evaluate(tv);
    for (std::size_t index = 0; index < targets.size(); ++index) {
      auto const [precision, scale] = targets[index];
      CAPTURE(precision, scale);
      auto const column = out->view().column(static_cast<cudf::size_type>(index));
      auto const valids = copy_valids_to_host(column);
      auto const result = download(column);
      std::size_t wrong = 0;
      for (std::size_t row = 0; row < values.size(); ++row) {
        auto const expected = duckdb_oracle::float_to_decimal(values[row], precision, scale);
        if (valids[row] != expected.has_value() || (expected && result[row] != *expected)) {
          if (++wrong <= 5) {
            UNSCOPED_INFO("row " << row << " (" << values[row] << "): valid " << valids[row]
                                 << ", DuckDB valid " << expected.has_value());
          }
        }
      }
      CHECK(wrong == 0);
    }
  };

  SECTION("ties and fractions")
  {
    std::vector<double> const values{
      0.5, 1.5, 2.5, 2.7, -1.5, -2.7, 3.5, -0.5, 0.49999999999999994};
    check(values, {{9, 0}});
    // DuckDB: SELECT CAST(x AS DECIMAL(9,0)) -> 1, 2, 3, 3, -2, -3, 4, -1, 0
    auto col =
      make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, values, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    auto const expr = make_cast(make_ref_typed(0, logical_type::make(type_id::DOUBLE)),
                                logical_type::make_decimal(9, 0),
                                false);
    exp_executor exec(*expr, mr, stream, nvrtc);
    auto const out = exec.evaluate(tv);
    CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
          std::vector<std::int32_t>{1, 2, 3, 3, -2, -3, 4, -1, 0});

    // 99.995 as a FLOAT is 99.99500274658203, which rounds up at scale 2.
    check(std::vector<float>{99.995F, -99.995F, 0.5F, 1.5F, 2.5F, 16777216.0F}, {{9, 2}, {18, 0}});
  }

  SECTION("random values, at scales on both sides of the last exact power of ten")
  {
    std::mt19937_64 rng{20261124};
    std::vector<double> doubles{-1003.0090270812437, 0.0, -0.0};
    std::vector<float> floats{0.0F, -0.0F};
    for (int i = 0; i < 4096; ++i) {
      // A few decimals around a magnitude up to 10^12, and a neighbor of a rounding tie.
      double const value =
        static_cast<double>(static_cast<std::int64_t>(rng()) >> (12 + i % 40)) / 1000.0;
      doubles.push_back(value);
      doubles.push_back(
        std::nextafter(std::round(value) + 0.5, (i & 1) != 0 ? HUGE_VAL : -HUGE_VAL));
      floats.push_back(static_cast<float>(value));
    }
    check(doubles, {{18, 2}, {38, 2}, {38, 22}, {38, 23}, {38, 24}, {38, 25}, {38, 30}});
    check(floats, {{18, 2}, {38, 22}, {38, 25}, {38, 30}});
  }

  SECTION("the multiplier of every scale is the double DuckDB multiplies by")
  {
    // 1.0 at scale s converts to the integer value of the double 10^s, which only the double
    // nearest to 10^s gives; a multiplier one ulp off shows in the last digits.
    std::vector<decimal_type> targets;
    for (int scale = 0; scale <= 37; ++scale) {
      targets.push_back({38, scale});
    }
    check(std::vector<double>{1.0, -1.0, 3.0, 0.1}, targets);
    check(std::vector<double>{0.5, -0.5, 0.25, 0.1}, {{38, 38}});
    // The same fingerprint against the literal itself.
    auto col = make_bulk_column<double>(
      cudf::data_type{cudf::type_id::FLOAT64}, std::vector<double>{1.0}, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    for (int const scale : {23, 25, 26, 27, 30, 31, 32, 36, 37}) {
      CAPTURE(scale);
      auto const expr = make_cast(make_ref_typed(0, logical_type::make(type_id::DOUBLE)),
                                  logical_type::make_decimal(38, scale),
                                  false);
      exp_executor exec(*expr, mr, stream, nvrtc);
      auto const out = exec.evaluate(tv);
      CHECK(copy_column_to_host<__int128_t>(out->view().column(0))[0] ==
            static_cast<__int128_t>(nearest_float<double>("1e" + std::to_string(scale))));
    }
  }

  SECTION("the limit of every precision is the double DuckDB compares with")
  {
    // For each precision p, 10^p fails and the largest double below it converts. Where a double
    // of that size still has a fraction, 10^p - 0.5 rounds up to 10^p and fails too, and the
    // double below it converts.
    std::vector<double> values{std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               999999999.5,
                               999999999.4999999,
                               -999999999.5,
                               9.99999999999999789e37};
    std::vector<decimal_type> targets;
    for (int precision = 5; precision <= 38; ++precision) {
      targets.push_back({precision, 0});
      double const limit = nearest_float<double>("1e" + std::to_string(precision));
      for (double const v : {limit, std::nextafter(limit, 0.0), std::nextafter(limit, HUGE_VAL)}) {
        values.push_back(v);
        values.push_back(-v);
      }
      if (precision <= 15) {
        values.push_back(limit - 0.5);
        values.push_back(std::nextafter(limit - 0.5, 0.0));
        values.push_back(0.5 - limit);
      }
    }
    check(values, targets);

    // TRY_CAST(999999999.5 AS DECIMAL(9,0)) is NULL in DuckDB: the rounded value has ten digits.
    CHECK_FALSE(duckdb_oracle::float_to_decimal(999999999.5, 9, 0).has_value());
    auto col = make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64},
                                        std::vector<double>{1.0, 999999999.5},
                                        {},
                                        stream,
                                        mr);
    cudf::table_view const tv{{col->view()}};
    auto const strict = make_cast(make_ref_typed(0, logical_type::make(type_id::DOUBLE)),
                                  logical_type::make_decimal(9, 0),
                                  false);
    exp_executor exec(*strict, mr, stream, nvrtc);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
  }
}

TEST_CASE("nvrtc_jit - HUGEINT casts are integer casts like DuckDB's",
          "[expression_evaluator][nvrtc_jit][hugeint][cast][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc     = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const hugeint_t = logical_type::make(type_id::HUGEINT);
  cudf::data_type const hugeint_column{cudf::type_id::DECIMAL128, 0};
  __int128_t const two_pow_126 = __int128_t{1} << 126;
  __int128_t const hugeint_max = (two_pow_126 - 1) * 2 + 1;
  // Evaluates @p expr on the GPU as one kernel.
  auto const evaluate = [&](ast_node const& expr, cudf::table_view const& tv) {
    std::array<sirius::ast::node const*, 1> const in = {&expr};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(expr, mr, stream, nvrtc);
    return exec.evaluate(tv);
  };

  SECTION("FLOAT and DOUBLE round to nearest even and fit strictly inside +/- 2^127")
  {
    double const two_pow_127 = std::ldexp(1.0, 127);
    std::vector<double> const doubles{0.5,
                                      1.5,
                                      2.5,
                                      2.7,
                                      3.5,
                                      -1.5,
                                      -2.7,
                                      1e38,
                                      1.0000000000000002e38,
                                      1.5e38,
                                      -1.5e38,
                                      1.7e38,
                                      -1.7e38,
                                      std::nextafter(two_pow_127, 0.0),
                                      -std::nextafter(two_pow_127, 0.0),
                                      two_pow_127,
                                      -two_pow_127,
                                      1.8e38,
                                      -1.8e38,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity()};
    auto const check = [&]<typename Float>(std::vector<Float> const& values) {
      auto const source_id = sizeof(Float) == 4 ? cudf::type_id::FLOAT32 : cudf::type_id::FLOAT64;
      auto const source = logical_type::make(sizeof(Float) == 4 ? type_id::FLOAT : type_id::DOUBLE);
      auto col = make_bulk_column<Float>(cudf::data_type{source_id}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      auto const out =
        evaluate(*make_cast(make_ref_typed(0, source), hugeint_t, /*try_cast=*/true), tv);
      REQUIRE(out->view().column(0).type() == hugeint_column);
      auto const valids = copy_valids_to_host(out->view().column(0));
      auto const result = copy_column_to_host<__int128_t>(out->view().column(0));
      for (std::size_t row = 0; row < values.size(); ++row) {
        CAPTURE(row, values[row]);
        auto const expected = duckdb_oracle::float_to_hugeint(values[row]);
        CHECK(valids[row] == expected.has_value());
        if (valids[row] && expected) { CHECK(result[row] == *expected); }
      }
      return std::pair{valids, result};
    };
    auto const [valids, result] = check(doubles);
    // DuckDB: 0, 2, 2, 3, 4, -2, -3, then values of 39 digits, then NULL from +/- 2^127 on.
    CHECK(std::vector<__int128_t>(result.begin(), result.begin() + 7) ==
          std::vector<__int128_t>{0, 2, 2, 3, 4, -2, -3});
    CHECK(std::vector<bool>(valids.begin() + 7, valids.end()) == std::vector<bool>{true,
                                                                                   true,
                                                                                   true,
                                                                                   true,
                                                                                   true,
                                                                                   true,
                                                                                   true,
                                                                                   true,
                                                                                   false,
                                                                                   false,
                                                                                   false,
                                                                                   false,
                                                                                   false,
                                                                                   false,
                                                                                   false});
    CHECK(result[9] == static_cast<__int128_t>(1.5e38));

    std::vector<float> floats;
    for (double const v : doubles) {
      floats.push_back(static_cast<float>(v));
    }
    floats.push_back(std::nextafter(std::ldexp(1.0F, 127), 0.0F));
    check(floats);

    // A strict cast raises for a value outside the range and for nothing else.
    auto const strict_cast = [&](std::vector<double> const& values) {
      auto col =
        make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      return evaluate(
        *make_cast(make_ref_typed(0, logical_type::make(type_id::DOUBLE)), hugeint_t, false), tv);
    };
    CHECK(
      copy_column_to_host<__int128_t>(strict_cast({1.7e38, -1.7e38})->view().column(0)) ==
      std::vector<__int128_t>{static_cast<__int128_t>(1.7e38), static_cast<__int128_t>(-1.7e38)});
    REQUIRE_THROWS_AS(strict_cast({1.0, 1.8e38}), sirius::invalid_input_exception);
  }

  SECTION("every other cast to and from HUGEINT")
  {
    auto const decimal_column = [](int precision, int scale) {
      auto const id = precision <= 9    ? cudf::type_id::DECIMAL32
                      : precision <= 18 ? cudf::type_id::DECIMAL64
                                        : cudf::type_id::DECIMAL128;
      return cudf::data_type{id, -scale};
    };
    // TRY_CAST of a HUGEINT column to @p target.
    auto const from_hugeint = [&](std::vector<__int128_t> const& values,
                                  logical_type const& target) {
      auto col = make_bulk_column<__int128_t>(hugeint_column, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      return evaluate(*make_cast(make_ref_typed(0, hugeint_t), target, /*try_cast=*/true), tv);
    };
    // TRY_CAST of @p values, a column of @p source, to HUGEINT.
    auto const to_hugeint = [&]<typename T>(std::vector<T> const& values,
                                            logical_type const& source,
                                            cudf::data_type column) {
      auto col = make_bulk_column<T>(column, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      auto const out =
        evaluate(*make_cast(make_ref_typed(0, source), hugeint_t, /*try_cast=*/true), tv);
      REQUIRE(out->view().column(0).type() == hugeint_column);
      CHECK(out->view().column(0).null_count() == 0);
      return copy_column_to_host<__int128_t>(out->view().column(0));
    };

    // A DECIMAL rounds half away from zero; a DECIMAL(38,0) keeps all of its 38 digits.
    CHECK(to_hugeint(std::vector<std::int64_t>{150, -150, 149, -149, 0},
                     logical_type::make_decimal(18, 2),
                     decimal_column(18, 2)) == std::vector<__int128_t>{2, -2, 1, -1, 0});
    CHECK(to_hugeint(std::vector<__int128_t>{int128_pow10(38) - 1, 1 - int128_pow10(38)},
                     logical_type::make_decimal(38, 0),
                     decimal_column(38, 0)) ==
          std::vector<__int128_t>{int128_pow10(38) - 1, 1 - int128_pow10(38)});
    // An integer and a BOOLEAN widen.
    CHECK(to_hugeint(std::vector<std::int64_t>{std::numeric_limits<std::int64_t>::min(), -1, 7},
                     logical_type::make(type_id::BIGINT),
                     cudf::data_type{cudf::type_id::INT64}) ==
          std::vector<__int128_t>{std::numeric_limits<std::int64_t>::min(), -1, 7});
    CHECK(to_hugeint(std::vector<std::uint64_t>{std::numeric_limits<std::uint64_t>::max()},
                     logical_type::make(type_id::UBIGINT),
                     cudf::data_type{cudf::type_id::UINT64}) ==
          std::vector<__int128_t>{std::numeric_limits<std::uint64_t>::max()});
    CHECK(to_hugeint(std::vector<std::uint8_t>{1, 0},
                     logical_type::make(type_id::BOOLEAN),
                     cudf::data_type{cudf::type_id::BOOL8}) == std::vector<__int128_t>{1, 0});

    // HUGEINT -> BIGINT fails outside 64 bits.
    __int128_t const two_pow_63 = __int128_t{1} << 63;
    {
      auto const out =
        from_hugeint({two_pow_63 - 1, two_pow_63, -two_pow_63, -two_pow_63 - 1, hugeint_max},
                     logical_type::make(type_id::BIGINT));
      CHECK(copy_valids_to_host(out->view().column(0)) ==
            std::vector<bool>{true, false, true, false, false});
      auto const values = copy_column_to_host<std::int64_t>(out->view().column(0));
      CHECK(values[0] == std::numeric_limits<std::int64_t>::max());
      CHECK(values[2] == std::numeric_limits<std::int64_t>::min());
    }
    // HUGEINT -> DECIMAL fails from 10^(precision - scale) on.
    {
      auto const out = from_hugeint(
        {int128_pow10(38) - 1, int128_pow10(38), -int128_pow10(38), 1 - int128_pow10(38)},
        logical_type::make_decimal(38, 0));
      CHECK(copy_valids_to_host(out->view().column(0)) ==
            std::vector<bool>{true, false, false, true});
      auto const values = copy_column_to_host<__int128_t>(out->view().column(0));
      CHECK(values[0] == int128_pow10(38) - 1);
      CHECK(values[3] == 1 - int128_pow10(38));
    }
    {
      auto const out = from_hugeint({int128_pow10(16) - 1, int128_pow10(16), -7},
                                    logical_type::make_decimal(18, 2));
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, false, true});
      auto const values = copy_column_to_host<std::int64_t>(out->view().column(0));
      CHECK(values[0] == 999'999'999'999'999'900);
      CHECK(values[2] == -700);
    }
    // HUGEINT -> DOUBLE, FLOAT and BOOLEAN cannot fail.
    {
      std::vector<__int128_t> const values{
        0, 5, -two_pow_126, hugeint_max, (__int128_t{1} << 100) + 1};
      auto const doubles = from_hugeint(values, logical_type::make(type_id::DOUBLE));
      auto const floats  = from_hugeint(values, logical_type::make(type_id::FLOAT));
      auto const bools   = from_hugeint(values, logical_type::make(type_id::BOOLEAN));
      CHECK(copy_column_to_host<double>(doubles->view().column(0)) ==
            std::vector<double>{
              0.0, 5.0, -std::ldexp(1.0, 126), std::ldexp(1.0, 127), std::ldexp(1.0, 100)});
      CHECK(copy_column_to_host<float>(floats->view().column(0)) ==
            std::vector<float>{
              0.0F, 5.0F, -std::ldexp(1.0F, 126), std::ldexp(1.0F, 127), std::ldexp(1.0F, 100)});
      CHECK(copy_column_to_host<std::uint8_t>(bools->view().column(0)) ==
            std::vector<std::uint8_t>{0, 1, 1, 1, 1});
    }
  }
}

TEST_CASE("nvrtc_jit - a timestamp cast to seconds or milliseconds fails where DuckDB's does",
          "[expression_evaluator][nvrtc_jit][cast][timestamp_bounds][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc  = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const ts_max = std::numeric_limits<std::int64_t>::max();
  auto const ts_min = std::numeric_limits<std::int64_t>::min();
  // The last microseconds of DuckDB's timestamp range (294247-01-10 04:00:54.775806 is the last
  // one), the first ones, both infinities, and ordinary ties on both sides of the epoch.
  std::vector<std::int64_t> const ticks{ts_max - 1,
                                        ts_max - 1 - 307,
                                        ts_max - 1 - 306,
                                        9223372036854500000,
                                        9223372036854499999,
                                        ts_min,
                                        ts_min + 1,
                                        ts_min + 2,
                                        ts_min + 808,
                                        ts_min + 809,
                                        -9223372036854500000,
                                        -9223372036854500001,
                                        ts_max,
                                        -ts_max,
                                        1500,
                                        -1500,
                                        500,
                                        -500,
                                        499,
                                        -499,
                                        1'500'000,
                                        -1'500'000,
                                        499'999,
                                        0};
  struct conversion {
    cudf::type_id source_column;
    type_id source;
    type_id target;
    std::optional<std::int64_t> (*duckdb)(std::int64_t);
    bool can_fail;
  };
  using duckdb::timestamp_ms_t;
  using duckdb::timestamp_ns_t;
  using duckdb::timestamp_sec_t;
  using duckdb::timestamp_t;
  std::vector<conversion> const conversions{
    {cudf::type_id::TIMESTAMP_MICROSECONDS,
     type_id::TIMESTAMP,
     type_id::TIMESTAMP_SEC,
     &duckdb_oracle::timestamp<timestamp_t, timestamp_sec_t>,
     true},
    {cudf::type_id::TIMESTAMP_MICROSECONDS,
     type_id::TIMESTAMP,
     type_id::TIMESTAMP_MS,
     &duckdb_oracle::timestamp<timestamp_t, timestamp_ms_t>,
     true},
    {cudf::type_id::TIMESTAMP_MILLISECONDS,
     type_id::TIMESTAMP_MS,
     type_id::TIMESTAMP_SEC,
     &duckdb_oracle::timestamp<timestamp_ms_t, timestamp_sec_t>,
     true},
    {cudf::type_id::TIMESTAMP_NANOSECONDS,
     type_id::TIMESTAMP_NS,
     type_id::TIMESTAMP_MS,
     &duckdb_oracle::timestamp<timestamp_ns_t, timestamp_ms_t>,
     false},
    {cudf::type_id::TIMESTAMP_NANOSECONDS,
     type_id::TIMESTAMP_NS,
     type_id::TIMESTAMP,
     &duckdb_oracle::timestamp<timestamp_ns_t, timestamp_t>,
     false}};

  for (std::size_t index = 0; index < conversions.size(); ++index) {
    auto const& [source_column, source, target, duckdb_cast, can_fail] = conversions[index];
    CAPTURE(index);
    auto col =
      make_bulk_column<std::int64_t>(cudf::data_type{source_column}, ticks, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    auto const cast = [&](bool try_cast) {
      return make_cast(
        make_ref_typed(0, logical_type::make(source)), logical_type::make(target), try_cast);
    };

    // TRY_CAST is NULL exactly where DuckDB's cast fails.
    auto const try_expr = cast(true);
    exp_executor try_exec(*try_expr, mr, stream, nvrtc);
    auto const out    = try_exec.evaluate(tv);
    auto const valids = copy_valids_to_host(out->view().column(0));
    auto const values = copy_column_to_host<std::int64_t>(out->view().column(0));
    bool any_failure  = false;
    for (std::size_t row = 0; row < ticks.size(); ++row) {
      CAPTURE(row, ticks[row]);
      auto const expected = duckdb_cast(ticks[row]);
      any_failure         = any_failure || !expected.has_value();
      CHECK(valids[row] == expected.has_value());
      if (valids[row] && expected) { CHECK(values[row] == *expected); }
    }
    CHECK(any_failure == can_fail);

    // CAST raises where a row fails.
    auto const strict_expr = cast(false);
    exp_executor strict_exec(*strict_expr, mr, stream, nvrtc);
    if (any_failure) {
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);
    } else {
      auto const strict_out = strict_exec.evaluate(tv);
      CHECK(copy_column_to_host<std::int64_t>(strict_out->view().column(0)) == values);
    }
  }
}

TEST_CASE("nvrtc_jit - dividing by a literal power of ten equals the hardware division bit for bit",
          "[expression_evaluator][nvrtc_jit][decimal][round]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc   = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const dbl_t   = logical_type::make(type_id::DOUBLE);
  auto const bits_of = [](std::vector<double> const& values) {
    std::vector<std::uint64_t> bits;
    bits.reserve(values.size());
    for (double const v : values) {
      bits.push_back(v != v ? ~std::uint64_t{0} : std::bit_cast<std::uint64_t>(v));
    }
    return bits;
  };
  std::mt19937_64 rng{20261117};

  SECTION("round(x, n) for every kind of precision")
  {
    // DuckDB's RoundOperatorPrecision.
    auto const duckdb_round = [](double x, std::int32_t precision) {
      if (precision < 0) {
        double const modifier = std::pow(10.0, -static_cast<double>(precision));
        if (std::isinf(modifier)) { return std::isfinite(x) ? 0.0 : x; }
        double const rounded = std::round(x / modifier) * modifier;
        return std::isfinite(rounded) ? rounded : x;
      }
      double const modifier = std::pow(10.0, static_cast<double>(precision));
      double const rounded  = std::round(x * modifier) / modifier;
      return std::isfinite(rounded) ? rounded : x;
    };
    // 22 is the last precision whose modifier a double holds exactly; 308 is the last finite one,
    // at which the quotient of a small integer is subnormal; 400 has an infinite modifier.
    for (std::int32_t const precision :
         {0, 1, 2, 3, 7, 15, 16, 21, 22, 23, 24, 38, 300, 308, 400, -1, -2, -22, -308, -400}) {
      CAPTURE(precision);
      double const modifier = std::pow(10.0, std::abs(static_cast<double>(precision)));
      std::vector<double> values{0.0,
                                 -0.0,
                                 0.004,
                                 -0.004,
                                 0.005,
                                 -0.005,
                                 1.0,
                                 -1.0,
                                 2.5,
                                 -2.5,
                                 1e15,
                                 1e22,
                                 1e300,
                                 -1e300,
                                 std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::min(),
                                 std::numeric_limits<double>::denorm_min(),
                                 std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()};
      for (int i = 0; i < 4096; ++i) {
        // Any bit pattern, a value with few decimals, a neighbor of a rounding tie, and a small
        // multiple of the modifier's reciprocal.
        values.push_back(std::bit_cast<double>(rng()));
        values.push_back(static_cast<double>(static_cast<std::int32_t>(rng())) / 1000.0);
        double const tie =
          (static_cast<double>(static_cast<std::int64_t>(rng()) >> 24) + 0.5) / modifier;
        values.push_back(std::nextafter(tie, (i & 1) != 0 ? HUGE_VAL : -HUGE_VAL));
        values.push_back(static_cast<double>(i - 2048) / modifier);
      }
      auto col =
        make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, dbl_t));
      args.push_back(make_int_const(precision));
      auto const expr = make_func(sirius::function_id::round, std::move(args), dbl_t);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, nvrtc);
      auto const out = exec.evaluate(tv);
      std::vector<double> expected;
      expected.reserve(values.size());
      for (double const v : values) {
        expected.push_back(duckdb_round(v, precision));
      }
      CHECK(bits_of(copy_column_to_host<double>(out->view().column(0))) == bits_of(expected));
    }
  }
}

TEST_CASE("nvrtc_jit - a multiplication and an addition of its product are fused only on request",
          "[expression_evaluator][nvrtc_jit][floating_point]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // How many rows of one result hold what the two separately rounded operations return, what only
  // one fused multiply-add returns, and anything else.
  struct tally {
    std::size_t separate{0};
    std::size_t fused{0};
    std::size_t neither{0};
  };
  using tallies = std::map<std::string, tally>;

  // Evaluates every expression over new columns a, b and c, where each product a * b needs more
  // bits than the type holds and c is its rounded value. The differences of the product and c
  // cancel to exactly 0 where a fused multiply-add, which rounds once, returns the rounding error
  // of the product, which is never 0. The sum of the product and a is c + a where the fused one
  // may return a neighbor of it: the last bit is all the two can differ in when nothing cancels.
  auto const evaluate = [&]<typename T>(
                          cudf::type_id id, type_id sql_id, bool nullable, bool fuse) -> tallies {
    CAPTURE(sql_id, nullable, fuse);
    sirius::expression_query_policy const policy{.strategy = exp_strategy_enum::NVRTC_JIT,
                                                 .nvrtc_jit_fuse_multiply_add = fuse};
    int const digits = std::numeric_limits<T>::digits;
    std::mt19937_64 rng{20261118};
    std::vector<T> a, b, c;
    std::vector<bool> valids[3];
    for (int i = 0; i < 4096; ++i) {
      auto const significand = [&] {
        return static_cast<T>(
          1.0 + std::ldexp(static_cast<double>((rng() >> (65 - digits)) | 1U), 1 - digits));
      };
      a.push_back(significand());
      b.push_back(significand());
      c.push_back(a.back() * b.back());
      if (nullable) {
        valids[0].push_back(i % 7 != 0);
        valids[1].push_back(i % 11 != 0);
        valids[2].push_back(i % 13 != 0);
      }
    }
    auto const is_valid = [&](std::size_t i) {
      return !nullable || (valids[0][i] && valids[1][i] && valids[2][i]);
    };
    cudf::data_type const type{id};
    auto const col_a = make_bulk_column<T>(type, a, valids[0], stream, mr);
    auto const col_b = make_bulk_column<T>(type, b, valids[1], stream, mr);
    auto const col_c = make_bulk_column<T>(type, c, valids[2], stream, mr);
    cudf::table_view const tv{{col_a->view(), col_b->view(), col_c->view()}};
    auto const sql_type = logical_type::make(sql_id);
    auto const call     = [&](sirius::function_id fid, auto... operands) {
      std::vector<std::unique_ptr<ast_node>> args;
      (args.push_back(std::move(operands)), ...);
      return make_func(fid, std::move(args), sql_type);
    };
    auto const ref     = [&](int column) { return make_ref_typed(column, sql_type); };
    auto const product = [&] { return call(sirius::function_id::mul, ref(0), ref(1)); };
    auto const project = [&](std::unique_ptr<ast_node> const& expr) {
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, policy);
      auto values = copy_column_to_host<T>(exec.evaluate(tv)->view().column(0));
      REQUIRE(values.size() == a.size());
      return values;
    };

    tallies result;
    // Each has the value `sign * (a * b - c)`.
    std::vector<std::tuple<std::string, T, std::unique_ptr<ast_node>>> differences;
    differences.emplace_back("a * b - c", T{1}, call(sirius::function_id::sub, product(), ref(2)));
    differences.emplace_back("c - a * b", T{-1}, call(sirius::function_id::sub, ref(2), product()));
    differences.emplace_back(
      "a * b + -c",
      T{1},
      call(sirius::function_id::add, product(), call(sirius::function_id::negate, ref(2))));
    for (auto const& [name, sign, expr] : differences) {
      auto const values = project(expr);
      auto& counts      = result[name];
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!is_valid(i)) { continue; }
        if (values[i] == T{0}) {
          ++counts.separate;
        } else if (values[i] == sign * std::fma(a[i], b[i], -c[i])) {
          ++counts.fused;
        } else {
          ++counts.neither;
        }
      }
    }
    {
      auto const values = project(call(sirius::function_id::add, product(), ref(0)));
      auto& counts      = result["a * b + a"];
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!is_valid(i)) { continue; }
        T const separate    = c[i] + a[i];
        bool const neighbor = values[i] == std::nextafter(separate, T{0}) ||
                              values[i] == std::nextafter(separate, std::numeric_limits<T>::max());
        if (values[i] == separate) {
          ++counts.separate;
        } else if (neighbor && values[i] == std::fma(a[i], b[i], a[i])) {
          ++counts.fused;
        } else {
          ++counts.neither;
        }
      }
    }
    {
      auto const predicate =
        make_cmp(sirius::comparison_type::not_equal,
                 call(sirius::function_id::sub, product(), ref(2)),
                 std::make_unique<ast_node>(sirius::ast::constant{sirius::value{T{0}}, sql_type}));
      auto const plan = sirius::nvrtc::plan_filter_sink(*predicate, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*predicate, mr, stream, policy);
      auto const kept        = static_cast<std::size_t>(exec.select(tv)->num_rows());
      std::size_t valid_rows = 0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        valid_rows += is_valid(i) ? 1 : 0;
      }
      REQUIRE(kept <= valid_rows);
      result["WHERE a * b - c <> 0"] = {.separate = valid_rows - kept, .fused = kept};
    }
    return result;
  };
  auto const for_each_input = [&](bool fuse, auto const& check) {
    for (bool const nullable : {false, true}) {
      check(evaluate.template operator()<double>(
        cudf::type_id::FLOAT64, type_id::DOUBLE, nullable, fuse));
      check(evaluate.template operator()<float>(
        cudf::type_id::FLOAT32, type_id::FLOAT, nullable, fuse));
    }
  };

  SECTION("by default every result is that of the separately rounded operations")
  {
    for_each_input(/*fuse=*/false, [](tallies const& result) {
      for (auto const& [name, counts] : result) {
        CAPTURE(name);
        CHECK(counts.separate > 0);
        CHECK(counts.fused == 0);
        CHECK(counts.neither == 0);
      }
    });
  }

  SECTION(
    "with nvrtc_jit_fuse_multiply_add a result is the fused one or the separately rounded one")
  {
    // Which operations the compiler fuses is its choice, so only the results it may return are
    // fixed. That the NVRTC of the pinned CUDA toolkit fuses in a projection and in the filter is
    // the evidence that the option reached both kernels. Another NVRTC version or target
    // architecture may fuse neither of these expressions without any defect in Sirius; the two
    // checks below then need other expressions.
    for_each_input(/*fuse=*/true, [](tallies const& result) {
      std::size_t fused_projections = 0;
      for (auto const& [name, counts] : result) {
        CAPTURE(name);
        CHECK(counts.neither == 0);
        if (!name.starts_with("WHERE")) { fused_projections += counts.fused; }
      }
      CHECK(fused_projections > 0);
      CHECK(result.at("WHERE a * b - c <> 0").fused > 0);
    });
  }

  SECTION("a kernel compiled one way never serves an evaluation that asks for the other")
  {
    // The generated source is the same both ways, so only the compile option tells the kernels
    // apart: in the evaluator's table of resolved kernels, in the in-memory kernel cache, and,
    // after clear() has emptied both, in the disk cache when the process has one.
    auto const check = [&](bool fuse) {
      CAPTURE(fuse);
      auto const result =
        evaluate.template operator()<double>(cudf::type_id::FLOAT64, type_id::DOUBLE, false, fuse);
      for (auto const* name : {"a * b - c", "WHERE a * b - c <> 0"}) {
        CAPTURE(name);
        auto const& counts = result.at(name);
        CHECK(counts.neither == 0);
        CHECK((fuse ? counts.separate : counts.fused) == 0);
      }
    };
    for (bool const fuse : {false, true, false, true}) {
      check(fuse);
    }
    codegen::jit::KernelCache::instance().clear();
    for (bool const fuse : {true, false, true}) {
      check(fuse);
    }
  }
}

TEST_CASE("nvrtc_jit - decimal division computes the extra output-scale digits exactly",
          "[expression_evaluator][nvrtc_jit][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dec18_2              = logical_type::make_decimal(18, 2);
  auto const dec18_4              = logical_type::make_decimal(18, 4);
  std::vector<std::int64_t> vals  = {100, 200, -100, 123};      // 1.00, 2.00, -1.00, 1.23
  std::vector<std::int64_t> vals4 = {12345, -12345, 99999, 5};  // 1.2345, -1.2345, 9.9999, 0.0005
  auto col2                       = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -2}, vals, {}, stream, mr);
  auto col4 = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -4}, vals4, {}, stream, mr);
  cudf::table_view tv{{col2->view(), col4->view()}};

  auto make_div = [&](std::unique_ptr<ast_node> l, std::unique_ptr<ast_node> r, logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(sirius::function_id::div, std::move(args), ret);
  };
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  // scale 2 / scale 2 -> scale 4: the two extra digits are computed, not zero-filled.
  exprs.push_back(make_div(make_ref_typed(0, dec18_2), make_dec64_const(300, 18, 2), dec18_4));
  // scale 2 / scale 0 -> scale 4.
  exprs.push_back(make_div(make_ref_typed(0, dec18_2), make_dec64_const(2, 18, 0), dec18_4));
  // scale 4 / scale 1 -> scale 2: the natural quotient (scale 3) is divided down (truncation).
  exprs.push_back(make_div(make_ref_typed(1, dec18_4), make_dec64_const(10, 18, 1), dec18_2));

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto out = jit_exec.evaluate(tv);
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(0)) ==
        std::vector<std::int64_t>{3333, 6666, -3333, 4100});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(1)) ==
        std::vector<std::int64_t>{5000, 10000, -5000, 6150});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(2)) ==
        std::vector<std::int64_t>{123, -123, 999, 0});
}

TEST_CASE("DATE arithmetic restores narrow inputs before checked execution",
          "[expression_evaluator][compressed_materialization][date_arithmetic]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const strategy   = GENERATE(exp_strategy_enum::MATERIALIZE,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto const strategy         = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
  auto const date             = logical_type::make(type_id::DATE);
  auto const integer          = logical_type::make(type_id::INTEGER);
  auto const max              = std::numeric_limits<int32_t>::max();
  auto const min              = std::numeric_limits<int32_t>::min();
  auto stream                 = cudf::get_default_stream();
  auto input                  = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
      Catch::Matchers::ContainsSubstring("Overflow in negation of numeric value!") ||
        Catch::Matchers::ContainsSubstring("Overflow in NVRTC evaluation"));
  };
  run.template operator()<int8_t>(type_id::TINYINT, cudf::type_id::INT8);
  run.template operator()<int16_t>(type_id::SMALLINT, cudf::type_id::INT16);
  run.template operator()<int32_t>(type_id::INTEGER, cudf::type_id::INT32);
  run.template operator()<int64_t>(type_id::BIGINT, cudf::type_id::INT64);
}

TEST_CASE("nvrtc_jit - an overflow error names the operations that can overflow",
          "[expression_evaluator][nvrtc_jit][overflow_message]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const integer = logical_type::make(type_id::INTEGER);
  auto col           = make_nullable_rep_column<int32_t>(
    *space, cudf::data_type{cudf::type_id::INT32}, {1, std::numeric_limits<int32_t>::min()}, 0);
  auto const input = cudf::table_view{{col->view()}};
  auto const abs_x = [&] {
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(make_ref_typed(0, integer));
    return make_func(sirius::function_id::abs, std::move(args), integer);
  };
  std::string const prefix = "[expression_evaluator]: Overflow in NVRTC evaluation of ";

  SECTION("a projection with one overflow site names it exactly")
  {
    auto const expr = abs_x();
    REQUIRE_THROWS_WITH(run_native_ast(*space, expr.get(), input, exp_strategy_enum::NVRTC_JIT),
                        prefix + "abs(INTEGER) -> INTEGER");
  }

  SECTION("a projection with several overflow sites lists them as candidates")
  {
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(abs_x());
    args.push_back(make_int_const(2));
    auto const expr = make_func(sirius::function_id::mul, std::move(args), integer);
    REQUIRE_THROWS_WITH(run_native_ast(*space, expr.get(), input, exp_strategy_enum::NVRTC_JIT),
                        prefix + "one of: abs(INTEGER) -> INTEGER; INTEGER * INTEGER -> INTEGER");
  }

  SECTION("a filter names the overflow sites of its predicate")
  {
    auto const predicate = make_cmp(sirius::comparison_type::gt, abs_x(), make_int_const(0));
    exp_executor executor(*predicate,
                          get_resource_ref(*space),
                          cudf::get_default_stream(),
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_WITH(executor.select(input), prefix + "abs(INTEGER) -> INTEGER");
  }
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
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
                   ast_jit_strategy,
                   nvrtc_jit_strategy)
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
  auto& space           = *get_default_gpu_space();
  auto strategy         = GENERATE(exp_strategy_enum::MATERIALIZE,
                           exp_strategy_enum::AST_INTERPRET,
                           exp_strategy_enum::AST_JIT,
                           exp_strategy_enum::NVRTC_JIT);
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

TEMPLATE_TEST_CASE("BETWEEN and NOT BETWEEN preserve three-valued logic with column bounds",
                   "[expression_evaluator][between][null_logic]",
                   int32_t,
                   float,
                   double)
{
  auto& space         = *get_default_gpu_space();
  auto const strategy = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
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
  auto& space             = *get_default_gpu_space();
  auto const strategy     = GENERATE(MAT,
                                 exp_strategy_enum::AST_INTERPRET,
                                 exp_strategy_enum::AST_JIT,
                                 exp_strategy_enum::NVRTC_JIT);
  auto const negated      = GENERATE(false, true);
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
