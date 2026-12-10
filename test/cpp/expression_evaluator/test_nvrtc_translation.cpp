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

// GPU-free tests of the NVRTC_JIT code generator: the generated CUDA text and the supportability
// predicate are checked against structural properties, over fake column views that are never
// dereferenced. No kernel is compiled or launched. The one use of the device is the bitmask of a
// Poison Mask, which is allocated and never read.

#include "ast_test_support.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <catch.hpp>
#include <expression/ast/node.hpp>
#include <expression/function_id.hpp>
#include <expression_evaluator/nvrtc/constant_list.hpp>
#include <expression_evaluator/nvrtc/device_runtime.hpp>
#include <expression_evaluator/nvrtc/kernel_abi.hpp>
#include <expression_evaluator/nvrtc/nvrtc_project_sink.hpp>
#include <expression_evaluator/nvrtc/overflow_site.hpp>
#include <expression_evaluator/nvrtc/poison_mask.hpp>
#include <expression_evaluator/nvrtc/supportability.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;

namespace {

constexpr cudf::size_type fake_rows = 64;

// Host storage the fake column views point at; cuDF only checks that the pointers are non-null.
alignas(16) std::array<std::uint8_t, 16 * fake_rows> fake_data{};
alignas(16) std::array<cudf::bitmask_type, 4> fake_mask{};
alignas(16) std::array<std::int32_t, fake_rows + 1> fake_offsets{};

cudf::column_view fake_column(cudf::data_type type, bool nullable)
{
  return cudf::column_view{
    type, fake_rows, fake_data.data(), nullable ? fake_mask.data() : nullptr, nullable ? 3 : 0};
}

cudf::column_view fake_string_column(bool nullable)
{
  cudf::column_view const offsets{
    cudf::data_type{cudf::type_id::INT32}, fake_rows + 1, fake_offsets.data(), nullptr, 0};
  return cudf::column_view{cudf::data_type{cudf::type_id::STRING},
                           fake_rows,
                           fake_data.data(),
                           nullable ? fake_mask.data() : nullptr,
                           nullable ? 3 : 0,
                           0,
                           {offsets}};
}

std::size_t count_occurrences(std::string const& text, std::string_view needle)
{
  std::size_t count = 0;
  for (auto pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) {
    ++count;
  }
  return count;
}

// Column 0: nullable INT32, 1: INT64, 2: DOUBLE, 3: nullable STRING, 4: TIMESTAMP_US,
// 5: DECIMAL64(18, 2), 6: DATE, 7: INT16 carrier of a BIGINT column, 8: BOOL8.
struct fake_table {
  std::vector<cudf::column_view> columns{
    fake_column(cudf::data_type{cudf::type_id::INT32}, true),
    fake_column(cudf::data_type{cudf::type_id::INT64}, false),
    fake_column(cudf::data_type{cudf::type_id::FLOAT64}, false),
    fake_string_column(true),
    fake_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, false),
    fake_column(cudf::data_type{cudf::type_id::DECIMAL64, -2}, false),
    fake_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, true),
    fake_column(cudf::data_type{cudf::type_id::INT16}, false),
    fake_column(cudf::data_type{cudf::type_id::BOOL8}, false),
  };
  cudf::table_view view{columns};
};

auto const int_t     = logical_type::make(type_id::INTEGER);
auto const bigint_t  = logical_type::make(type_id::BIGINT);
auto const dbl_t     = logical_type::make(type_id::DOUBLE);
auto const varchar_t = logical_type::make(type_id::VARCHAR);
auto const bool_t    = logical_type::make(type_id::BOOLEAN);
auto const ts_us_t   = logical_type::make(type_id::TIMESTAMP);
auto const date_t    = logical_type::make(type_id::DATE);
auto const dec64_2   = logical_type::make_decimal(18, 2);

std::unique_ptr<ast_node> make_like(sirius::function_id fid, std::uint32_t col, std::string pattern)
{
  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(make_ref_typed(col, varchar_t));
  args.push_back(make_str_const(std::move(pattern)));
  return make_func(fid, std::move(args), bool_t);
}

std::unique_ptr<ast_node> make_binary(sirius::function_id fid,
                                      std::unique_ptr<ast_node> l,
                                      std::unique_ptr<ast_node> r,
                                      logical_type ret)
{
  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(std::move(l));
  args.push_back(std::move(r));
  return make_func(fid, std::move(args), ret);
}

std::unique_ptr<ast_node> make_unary_func(sirius::function_id fid,
                                          std::unique_ptr<ast_node> arg,
                                          logical_type ret)
{
  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(std::move(arg));
  return make_func(fid, std::move(args), ret);
}

/** The most BIGINT constants an IN list compares one by one. */
int const bigint_inline_limit = static_cast<int>(
  sirius::nvrtc::constant_list_inline_limit(cudf::data_type{cudf::type_id::INT64}));

/** `probe IN (make(0), ..., make(count - 1))`. */
template <typename MakeConstant>
std::unique_ptr<ast_node> make_long_in(std::unique_ptr<ast_node> probe,
                                       int count,
                                       MakeConstant make)
{
  std::vector<std::unique_ptr<ast_node>> values;
  for (int i = 0; i < count; ++i) {
    values.push_back(make(i));
  }
  return make_in(std::move(probe), std::move(values), /*negated=*/false);
}

/** The statements a fresh context emits for @p expr over the fake table. */
std::string body_code_of(ast_node const& expr)
{
  fake_table table;
  sirius::nvrtc::translation_context ctx(table.view);
  (void)ctx.produce(expr);
  return ctx.body_code();
}

/** The identifiers of the kernel parameters that @p ctx needs, in ABI order. */
std::vector<std::string> parameter_names_of(sirius::nvrtc::translation_context const& ctx)
{
  sirius::nvrtc::kernel_abi const abi(ctx);
  std::vector<std::string> names;
  for (auto const& parameter : abi.parameters()) {
    names.push_back(parameter.identifier);
  }
  return names;
}

/** A Poison Mask with poisoned rows, whose bitmask no test reads. */
sirius::nvrtc::poison_mask make_unread_poison(std::vector<sirius::nvrtc::overflow_site> sites)
{
  return sirius::nvrtc::poison_mask{cudf::create_null_mask(fake_rows,
                                                           cudf::mask_state::UNINITIALIZED,
                                                           cudf::get_default_stream(),
                                                           cudf::get_current_device_resource_ref()),
                                    fake_rows,
                                    std::move(sites)};
}

std::string overflow_message_of(ast_node const& expr)
{
  fake_table table;
  sirius::nvrtc::translation_context ctx(table.view);
  (void)ctx.produce(expr);
  return sirius::nvrtc::overflow_message(ctx.overflow_sites());
}

}  // namespace

TEST_CASE("nvrtc_codegen - each conjunction and coalesce operand is produced exactly once",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;

  SECTION("AND over three children emits two Kleene steps and binds each constant once")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(100)));
    children.push_back(make_cmp(
      sirius::comparison_type::gt,
      make_binary(sirius::function_id::add, make_ref_typed(0, int_t), make_int_const(1), int_t),
      make_int_const(0)));
    children.push_back(
      make_unary(sirius::ast::unary_op::kind::op_is_not_null, make_ref_typed(1, bigint_t)));
    auto const pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(children)});

    sirius::nvrtc::translation_context ctx(table.view);
    auto const reg  = ctx.produce(*pred);
    auto const body = ctx.body_code();
    CHECK(count_occurrences(body, "eval_kleene_and(") == 2);
    CHECK(count_occurrences(body, "eval_kleene_or(") == 0);
    // As a value, every operand runs on every row: the sum can overflow, and the IS NOT NULL is
    // cheaper to run than to skip.
    CHECK(count_occurrences(body, "if (") == 0);
    // As a condition, the operand that can overflow runs only on rows where the earlier ones are
    // TRUE, and the IS NOT NULL still runs on every row.
    sirius::nvrtc::translation_context condition_ctx(table.view);
    (void)condition_ctx.produce_condition(*pred);
    auto const condition_body = condition_ctx.body_code();
    CHECK(count_occurrences(condition_body, "if (condition_and_continues(") == 1);
    CHECK(count_occurrences(condition_body, "if (") == 1);
    CHECK(condition_body.find("if (condition_and_continues(") < condition_body.find("eval_add<"));
    // The constants 100, 1 and 0 are bound once each: no duplicate `c_N_val` parameter.
    CHECK(ctx.constants().size() == 3);
    CHECK(count_occurrences(body, " < ") == 1);
    CHECK(ctx.input_columns().size() == 2);
    CHECK(reg.device_type.id() == cudf::type_id::BOOL8);
  }

  SECTION(
    "OR runs a later operand that cannot raise on every row unless it computes a value or reads a "
    "string")
  {
    auto const or_of = [](std::unique_ptr<ast_node> first, std::unique_ptr<ast_node> second) {
      std::vector<std::unique_ptr<ast_node>> children;
      children.push_back(std::move(first));
      children.push_back(std::move(second));
      return std::make_unique<ast_node>(
        sirius::ast::conjunction{sirius::ast::conjunction::kind::op_or, std::move(children)});
    };
    auto const string_equals = [] {
      return make_cmp(
        sirius::comparison_type::equal, make_ref_typed(3, varchar_t), make_str_const("x"));
    };

    auto const booleans = or_of(make_ref_typed(8, bool_t), make_ref_typed(8, bool_t));
    // Tests of fixed-width inputs: a comparison, a BETWEEN and an IS NULL.
    auto const tests = or_of(
      make_cmp(sirius::comparison_type::lt, make_ref_typed(1, bigint_t), make_bigint_const(7)),
      or_of(make_between(make_ref_typed(1, bigint_t),
                         make_bigint_const(1),
                         make_bigint_const(5),
                         /*lower_inclusive=*/true,
                         /*upper_inclusive=*/true),
            make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t))));
    // Operands that compare a computed value: a date part and a DOUBLE quotient.
    auto const date_part = or_of(
      make_ref_typed(8, bool_t),
      make_cmp(sirius::comparison_type::equal,
               make_unary_func(sirius::function_id::year, make_ref_typed(6, date_t), bigint_t),
               make_bigint_const(1995)));
    auto const quotient = or_of(
      make_ref_typed(8, bool_t),
      make_cmp(
        sirius::comparison_type::gt,
        make_binary(
          sirius::function_id::div, make_ref_typed(2, dbl_t), make_ref_typed(2, dbl_t), dbl_t),
        make_double_const(1.0)));
    auto const strings = or_of(make_ref_typed(8, bool_t), string_equals());
    // A string operand is skipped although an earlier operand already loaded the same column.
    auto const same_string = or_of(string_equals(), string_equals());
    for (bool const as_condition : {false, true}) {
      CAPTURE(as_condition);
      auto const body_of = [&](ast_node const& pred) {
        sirius::nvrtc::translation_context ctx(table.view);
        (void)(as_condition ? ctx.produce_condition(pred) : ctx.produce(pred));
        return ctx.body_code();
      };
      auto const boolean_body = body_of(*booleans);
      CHECK(count_occurrences(boolean_body, "eval_kleene_or(") == 1);
      CHECK(count_occurrences(boolean_body, "if (") == 0);
      // The same column is loaded once however often it is referenced.
      CHECK(count_occurrences(boolean_body, "in_0_data[row]") == 1);
      auto const tests_body = body_of(*tests);
      CHECK(count_occurrences(tests_body, "eval_kleene_or(") == 2);
      CHECK(count_occurrences(tests_body, "if (") == 0);
      CHECK(count_occurrences(body_of(*date_part), "if (kleene_or_may_change(") == 1);
      CHECK(count_occurrences(body_of(*quotient), "if (kleene_or_may_change(") == 1);
      CHECK(count_occurrences(body_of(*strings), "if (kleene_or_may_change(") == 1);
      CHECK(count_occurrences(body_of(*same_string), "if (kleene_or_may_change(") == 1);
    }
  }

  SECTION(
    "IN skips a later list value for the decided rows only when it reads a string or computes a "
    "value that cannot raise")
  {
    auto const in_list_body = [&](std::unique_ptr<ast_node> probe,
                                  std::vector<std::unique_ptr<ast_node>> values) {
      auto const expr = std::make_unique<ast_node>(
        sirius::ast::in_list{std::move(probe), std::move(values), /*negated=*/false});
      sirius::nvrtc::translation_context ctx(table.view);
      (void)ctx.produce(*expr);
      return ctx.body_code();
    };
    {
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_int_const(1));
      values.push_back(make_int_const(2));
      values.push_back(make_int_const(3));
      CHECK(count_occurrences(in_list_body(make_ref_typed(0, int_t), std::move(values)), "if (") ==
            0);
    }
    {
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_str_const("a"));
      values.push_back(make_str_const("b"));
      values.push_back(make_str_const("c"));
      CHECK(count_occurrences(in_list_body(make_ref_typed(3, varchar_t), std::move(values)),
                              "if (kleene_or_may_change(") == 2);
    }
    {
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_double_const(1.0));
      values.push_back(make_binary(
        sirius::function_id::div, make_ref_typed(2, dbl_t), make_ref_typed(2, dbl_t), dbl_t));
      CHECK(count_occurrences(in_list_body(make_ref_typed(2, dbl_t), std::move(values)),
                              "if (kleene_or_may_change(") == 1);
    }
    {
      // A list value that can overflow runs on every row, as DuckDB evaluates it.
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_int_const(1));
      values.push_back(
        make_binary(sirius::function_id::add, make_ref_typed(0, int_t), make_int_const(1), int_t));
      CHECK(count_occurrences(in_list_body(make_ref_typed(0, int_t), std::move(values)), "if (") ==
            0);
    }
  }

  SECTION("COALESCE over three children evaluates the fallbacks only while the result is NULL")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref_typed(0, int_t));
    children.push_back(make_cast(make_ref_typed(1, bigint_t), int_t, false));
    children.push_back(make_int_const(7));
    auto const expr = make_coalesce(std::move(children), int_t);
    sirius::nvrtc::translation_context ctx(table.view);
    auto const reg  = ctx.produce(*expr);
    auto const body = ctx.body_code();
    CHECK(count_occurrences(
            body, "if (!" + reg.var_name + ".valid && !" + reg.var_name + ".overflow) {") == 2);
    CHECK(count_occurrences(body, "eval_cast_int_to_int<int32_t>") == 1);
    CHECK(ctx.constants().size() == 1);
  }
}

TEST_CASE("nvrtc_codegen - the LIKE policy selects the matcher and bounds the descriptor count",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;

  SECTION("SWAR fast path off: every pattern takes the generic matcher as a string constant")
  {
    auto const expr = make_like(sirius::function_id::like, 3, "%alpha%beta%");
    sirius::nvrtc::translation_context ctx(table.view, nullptr, sirius::nvrtc::like_policy{false});
    (void)ctx.produce(*expr);
    CHECK(ctx.like_patterns().empty());
    CHECK(count_occurrences(ctx.body_code(), "eval_like<false>(") == 1);
    CHECK(ctx.constants().size() == 1);
  }

  SECTION("SWAR fast path on: an eligible pattern becomes a by-value descriptor parameter")
  {
    auto const expr = make_like(sirius::function_id::not_like, 3, "%alpha%beta%");
    sirius::nvrtc::translation_context ctx(table.view, nullptr, sirius::nvrtc::like_policy{true});
    (void)ctx.produce(*expr);
    CHECK(ctx.like_patterns().size() == 1);
    CHECK(count_occurrences(ctx.body_code(), "eval_like_multiliteral<true>(") == 1);
    CHECK(ctx.constants().empty());
  }

  SECTION("the shared cache is consulted and classifies a pattern once per query")
  {
    sirius::like_multiliteral_cache cache;
    sirius::nvrtc::like_policy const policy{
      true, [&cache](std::string_view pattern) { return cache.get_or_classify(pattern); }};
    for (int i = 0; i < 3; ++i) {
      auto const expr = make_like(sirius::function_id::like, 3, "%special%requests%");
      sirius::nvrtc::translation_context ctx(table.view, nullptr, policy);
      (void)ctx.produce(*expr);
      CHECK(ctx.like_patterns().size() == 1);
    }
    CHECK(cache.classification_count_for_testing() == 1);
  }

  SECTION("descriptors beyond the parameter budget fall back to the generic matcher")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    auto const total = sirius::nvrtc::max_like_pattern_parameters + 3;
    for (std::size_t i = 0; i < total; ++i) {
      children.push_back(make_like(sirius::function_id::like, 3, "%lit" + std::to_string(i) + "%"));
    }
    auto const pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_or, std::move(children)});
    sirius::nvrtc::translation_context ctx(table.view, nullptr, sirius::nvrtc::like_policy{true});
    (void)ctx.produce(*pred);
    CHECK(ctx.like_patterns().size() == sirius::nvrtc::max_like_pattern_parameters);
    CHECK(count_occurrences(ctx.body_code(), "eval_like<false>(") == 3);
    CHECK(ctx.constants().size() == 3);
  }
}

TEST_CASE("nvrtc_codegen - the kernel parameter budget includes inputs, constants and padding",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;
  auto const predicate =
    make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(1));
  sirius::nvrtc::translation_context ctx(table.view);
  (void)ctx.produce(*predicate);

  auto const fits = [&](std::size_t outputs) {
    sirius::nvrtc::kernel_abi abi(ctx);
    for (std::size_t i = 0; i < outputs; ++i) {
      abi.add_sink_parameter<void*>("bool*", "data_" + std::to_string(i));
      abi.add_sink_parameter<void*>("uint32_t*", "mask_" + std::to_string(i));
    }
    abi.add_sink_parameter<std::int32_t>("int32_t", "num_rows");
    abi.add_sink_parameter<void*>("uint32_t*", "status");
    return abi.fits_parameter_budget();
  };
  CHECK(fits(2045));
  CHECK_FALSE(fits(2046));
}

TEST_CASE("nvrtc_codegen - the kernel ABI table drives the signature and the device prelude",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;
  std::vector<std::unique_ptr<ast_node>> children;
  children.push_back(make_like(sirius::function_id::like, 3, "%alpha%"));
  children.push_back(
    make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(5)));
  children.push_back(
    make_cmp(sirius::comparison_type::equal, make_ref_typed(3, varchar_t), make_str_const("x")));
  auto const pred = std::make_unique<ast_node>(
    sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(children)});

  sirius::nvrtc::translation_context ctx(table.view, nullptr, sirius::nvrtc::like_policy{true});
  (void)ctx.produce(*pred);
  sirius::nvrtc::kernel_abi abi(ctx);
  abi.add_sink_parameter<std::int32_t>("int32_t", "num_rows");
  abi.add_sink_parameter<void*>("uint32_t* __restrict__", "status");

  std::vector<std::string> names;
  for (auto const& p : abi.parameters()) {
    names.push_back(p.identifier);
  }
  // String column 3 was bound first (binding 0), then INT32 column 0 (binding 1); the LIKE
  // descriptor precedes the constants, of which the string one has two parameters.
  CHECK(names == std::vector<std::string>{"in_0_offsets",
                                          "in_0_chars",
                                          "in_0_mask",
                                          "in_0_bit_offset",
                                          "in_1_data",
                                          "in_1_mask",
                                          "in_1_bit_offset",
                                          "lp_0",
                                          "c_0_val",
                                          "c_1_ptr",
                                          "c_1_len",
                                          "num_rows",
                                          "status"});
  CHECK(abi.sink_parameter_count() == 2);

  std::string signature;
  abi.emit_parameter_list(signature);
  CHECK(count_occurrences(signature, ",") == names.size() - 1);
  CHECK(signature.find("like_pattern_desc lp_0") != std::string::npos);

  std::string prelude;
  abi.emit_kernel_prelude(prelude);
  CHECK(prelude.find("in_0_chars_end = (in_0_offsets != nullptr) ? in_0_chars + "
                     "in_0_offsets[num_rows] : nullptr;") != std::string::npos);
  // No `chars_end` kernel parameter exists: the bound is derived on device.
  CHECK(signature.find("chars_end") == std::string::npos);
  CHECK(ctx.body_code().find("in_0_chars_end") != std::string::npos);
}

TEST_CASE("nvrtc_codegen - every tree the compile planner accepts directly translates",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;
  std::vector<std::unique_ptr<ast_node>> corpus;

  corpus.push_back(
    make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(3)));
  corpus.push_back(make_cmp(
    sirius::comparison_type::not_distinct_from, make_ref_typed(0, int_t), make_null_const(int_t)));
  corpus.push_back(make_between(
    make_ref_typed(1, bigint_t), make_bigint_const(1), make_bigint_const(9), true, false));
  corpus.push_back(
    make_cmp(sirius::comparison_type::gt, make_ref_typed(7, bigint_t), make_bigint_const(30)));
  {
    std::vector<std::unique_ptr<ast_node>> values;
    values.push_back(make_int_const(1));
    values.push_back(make_null_const(int_t));
    values.push_back(make_int_const(2));
    corpus.push_back(make_in(make_ref_typed(0, int_t), std::move(values), true));
  }
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
      make_ref_typed(0, int_t)});
    corpus.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_int_const(-1), int_t}));
  }
  corpus.push_back(make_cast(make_ref_typed(2, dbl_t), int_t, true));
  corpus.push_back(make_cast(make_ref_typed(2, dbl_t), dec64_2, false));
  corpus.push_back(make_cast(make_ref_typed(5, dec64_2), dbl_t, false));
  corpus.push_back(
    make_cast(make_ref_typed(4, ts_us_t), logical_type::make(type_id::TIMESTAMP_MS), false));
  corpus.push_back(make_cast(make_ref_typed(6, date_t), ts_us_t, false));
  corpus.push_back(make_cast(make_ref_typed(4, ts_us_t), date_t, false));
  corpus.push_back(make_cast(make_ref_typed(8, bool_t), dec64_2, false));
  corpus.push_back(make_binary(sirius::function_id::mul,
                               make_ref_typed(5, dec64_2),
                               make_dec64_const(150, 18, 2),
                               logical_type::make_decimal(18, 4)));
  corpus.push_back(make_binary(sirius::function_id::div,
                               make_ref_typed(5, dec64_2),
                               make_dec64_const(300, 18, 2),
                               logical_type::make_decimal(18, 4)));
  corpus.push_back(make_binary(
    sirius::function_id::mod, make_ref_typed(1, bigint_t), make_bigint_const(7), bigint_t));
  corpus.push_back(make_unary_func(sirius::function_id::abs, make_ref_typed(0, int_t), int_t));
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_int_const(2));
    corpus.push_back(make_func(sirius::function_id::round, std::move(args), dbl_t));
  }
  corpus.push_back(
    make_unary_func(sirius::function_id::year, make_ref_typed(4, ts_us_t), bigint_t));
  corpus.push_back(
    make_unary_func(sirius::function_id::microsecond, make_ref_typed(6, date_t), bigint_t));
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_str_const("day"));
    args.push_back(make_ref_typed(4, ts_us_t));
    corpus.push_back(make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t));
  }
  corpus.push_back(make_like(sirius::function_id::like, 3, "a_c%"));
  corpus.push_back(make_like(sirius::function_id::contains, 3, "needle"));
  corpus.push_back(make_like(sirius::function_id::prefix, 3, "pre"));
  corpus.push_back(
    make_unary_func(sirius::function_id::length, make_ref_typed(3, varchar_t), bigint_t));
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(3, varchar_t));
    args.push_back(make_bigint_const(2));
    args.push_back(make_bigint_const(3));
    auto sub = make_func(sirius::function_id::substring, std::move(args), varchar_t);
    corpus.push_back(
      make_cmp(sirius::comparison_type::equal, std::move(sub), make_str_const("ab")));
  }
  corpus.push_back(make_unary(
    sirius::ast::unary_op::kind::op_try,
    make_binary(sirius::function_id::add, make_ref_typed(0, int_t), make_int_const(1), int_t)));
  // IN lists long enough to be Constant Lists, fixed-width and string.
  corpus.push_back(make_long_in(make_ref_typed(0, int_t), 40, make_int_const));
  corpus.push_back(make_long_in(
    make_ref_typed(3, varchar_t), 12, [](int i) { return make_str_const(std::to_string(i)); }));

  std::size_t accepted = 0;
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    CAPTURE(i);
    std::array<ast_node const*, 1> exprs{corpus[i].get()};
    auto const as_projection = sirius::nvrtc::plan_project_sink(exprs, table.view);
    auto const as_filter     = corpus[i]->return_type().id() == type_id::BOOLEAN
                                 ? sirius::nvrtc::plan_filter_sink(*corpus[i], table.view)
                                 : std::nullopt;
    if (!(as_projection && as_projection->is_direct()) && !(as_filter && as_filter->is_direct())) {
      continue;
    }
    ++accepted;
    sirius::nvrtc::translation_context ctx(table.view, nullptr, sirius::nvrtc::like_policy{true});
    REQUIRE_NOTHROW((void)ctx.produce(*corpus[i]));
  }
  // The corpus is meant to be compilable; a predicate regression would silently shrink it.
  CHECK(accepted == corpus.size());
}

TEST_CASE("nvrtc_codegen - the compile planner refuses malformed and foreign trees",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;

  SECTION("null children are refused, not dereferenced")
  {
    auto const cmp = std::make_unique<ast_node>(
      sirius::ast::comparison{sirius::comparison_type::lt, nullptr, nullptr});
    std::array<ast_node const*, 1> exprs{cmp.get()};
    CHECK_FALSE(sirius::nvrtc::plan_project_sink(exprs, table.view));
    CHECK_FALSE(sirius::nvrtc::plan_filter_sink(*cmp, table.view));

    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_ref_typed(8, bool_t));
    children.push_back(nullptr);
    auto const conj = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(children)});
    CHECK_FALSE(sirius::nvrtc::plan_filter_sink(*conj, table.view));
  }

  SECTION("a reference past the input, a non-boolean filter, and a STRING projection are refused")
  {
    auto const ref = make_ref_typed(42, int_t);
    std::array<ast_node const*, 1> exprs{ref.get()};
    CHECK_FALSE(sirius::nvrtc::plan_project_sink(exprs, table.view));
    CHECK_FALSE(sirius::nvrtc::plan_filter_sink(*make_ref_typed(0, int_t), table.view));
    auto const str = make_ref_typed(3, varchar_t);
    std::array<ast_node const*, 1> str_exprs{str.get()};
    CHECK_FALSE(sirius::nvrtc::plan_project_sink(str_exprs, table.view));
  }
}

TEST_CASE("nvrtc_codegen - compile planning names the Materialization Boundaries a kernel reads",
          "[expression_evaluator][nvrtc_codegen][compile_planning]")
{
  fake_table table;
  auto upper_s = [] {
    return make_unary_func(sirius::function_id::upper, make_ref_typed(3, varchar_t), varchar_t);
  };

  SECTION("a tree without boundaries plans directly, and LIKE is not a boundary")
  {
    auto const like = make_like(sirius::function_id::like, 3, "%x%");
    auto const plan = sirius::nvrtc::plan_filter_sink(*like, table.view);
    REQUIRE(plan);
    CHECK(plan->is_direct());
  }

  SECTION("upper(s) = 'X' AND a + b > c plans with upper(s) as its one boundary")
  {
    auto upper            = upper_s();
    auto const* upper_ptr = upper.get();
    std::vector<std::unique_ptr<ast_node>> and_args;
    and_args.push_back(
      make_cmp(sirius::comparison_type::equal, std::move(upper), make_str_const("X")));
    and_args.push_back(make_cmp(sirius::comparison_type::gt,
                                make_binary(sirius::function_id::add,
                                            make_ref_typed(1, bigint_t),
                                            make_ref_typed(1, bigint_t),
                                            bigint_t),
                                make_bigint_const(5)));
    auto const pred = make_conj(sirius::ast::conjunction::kind::op_and, std::move(and_args));

    auto const plan = sirius::nvrtc::plan_filter_sink(*pred, table.view);
    REQUIRE(plan);
    REQUIRE(plan->boundaries.size() == 1);
    CHECK(plan->boundaries[0] == upper_ptr);
  }

  SECTION("only the outermost boundary of nested boundaries is named, in root order")
  {
    auto lower_upper            = make_unary_func(sirius::function_id::lower, upper_s(), varchar_t);
    auto const* lower_upper_ptr = lower_upper.get();
    auto upper                  = upper_s();
    auto const* upper_ptr       = upper.get();
    auto const first =
      make_unary_func(sirius::function_id::strlen, std::move(lower_upper), bigint_t);
    auto const second = make_unary_func(sirius::function_id::strlen, std::move(upper), bigint_t);
    std::array<ast_node const*, 2> exprs{first.get(), second.get()};

    auto const plan = sirius::nvrtc::plan_project_sink(exprs, table.view);
    REQUIRE(plan);
    CHECK(plan->roots == std::vector<std::size_t>{0, 1});
    REQUIRE(plan->boundaries.size() == 2);
    CHECK(plan->boundaries[0] == lower_upper_ptr);
    CHECK(plan->boundaries[1] == upper_ptr);
  }

  SECTION("a projection plans the roots one kernel computes, and only their boundaries")
  {
    // Neither a VARCHAR CASE nor a VARCHAR reference is a kernel output, so the CASE's boundary
    // must not be evaluated for the kernel.
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({make_cmp(sirius::comparison_type::equal, upper_s(), make_str_const("X")),
                     make_ref_typed(3, varchar_t)});
    auto const varchar_case = std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_str_const("none"), varchar_t});
    auto upper            = upper_s();
    auto const* upper_ptr = upper.get();
    auto const length = make_unary_func(sirius::function_id::strlen, std::move(upper), bigint_t);
    auto const varchar_ref = make_ref_typed(3, varchar_t);
    std::array<ast_node const*, 3> exprs{varchar_case.get(), length.get(), varchar_ref.get()};

    auto const plan = sirius::nvrtc::plan_project_sink(exprs, table.view);
    REQUIRE(plan);
    CHECK(plan->roots == std::vector<std::size_t>{1});
    REQUIRE(plan->boundaries.size() == 1);
    CHECK(plan->boundaries[0] == upper_ptr);
  }

  SECTION("a boundary under an uncompilable ancestor yields no plan")
  {
    // The VARCHAR CASE cannot be a projection output; row() cannot be computed in a kernel.
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({make_cmp(sirius::comparison_type::equal, upper_s(), make_str_const("X")),
                     make_ref_typed(3, varchar_t)});
    auto const case_expr = std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_str_const("none"), varchar_t});
    std::array<ast_node const*, 1> case_exprs{case_expr.get()};
    CHECK_FALSE(sirius::nvrtc::plan_project_sink(case_exprs, table.view));

    auto const row_is_null = make_unary(
      sirius::ast::unary_op::kind::op_is_null,
      make_unary_func(sirius::function_id::row, upper_s(), logical_type::make(type_id::STRUCT)));
    CHECK_FALSE(sirius::nvrtc::plan_filter_sink(*row_is_null, table.view));
  }

  SECTION("a root that is itself a boundary yields no plan")
  {
    auto const cast_root = make_cast(make_ref_typed(3, varchar_t), int_t, false);
    std::array<ast_node const*, 1> exprs{cast_root.get()};
    CHECK_FALSE(sirius::nvrtc::plan_project_sink(exprs, table.view));
  }

  SECTION("an evaluated boundary column is readable unless its string offsets are unsupported")
  {
    CHECK(sirius::nvrtc::is_supported_boundary_column(table.view.column(1)));
    CHECK(sirius::nvrtc::is_supported_boundary_column(table.view.column(3)));
    cudf::column_view const int16_offsets{
      cudf::data_type{cudf::type_id::INT16}, fake_rows + 1, fake_offsets.data(), nullptr, 0};
    cudf::column_view const odd_strings{cudf::data_type{cudf::type_id::STRING},
                                        fake_rows,
                                        fake_data.data(),
                                        nullptr,
                                        0,
                                        0,
                                        {int16_offsets}};
    CHECK_FALSE(sirius::nvrtc::is_supported_boundary_column(odd_strings));
  }
}

TEST_CASE("nvrtc_codegen - a division or modulo makes no NULL and can raise for a zero divisor",
          "[expression_evaluator][nvrtc_codegen]")
{
  fake_table table;
  auto const produce = [&](sirius::function_id operation, std::uint32_t column, logical_type type) {
    sirius::nvrtc::translation_context ctx(table.view);
    return ctx.produce(
      *make_binary(operation, make_ref_typed(column, type), make_ref_typed(column, type), type));
  };
  for (auto const operation :
       {sirius::function_id::div, sirius::function_id::int_div, sirius::function_id::mod}) {
    CAPTURE(sirius::to_duckdb_function_name(operation));
    // Columns 1, 5 and 2 hold no NULL, so their quotient and remainder hold none either: a zero
    // divisor raises instead of making one, and no null mask is allocated for the result.
    auto const bigint_result  = produce(operation, 1, bigint_t);
    auto const decimal_result = produce(operation, 5, dec64_2);
    auto const double_result  = produce(operation, 2, dbl_t);
    CHECK(bigint_result.is_statically_non_null);
    CHECK(decimal_result.is_statically_non_null);
    CHECK(double_result.is_statically_non_null);
    CHECK(bigint_result.can_overflow);
    CHECK(decimal_result.can_overflow);
    // A DOUBLE `/` or `%` follows IEEE 754; `//` raises in every type.
    CHECK(double_result.can_overflow == (operation == sirius::function_id::int_div));
    // Column 0 holds NULLs.
    CHECK_FALSE(produce(operation, 0, int_t).is_statically_non_null);
  }
}

TEST_CASE("nvrtc_codegen - an overflow message names the operations that can overflow",
          "[expression_evaluator][nvrtc_codegen][overflow_message]")
{
  std::string const generic = "[expression_evaluator]: Overflow in NVRTC evaluation";
  auto const smallint_t     = logical_type::make(type_id::SMALLINT);
  auto const abs_of_col0    = [] {
    return make_unary_func(sirius::function_id::abs, make_ref_typed(0, int_t), int_t);
  };

  SECTION("a single overflow site is named exactly")
  {
    CHECK(overflow_message_of(*abs_of_col0()) == generic + " of abs(INTEGER) -> INTEGER");
    CHECK(overflow_message_of(*make_cast(make_ref_typed(5, dec64_2), int_t, false)) ==
          generic + " of CAST(DECIMAL(18,2) AS INTEGER)");
  }

  SECTION("overflow sites that read the same are named once")
  {
    auto const sum = make_binary(
      sirius::function_id::add,
      make_binary(
        sirius::function_id::add, make_ref_typed(0, int_t), make_ref_typed(0, int_t), int_t),
      make_ref_typed(0, int_t),
      int_t);
    CHECK(overflow_message_of(*sum) == generic + " of INTEGER + INTEGER -> INTEGER");
  }

  SECTION("distinct overflow sites are listed as candidates in evaluation order")
  {
    auto const product =
      make_binary(sirius::function_id::mul, abs_of_col0(), make_int_const(2), int_t);
    CHECK(overflow_message_of(*product) ==
          generic + " of one of: abs(INTEGER) -> INTEGER; INTEGER * INTEGER -> INTEGER");
  }

  SECTION("a long candidate list names the first four and counts the rest")
  {
    // CAST(((-abs(c0) + c0) - c0) * c0 AS SMALLINT) holds six distinct overflow sites.
    auto expr = make_unary_func(sirius::function_id::negate, abs_of_col0(), int_t);
    for (auto const fid :
         {sirius::function_id::add, sirius::function_id::sub, sirius::function_id::mul}) {
      expr = make_binary(fid, std::move(expr), make_ref_typed(0, int_t), int_t);
    }
    expr = make_cast(std::move(expr), smallint_t, false);
    CHECK(overflow_message_of(*expr) ==
          generic +
            " of one of: abs(INTEGER) -> INTEGER; -(INTEGER) -> INTEGER; INTEGER + INTEGER -> "
            "INTEGER; INTEGER - INTEGER -> INTEGER; and 2 more");
  }

  SECTION("operations under TRY and the conversion of a TRY_CAST are not candidates")
  {
    auto const try_cast_product = make_binary(
      sirius::function_id::mul, make_cast(abs_of_col0(), int_t, true), make_int_const(2), int_t);
    // DuckDB still raises an overflow inside a TRY_CAST's input, so abs stays a candidate.
    CHECK(overflow_message_of(*try_cast_product) ==
          generic + " of one of: abs(INTEGER) -> INTEGER; INTEGER * INTEGER -> INTEGER");

    auto const try_sum = make_binary(sirius::function_id::add,
                                     make_unary(sirius::ast::unary_op::kind::op_try, abs_of_col0()),
                                     make_ref_typed(0, int_t),
                                     int_t);
    CHECK(overflow_message_of(*try_sum) == generic + " of INTEGER + INTEGER -> INTEGER");

    CHECK(overflow_message_of(*make_unary(sirius::ast::unary_op::kind::op_try, abs_of_col0())) ==
          generic);
  }

  SECTION("operations under CASE remain candidates")
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(
      {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
       abs_of_col0()});
    auto const case_expr = std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
    CHECK(overflow_message_of(*case_expr) == generic + " of abs(INTEGER) -> INTEGER");
  }

  SECTION("operations that cannot overflow are not candidates")
  {
    auto const sum = make_binary(
      sirius::function_id::add, make_ref_typed(2, dbl_t), make_ref_typed(2, dbl_t), dbl_t);
    CHECK(overflow_message_of(*sum) == generic);
  }

  SECTION("a division or modulo that raises for a zero divisor is named with that error")
  {
    std::string const dividing =
      "[expression_evaluator]: Overflow or division by zero in NVRTC evaluation";
    auto const of = [](sirius::function_id operation, std::uint32_t column, logical_type type) {
      return make_binary(
        operation, make_ref_typed(column, type), make_ref_typed(column, type), type);
    };
    CHECK(overflow_message_of(*of(sirius::function_id::mod, 0, int_t)) ==
          dividing + " of INTEGER % INTEGER -> INTEGER");
    CHECK(overflow_message_of(*of(sirius::function_id::int_div, 0, int_t)) ==
          dividing + " of INTEGER // INTEGER -> INTEGER");
    CHECK(overflow_message_of(*of(sirius::function_id::int_div, 2, dbl_t)) ==
          dividing + " of DOUBLE // DOUBLE -> DOUBLE");
    CHECK(overflow_message_of(*make_binary(sirius::function_id::add,
                                           of(sirius::function_id::mod, 0, int_t),
                                           make_int_const(1),
                                           int_t)) ==
          dividing + " of one of: INTEGER % INTEGER -> INTEGER; INTEGER + INTEGER -> INTEGER");
    // A DOUBLE `/` or `%` follows IEEE 754 and raises nothing.
    CHECK(overflow_message_of(*of(sirius::function_id::div, 2, dbl_t)) == generic);
    CHECK(overflow_message_of(*of(sirius::function_id::mod, 2, dbl_t)) == generic);
    CHECK(overflow_message_of(*make_unary(sirius::ast::unary_op::kind::op_try,
                                          of(sirius::function_id::mod, 0, int_t))) == generic);
  }
}

TEST_CASE(
  "nvrtc_codegen - the SQL types of a cast select its helper, its optional fragment and "
  "its overflow site",
  "[expression_evaluator][nvrtc_codegen][cast]")
{
  // Column 0: DOUBLE, 1: DECIMAL64 with scale 2, 2: DECIMAL128 with scale 0, 3: TIMESTAMP_US,
  // 4: TIMESTAMP_NS.
  std::vector<cudf::column_view> const columns{
    fake_column(cudf::data_type{cudf::type_id::FLOAT64}, false),
    fake_column(cudf::data_type{cudf::type_id::DECIMAL64, -2}, false),
    fake_column(cudf::data_type{cudf::type_id::DECIMAL128, 0}, false),
    fake_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, false),
    fake_column(cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, false),
  };
  cudf::table_view const view{columns};
  using sirius::nvrtc::optional_fragment;
  struct translation {
    std::string body;
    sirius::nvrtc::register_value result;
    std::string overflow_message;
    std::vector<optional_fragment> fragments;
  };
  auto const translate = [&](std::unique_ptr<ast_node> expr) {
    sirius::nvrtc::translation_context ctx(view);
    auto const result    = ctx.produce(*expr);
    auto const fragments = ctx.optional_fragments();
    return translation{ctx.body_code(),
                       result,
                       sirius::nvrtc::overflow_message(ctx.overflow_sites()),
                       {fragments.begin(), fragments.end()}};
  };
  std::string const generic = "[expression_evaluator]: Overflow in NVRTC evaluation";
  auto const hugeint_t      = logical_type::make(type_id::HUGEINT);
  auto const flt_t          = logical_type::make(type_id::FLOAT);
  auto const dec38_0        = logical_type::make_decimal(38, 0);
  std::vector<optional_fragment> const no_fragment;
  std::vector<optional_fragment> const decimal_to_float{optional_fragment::decimal_to_float};
  std::vector<optional_fragment> const float_rounding{optional_fragment::float_rounding};

  SECTION("DECIMAL to DOUBLE or FLOAT needs its fragment only where one division can miss")
  {
    auto const to_double = [&](int precision) {
      return translate(
        make_cast(make_ref_typed(1, logical_type::make_decimal(precision, 2)), dbl_t, false));
    };
    auto const declared = to_double(15);
    CHECK_FALSE(declared.result.can_overflow);
    // 15 digits and 10^2 are exact in a DOUBLE: one division, and nothing but the device runtime.
    CHECK(declared.fragments == no_fragment);
    // The kernel carries that decision and not the precision.
    CHECK(to_double(12).body == declared.body);
    // A FLOAT holds 7 digits, and a reference without a declared SQL type can hold whatever its
    // carrier holds: neither is always exact, so the kernel needs the fragment that rounds them.
    auto const to_float =
      translate(make_cast(make_ref_typed(1, logical_type::make_decimal(15, 2)), flt_t, false));
    CHECK(to_float.fragments == decimal_to_float);
    auto const untyped = translate(make_cast(make_ref(1), dbl_t, false));
    CHECK(untyped.fragments == decimal_to_float);
    // A scale of 0 converts the integer directly.
    auto const scale_0 = translate(make_cast(make_ref_typed(2, dec38_0), flt_t, false));
    CHECK(scale_0.fragments == no_fragment);
  }

  SECTION("HUGEINT is an integer although its carrier is a DECIMAL128")
  {
    auto const from_double = translate(make_cast(make_ref_typed(0, dbl_t), hugeint_t, false));
    CHECK(count_occurrences(from_double.body, "eval_cast_float_to_hugeint(v_") == 1);
    CHECK(count_occurrences(from_double.body, "eval_cast_float_to_dec") == 0);
    CHECK(from_double.result.can_overflow);
    CHECK(from_double.fragments == float_rounding);
  }

  SECTION("a kernel is compiled behind each optional fragment its casts need, once")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(make_cast(make_ref_typed(0, dbl_t), dec64_2, false));
    children.push_back(make_cast(make_ref(1), dbl_t, false));
    children.push_back(make_cast(make_ref_typed(0, dbl_t), hugeint_t, false));
    children.push_back(make_cast(make_ref(1), flt_t, false));
    sirius::nvrtc::translation_context ctx(view);
    for (auto const& child : children) {
      (void)ctx.produce(*child);
    }
    auto const fragments = ctx.optional_fragments();
    CHECK(std::vector<optional_fragment>(fragments.begin(), fragments.end()) ==
          std::vector<optional_fragment>{optional_fragment::float_rounding,
                                         optional_fragment::decimal_to_float});
    // Each fragment defines what the statements call, and the device runtime does not.
    auto const runtime = sirius::nvrtc::nvrtc_device_runtime_source();
    auto const defines = [](std::string_view source, std::string_view definition) {
      return source.find(definition) != std::string_view::npos;
    };
    CHECK(defines(sirius::nvrtc::nvrtc_optional_fragment_source(optional_fragment::float_rounding),
                  "eval_cast_float_to_hugeint(reg_val<SrcFloat> in)\n{"));
    CHECK(
      defines(sirius::nvrtc::nvrtc_optional_fragment_source(optional_fragment::decimal_to_float),
              "DstFloat nearest_decimal_quotient(SrcRep n)\n{"));
    CHECK_FALSE(defines(runtime, "eval_cast_float_to_hugeint(reg_val<SrcFloat> in)"));
    CHECK_FALSE(defines(runtime, "DstFloat nearest_decimal_quotient(SrcRep n)\n{"));
    CHECK(defines(runtime, "DstFloat nearest_decimal_quotient(SrcRep n);"));
  }

  SECTION("a timestamp cast to a coarser precision can overflow only below microseconds")
  {
    auto const ts_cast = [&](std::uint32_t column, type_id source, type_id target) {
      return translate(make_cast(
        make_ref_typed(column, logical_type::make(source)), logical_type::make(target), false));
    };
    auto const us_to_s = ts_cast(3, type_id::TIMESTAMP, type_id::TIMESTAMP_SEC);
    CHECK(count_occurrences(us_to_s.body, "eval_cast_ts_round_down<1000000LL, 1LL>(v_") == 1);
    CHECK(us_to_s.result.can_overflow);
    CHECK(us_to_s.overflow_message == generic + " of CAST(TIMESTAMP AS TIMESTAMP_S)");
    auto const ns_to_us = ts_cast(4, type_id::TIMESTAMP_NS, type_id::TIMESTAMP);
    CHECK(count_occurrences(ns_to_us.body, "eval_cast_ts_round_down<1000000000LL, 1000000LL>(v_") ==
          1);
    CHECK_FALSE(ns_to_us.result.can_overflow);
    CHECK(ns_to_us.overflow_message == generic);
  }
}

TEST_CASE("nvrtc_codegen - a longer IN list is one Constant List lookup",
          "[expression_evaluator][nvrtc_codegen][in_list]")
{
  fake_table table;
  auto const expr =
    make_long_in(make_ref_typed(1, bigint_t), bigint_inline_limit + 1, make_bigint_const);
  sirius::nvrtc::translation_context ctx(table.view);
  auto const reg  = ctx.produce(*expr);
  auto const body = ctx.body_code();

  REQUIRE(ctx.constant_lists().size() == 1);
  CHECK(ctx.constant_lists()[0].binding_id == 0);
  CHECK(ctx.constant_lists()[0].element_type == cudf::data_type{cudf::type_id::INT64});
  CHECK(ctx.constant_lists()[0].values.size() == static_cast<std::size_t>(bigint_inline_limit) + 1);
  // No value is a kernel parameter or a statement of its own.
  CHECK(ctx.constants().empty());
  CHECK(count_occurrences(body, "eval_in_constant_list(v_0, l_0_ptr, l_0_len)") == 1);
  CHECK(body.find("eval_kleene_or") == std::string::npos);
  CHECK(reg.is_statically_non_null);
  CHECK_FALSE(reg.can_overflow);

  SECTION("a list at the inline limit is still one constant and one comparison per value")
  {
    auto const limit = static_cast<std::size_t>(bigint_inline_limit);
    sirius::nvrtc::translation_context at_limit(table.view);
    (void)at_limit.produce(
      *make_long_in(make_ref_typed(1, bigint_t), bigint_inline_limit, make_bigint_const));
    CHECK(at_limit.constant_lists().empty());
    CHECK(at_limit.constants().size() == limit);
    CHECK(count_occurrences(at_limit.body_code(), "eval_kleene_or(") == limit - 1);
  }

  SECTION("the list's pointer and count follow the constants in the kernel ABI")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(5)));
    children.push_back(make_long_in(make_ref_typed(1, bigint_t), 33, make_bigint_const));
    children.push_back(make_long_in(
      make_ref_typed(3, varchar_t), 9, [](int i) { return make_str_const(std::to_string(i)); }));
    auto const pred = make_conj(sirius::ast::conjunction::kind::op_and, std::move(children));
    sirius::nvrtc::translation_context both(table.view);
    (void)both.produce(*pred);
    sirius::nvrtc::kernel_abi abi(both);
    abi.add_sink_parameter<std::int32_t>("int32_t", "num_rows");

    std::vector<std::string> tail;
    for (auto const& p : abi.parameters().last(6)) {
      tail.push_back(p.cuda_type + " " + p.identifier);
    }
    CHECK(tail == std::vector<std::string>{"int32_t c_0_val",
                                           "int64_t const* __restrict__ l_0_ptr",
                                           "int32_t l_0_len",
                                           "str_list_entry const* __restrict__ l_1_ptr",
                                           "int32_t l_1_len",
                                           "int32_t num_rows"});
  }
}

TEST_CASE("nvrtc_codegen - long IN lists of any length and values share one kernel body",
          "[expression_evaluator][nvrtc_codegen][in_list]")
{
  auto const body = [](int count, int first) {
    return body_code_of(*make_long_in(
      make_ref_typed(0, int_t), count, [=](int i) { return make_int_const(first + 3 * i); }));
  };
  auto const reference = body(33, 0);
  CHECK(body(34, 1000) == reference);
  CHECK(body(2000, -7) == reference);

  SECTION("repeated NULLs are one operand, so their number is not in the body either")
  {
    auto const with_nulls = [](int nulls) {
      auto expr    = make_long_in(make_ref_typed(0, int_t), 50, make_int_const);
      auto& values = expr->get<sirius::ast::in_list>().values;
      for (int i = 0; i < nulls; ++i) {
        values.insert(values.begin() + 2 * i, make_null_const(int_t));
      }
      return body_code_of(*expr);
    };
    CHECK(with_nulls(1) == with_nulls(7));
    CHECK(with_nulls(1) != reference);
  }

  SECTION("strings")
  {
    auto const strings = [](int count) {
      return body_code_of(*make_long_in(make_ref_typed(3, varchar_t), count, [](int i) {
        return make_str_const("value " + std::to_string(i));
      }));
    };
    CHECK(strings(9) == strings(400));
    CHECK(strings(9).find("c_0_ptr") == std::string::npos);
  }
}

TEST_CASE("nvrtc_codegen - a Constant List is one Kleene OR operand among the other values",
          "[expression_evaluator][nvrtc_codegen][in_list]")
{
  fake_table table;

  SECTION("expression values and constants of another type stay comparisons with their guards")
  {
    auto expr    = make_long_in(make_ref_typed(1, bigint_t), 40, make_bigint_const);
    auto& values = expr->get<sirius::ast::in_list>().values;
    // An INTEGER constant, a column, a date part, and a sum that can overflow.
    values.insert(values.begin() + 5, make_int_const(77));
    values.insert(values.begin() + 9, make_ref_typed(7, bigint_t));
    values.insert(values.begin() + 20,
                  make_unary_func(sirius::function_id::year, make_ref_typed(4, ts_us_t), bigint_t));
    values.push_back(make_binary(
      sirius::function_id::add, make_ref_typed(1, bigint_t), make_bigint_const(1), bigint_t));
    sirius::nvrtc::translation_context ctx(table.view);
    auto const reg  = ctx.produce(*expr);
    auto const body = ctx.body_code();

    CHECK(ctx.constant_lists().at(0).values.size() == 40);
    CHECK(count_occurrences(body, "eval_in_constant_list(") == 1);
    CHECK(count_occurrences(body, "eval_kleene_or(") == 4);
    // The date part computes a value that cannot raise, so it runs only for the rows the earlier
    // values leave undecided; the sum can raise, so it runs on every row.
    CHECK(count_occurrences(body, "if (kleene_or_may_change(") == 1);
    CHECK(reg.can_overflow);
    CHECK(ctx.overflow_sites().size() == 1);
  }

  SECTION("an enclosing AND skips the lookup for the rows it has decided")
  {
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(1, bigint_t), make_bigint_const(5)));
    children.push_back(make_long_in(make_ref_typed(1, bigint_t), 40, make_bigint_const));
    auto const pred   = make_conj(sirius::ast::conjunction::kind::op_and, std::move(children));
    auto const body   = body_code_of(*pred);
    auto const guard  = body.find("if (kleene_and_may_change(");
    auto const lookup = body.find("eval_in_constant_list(");
    REQUIRE(guard != std::string::npos);
    REQUIRE(lookup != std::string::npos);
    CHECK(guard < lookup);
  }
}

TEST_CASE(
  "nvrtc_codegen - a Materialization Boundary's Poison Mask is the Overflow Poison of its "
  "Register Value",
  "[expression_evaluator][nvrtc_codegen][poison_mask]")
{
  fake_table table;
  // The operations that poisoned the boundary's rows, in the kernel that computed its input.
  auto const nested_sum = make_binary(
    sirius::function_id::add, make_ref_typed(0, int_t), make_ref_typed(0, int_t), int_t);
  auto const nested_cast = make_cast(make_ref_typed(1, bigint_t), int_t, false);
  std::vector<sirius::nvrtc::overflow_site> const nested_sites{
    &nested_sum->get<sirius::ast::function_call>(), &nested_cast->get<sirius::ast::cast>()};

  // upper(c3), read as column 3: the nullable STRING column stands in for the evaluated boundary.
  auto make_boundary = [] {
    return make_unary_func(sirius::function_id::upper, make_ref_typed(3, varchar_t), varchar_t);
  };
  auto map_of = [&](ast_node const& boundary, bool poisoned) {
    sirius::nvrtc::boundary_column_map map;
    map.emplace(&boundary,
                sirius::nvrtc::boundary_column{
                  3, poisoned ? make_unread_poison(nested_sites) : sirius::nvrtc::poison_mask{}});
    return map;
  };

  SECTION("a boundary without poisoned rows is loaded as the column it is")
  {
    auto const boundary = make_boundary();
    auto const map      = map_of(*boundary, false);
    sirius::nvrtc::translation_context as_boundary(table.view, &map);
    auto const reg = as_boundary.produce(*boundary);
    sirius::nvrtc::translation_context as_column(table.view);
    (void)as_column.produce(*make_ref_typed(3, varchar_t));

    CHECK_FALSE(reg.can_overflow);
    CHECK(as_boundary.overflow_sites().empty());
    CHECK(as_boundary.body_code() == as_column.body_code());
    CHECK(parameter_names_of(as_boundary) == parameter_names_of(as_column));
    CHECK(parameter_names_of(as_boundary) ==
          std::vector<std::string>{"in_0_offsets", "in_0_chars", "in_0_mask", "in_0_bit_offset"});
  }

  SECTION("a poisoned boundary takes its mask as a parameter and reads the row's bit")
  {
    auto const boundary = make_boundary();
    auto const map      = map_of(*boundary, true);
    sirius::nvrtc::translation_context ctx(table.view, &map);
    auto const reg  = ctx.produce(*boundary);
    auto const body = ctx.body_code();

    CHECK(reg.can_overflow);
    CHECK(parameter_names_of(ctx) ==
          std::vector<std::string>{
            "in_0_offsets", "in_0_chars", "in_0_mask", "in_0_bit_offset", "in_0_poison"});
    // The mask covers the evaluator's rows, so the bit index is the row with no offset.
    CHECK(body.find("bool const v_0_poison = is_bit_set(in_0_poison, row);") != std::string::npos);
    CHECK(body.find("v_0_valid, v_0_poison};") != std::string::npos);
    CHECK(std::ranges::equal(ctx.overflow_sites(), nested_sites));
    CHECK(sirius::nvrtc::overflow_message(ctx.overflow_sites()) ==
          "[expression_evaluator]: Overflow in NVRTC evaluation of one of: INTEGER + INTEGER -> "
          "INTEGER; CAST(BIGINT AS INTEGER)");
  }

  SECTION("a poisoned fixed-width boundary carries the bit too")
  {
    // CAST(c3 AS BIGINT) is a boundary; column 1 (INT64, no nulls) stands in for it.
    auto const boundary = make_cast(make_ref_typed(3, varchar_t), bigint_t, false);
    sirius::nvrtc::boundary_column_map map;
    map.emplace(boundary.get(),
                sirius::nvrtc::boundary_column{1, make_unread_poison(nested_sites)});
    sirius::nvrtc::translation_context ctx(table.view, &map);
    CHECK(ctx.produce(*boundary).can_overflow);
    CHECK(ctx.body_code().find(
            "reg_val<int64_t> v_0{static_cast<int64_t>(in_0_data[row]), true, v_0_poison};") !=
          std::string::npos);
    CHECK(parameter_names_of(ctx) ==
          std::vector<std::string>{"in_0_data", "in_0_mask", "in_0_bit_offset", "in_0_poison"});
  }

  SECTION("TRY turns a poisoned boundary into NULL and forgets its sites")
  {
    auto upper     = make_boundary();
    auto const map = map_of(*upper, true);
    auto const expr =
      make_unary(sirius::ast::unary_op::kind::op_try,
                 make_unary_func(sirius::function_id::strlen, std::move(upper), bigint_t));
    sirius::nvrtc::translation_context ctx(table.view, &map);
    CHECK_FALSE(ctx.produce(*expr).can_overflow);
    CHECK(ctx.overflow_sites().empty());
  }

  SECTION("an AND evaluated as a value reads a poisoned boundary on every row")
  {
    // (c0 >= 5) AND (upper(c3) = 'X'): without poison, a later operand that reads a string is
    // skipped on the rows the earlier operands decide.
    auto upper     = make_boundary();
    auto const map = map_of(*upper, true);
    std::vector<std::unique_ptr<ast_node>> children;
    children.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(5)));
    children.push_back(
      make_cmp(sirius::comparison_type::equal, std::move(upper), make_str_const("X")));
    auto const pred = make_conj(sirius::ast::conjunction::kind::op_and, std::move(children));
    sirius::nvrtc::translation_context ctx(table.view, &map);
    CHECK(ctx.produce(*pred).can_overflow);
    auto const body = ctx.body_code();
    CHECK(body.find("condition_and_continues(") == std::string::npos);
    CHECK(body.find("kleene_and_may_change(") == std::string::npos);
  }
}

TEST_CASE(
  "nvrtc_codegen - the AND of a Filter Set drops Overflow Poison only after a filter that can "
  "overflow",
  "[expression_evaluator][nvrtc_codegen][sql_errors]")
{
  using sirius::nvrtc::operand_position;
  using sirius::nvrtc::optional_fragment;
  using kind = sirius::ast::conjunction::kind;
  fake_table const table;

  struct translation {
    std::string body;
    std::vector<optional_fragment> fragments;
    bool can_overflow;
  };
  auto const translate = [&](ast_node const& predicate, operand_position position) {
    sirius::nvrtc::translation_context ctx(table.view);
    auto const reg       = ctx.produce_at(predicate, position);
    auto const fragments = ctx.optional_fragments();
    return translation{ctx.body_code(), {fragments.begin(), fragments.end()}, reg.can_overflow};
  };
  auto const conjunction_of = [](kind op, auto... operands) {
    std::vector<std::unique_ptr<ast_node>> children;
    (children.push_back(std::move(operands)), ...);
    return make_conj(op, std::move(children));
  };
  // CAST(c1 AS INTEGER) = 100 can overflow; c0 < 2 only tests a fixed-width input; year(c6) = 1995
  // computes a value that cannot raise.
  auto const narrowed_is_100 = [] {
    return make_cmp(sirius::comparison_type::equal,
                    make_cast(make_ref_typed(1, bigint_t), int_t, false),
                    make_int_const(100));
  };
  auto const small_id = [] {
    return make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(2));
  };
  auto const year_is_1995 = [] {
    return make_cmp(sirius::comparison_type::equal,
                    make_unary_func(sirius::function_id::year, make_ref_typed(6, date_t), bigint_t),
                    make_bigint_const(1995));
  };
  std::vector<optional_fragment> const filter_set_fragment{optional_fragment::filter_set};

  SECTION("without a filter that can overflow before another, the kernel is the condition's")
  {
    for (auto const& predicate :
         {conjunction_of(kind::op_and, small_id(), year_is_1995()),
          conjunction_of(kind::op_and, small_id(), narrowed_is_100()),
          conjunction_of(kind::op_and, small_id(), year_is_1995(), narrowed_is_100()),
          narrowed_is_100()}) {
      auto const in_set = translate(*predicate, operand_position::filter_set);
      CHECK(in_set.body == translate(*predicate, operand_position::condition).body);
      CHECK(in_set.fragments.empty());
    }
  }

  SECTION("a filter after one that can overflow is joined by filter_set_and")
  {
    auto const predicate = conjunction_of(kind::op_and, narrowed_is_100(), small_id());
    auto const in_set    = translate(*predicate, operand_position::filter_set);
    CHECK(count_occurrences(in_set.body, "filter_set_and(") == 1);
    CHECK(count_occurrences(in_set.body, "eval_kleene_and(") == 0);
    // A test of a fixed-width input is cheaper to run than to skip.
    CHECK(count_occurrences(in_set.body, "if (") == 0);
    CHECK(in_set.can_overflow);
    CHECK(in_set.fragments == filter_set_fragment);

    // In a FILTER operator the same AND keeps the written order.
    auto const in_condition = translate(*predicate, operand_position::condition);
    CHECK(count_occurrences(in_condition.body, "filter_set_and(") == 0);
    CHECK(count_occurrences(in_condition.body, "eval_kleene_and(") == 1);
    CHECK(in_condition.fragments.empty());
  }

  SECTION("a later filter that computes a value or can raise skips the rows already excluded")
  {
    for (auto const& predicate :
         {conjunction_of(kind::op_and, narrowed_is_100(), year_is_1995()),
          conjunction_of(kind::op_and, narrowed_is_100(), narrowed_is_100())}) {
      auto const body = translate(*predicate, operand_position::filter_set).body;
      CHECK(count_occurrences(body, "if (!filter_set_excludes(") == 1);
      CHECK(count_occurrences(body, "if (") == 1);
      CHECK(count_occurrences(body, "filter_set_and(") == 1);
      CHECK(body.find("if (!filter_set_excludes(") < body.find("filter_set_and("));
    }
  }

  SECTION("an AND directly under the set's AND belongs to the set")
  {
    auto const nested_first = conjunction_of(
      kind::op_and, conjunction_of(kind::op_and, narrowed_is_100(), small_id()), small_id());
    auto const first_body = translate(*nested_first, operand_position::filter_set).body;
    CHECK(count_occurrences(first_body, "filter_set_and(") == 2);
    CHECK(count_occurrences(first_body, "eval_kleene_and(") == 0);

    auto const nested_last = conjunction_of(
      kind::op_and, small_id(), conjunction_of(kind::op_and, narrowed_is_100(), small_id()));
    auto const last_body = translate(*nested_last, operand_position::filter_set).body;
    // The inner AND drops its own poison; the outer one reaches it only where `c0 < 2` is TRUE.
    CHECK(count_occurrences(last_body, "filter_set_and(") == 1);
    CHECK(count_occurrences(last_body, "if (condition_and_continues(") == 1);
  }

  SECTION("an OR, and an AND under it, is one filter evaluated in its written order")
  {
    auto const or_root = conjunction_of(kind::op_or, narrowed_is_100(), small_id());
    CHECK(translate(*or_root, operand_position::filter_set).body ==
          translate(*or_root, operand_position::condition).body);

    // (c8 OR (CAST(c1 AS INTEGER) = 100 AND c0 < 2)) AND c0 < 2
    auto const or_operand =
      conjunction_of(kind::op_and,
                     conjunction_of(kind::op_or,
                                    make_ref_typed(8, bool_t),
                                    conjunction_of(kind::op_and, narrowed_is_100(), small_id())),
                     small_id());
    auto const body = translate(*or_operand, operand_position::filter_set).body;
    CHECK(count_occurrences(body, "eval_kleene_or(") == 1);
    CHECK(count_occurrences(body, "eval_kleene_and(") == 1);
    CHECK(count_occurrences(body, "filter_set_and(") == 1);
    CHECK(body.find("eval_kleene_and(") < body.find("filter_set_and("));
  }

  SECTION("the fragment defines the helpers, and the device runtime does not")
  {
    auto const fragment =
      sirius::nvrtc::nvrtc_optional_fragment_source(optional_fragment::filter_set);
    auto const runtime = sirius::nvrtc::nvrtc_device_runtime_source();
    for (std::string_view const helper : {"filter_set_excludes(", "filter_set_and("}) {
      CHECK(fragment.find(helper) != std::string_view::npos);
      CHECK(runtime.find(helper) == std::string_view::npos);
    }
  }
}
