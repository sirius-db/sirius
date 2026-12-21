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

// sirius
#include <expression_evaluator/ast_supported_types.hpp>
#include <expression_evaluator/date_cast.hpp>
#include <expression_evaluator/decimal_integer_cast.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/logical_type.hpp>
#include <helper/numeric_narrowing.hpp>
#include <helper/timestamp_semantics.hpp>
#include <sirius/exception.hpp>

// cudf
#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/reduction.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/memory_resource>

// standard library
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace sirius {
using evaluate_result = expression_evaluator::evaluate_result;

namespace {

cudf::ast::ast_operator cast_op_to_ast(sirius::type_id id)
{
  switch (id) {
    case sirius::type_id::UBIGINT: return cudf::ast::ast_operator::CAST_TO_UINT64;
    case sirius::type_id::BIGINT: return cudf::ast::ast_operator::CAST_TO_INT64;
    case sirius::type_id::DOUBLE: return cudf::ast::ast_operator::CAST_TO_FLOAT64;
    default:
      throw invalid_input_exception(
        "[cast_op_to_ast] unsupported CAST target type id={}; cuDF AST supports "
        "UBIGINT, BIGINT, DOUBLE.",
        static_cast<int>(id));
  }
}

// Largest power of ten an int128 holds is 10^38.
constexpr __int128_t power_of_ten(int32_t exponent)
{
  __int128_t result = 1;
  for (int32_t i = 0; i < exponent; ++i) {
    result *= 10;
  }
  return result;
}

// cuDF narrows a DECIMAL128 HUGEINT carrier by wrapping, where DuckDB's CAST raises an error and
// TRY_CAST returns NULL. Throw when any value lies outside @p target's SQL range so the query
// falls back to DuckDB, which gives its exact behavior. Wider targets need no check.
void require_hugeint_cast_in_range(cudf::column_view const& input,
                                   logical_type const& target,
                                   ::cuda::stream_ref stream,
                                   ::cuda::mr::device_resource_ref mr)
{
  __int128_t minimum = 0;
  __int128_t maximum = 0;
  switch (target.id()) {
    case type_id::TINYINT:
      minimum = std::numeric_limits<int8_t>::min();
      maximum = std::numeric_limits<int8_t>::max();
      break;
    case type_id::SMALLINT:
      minimum = std::numeric_limits<int16_t>::min();
      maximum = std::numeric_limits<int16_t>::max();
      break;
    case type_id::INTEGER:
      minimum = std::numeric_limits<int32_t>::min();
      maximum = std::numeric_limits<int32_t>::max();
      break;
    case type_id::BIGINT:
      minimum = std::numeric_limits<int64_t>::min();
      maximum = std::numeric_limits<int64_t>::max();
      break;
    case type_id::UTINYINT: maximum = std::numeric_limits<uint8_t>::max(); break;
    case type_id::USMALLINT: maximum = std::numeric_limits<uint16_t>::max(); break;
    case type_id::UINTEGER: maximum = std::numeric_limits<uint32_t>::max(); break;
    // UHUGEINT is carried as UINT64.
    case type_id::UBIGINT:
    case type_id::UHUGEINT: maximum = std::numeric_limits<uint64_t>::max(); break;
    case type_id::DECIMAL: {
      // |v| < 10^(p-s) also keeps the rescaled value within the target's p digits. At 38 digits
      // the bound still matters: HUGEINT reaches about 1.7 * 10^38.
      auto const digits = target.decimal_precision() - target.decimal_scale();
      maximum           = power_of_ten(digits) - 1;
      minimum           = -maximum;
      break;
    }
    default: return;
  }
  auto const range = compute_exact_numeric_range(input, stream, mr);
  // Empty and all-NULL columns have no values to overflow.
  if (!range) { return; }
  if (range->minimum < minimum || range->maximum > maximum) {
    throw not_implemented_exception(
      "[expression_evaluator:cast] HUGEINT value out of range for {}; falling back to DuckDB",
      target.to_string());
  }
}

/// The bits of the integer type @p type that hold a magnitude: all but the sign bit of a signed
/// type.
int magnitude_bits(cudf::data_type type)
{
  return static_cast<int>(cudf::size_of(type)) * 8 - (cudf::is_signed(type) ? 1 : 0);
}

/// Whether every value of the integer type @p source is a value of the integer type @p target.
bool holds_every_value(cudf::data_type source, cudf::data_type target)
{
  if (cudf::is_boolean(source)) { return true; }
  if (cudf::is_signed(source) && cudf::is_unsigned(target)) { return false; }
  return magnitude_bits(source) <= magnitude_bits(target);
}

/// Whether @p type is an integer type that its GPU column holds in full, so a cast into it can
/// check DuckDB's range. HUGEINT has a DECIMAL128 carrier, and UHUGEINT a UINT64 carrier that
/// holds only a part of its range.
bool has_checked_integer_range(logical_type const& type)
{
  switch (type.id()) {
    case type_id::TINYINT:
    case type_id::SMALLINT:
    case type_id::INTEGER:
    case type_id::BIGINT:
    case type_id::UTINYINT:
    case type_id::USMALLINT:
    case type_id::UINTEGER:
    case type_id::UBIGINT: return true;
    default: return false;
  }
}

/**
 * @brief Casts @p input to the integer type @p target with DuckDB's range check: where a value
 * lies outside @p target, TRY_CAST returns NULL for the row and CAST throws
 * invalid_input_exception. Synchronizes the stream for a CAST that a value can fail.
 *
 * `cudf::cast` alone wraps such a value. With fallback enabled, runtime CPU replay then lets
 * DuckDB raise its own error, or none for a row it does not evaluate.
 *
 * @param input An integer column, or a floating-point column already rounded to integers.
 * @param target A type has_checked_integer_range() accepts.
 */
std::unique_ptr<cudf::column> cast_to_integer(cudf::column_view const& input,
                                              logical_type const& target,
                                              bool try_cast,
                                              ::cuda::stream_ref stream,
                                              ::cuda::mr::device_resource_ref mr)
{
  auto const type = sirius::require_cudf_type(target);
  if (input.is_empty() ||
      (cudf::is_integral(input.type()) && holds_every_value(input.type(), type))) {
    return cudf::cast(input, type, stream, mr);
  }

  // The target holds [-2^bits, 2^bits - 1] when signed and [0, 2^bits - 1] when not.
  auto const bits      = magnitude_bits(type);
  auto const is_signed = cudf::is_signed(type);
  auto const boolean   = cudf::data_type{cudf::type_id::BOOL8};
  // NULL where the input is NULL.
  std::unique_ptr<cudf::column> in_range;
  auto const require = [&](cudf::binary_operator op, cudf::scalar const& bound) {
    auto holds = cudf::binary_operation(input, bound, op, boolean, stream, mr);
    in_range   = in_range ? cudf::binary_operation(in_range->view(),
                                                 holds->view(),
                                                 cudf::binary_operator::LOGICAL_AND,
                                                 boolean,
                                                 stream,
                                                 mr)
                          : std::move(holds);
  };
  // Each bound is compared in a 64-bit type of the input's kind, which holds it and every input
  // value exactly.
  if (cudf::is_floating_point(input.type())) {
    // 2^bits is a double. NaN compares false, so it is out of range.
    auto const end = std::ldexp(1.0, bits);
    require(cudf::binary_operator::LESS, cudf::numeric_scalar<double>(end, true, stream, mr));
    require(cudf::binary_operator::GREATER_EQUAL,
            cudf::numeric_scalar<double>(is_signed ? -end : 0.0, true, stream, mr));
  } else if (cudf::is_unsigned(input.type())) {
    // An unsigned input has no value below a minimum. UBIGINT holds every unsigned value, so that
    // cast returned above and bits is below 64.
    require(cudf::binary_operator::LESS_EQUAL,
            cudf::numeric_scalar<uint64_t>((uint64_t{1} << bits) - 1, true, stream, mr));
  } else {
    // BIGINT holds every signed value, so that cast returned above. No signed value lies above
    // UBIGINT's maximum.
    if (bits < 63) {
      require(cudf::binary_operator::LESS_EQUAL,
              cudf::numeric_scalar<int64_t>((int64_t{1} << bits) - 1, true, stream, mr));
    }
    require(cudf::binary_operator::GREATER_EQUAL,
            cudf::numeric_scalar<int64_t>(is_signed ? -(int64_t{1} << bits) : 0, true, stream, mr));
  }

  if (try_cast) {
    auto const narrowed = cudf::cast(input, type, stream, mr);
    auto const null     = cudf::make_default_constructed_scalar(type, stream, mr);
    return cudf::copy_if_else(narrowed->view(), *null, in_range->view(), stream, mr);
  }
  auto const all = cudf::reduce(
    in_range->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(), boolean, stream, mr);
  auto const& fits = static_cast<cudf::numeric_scalar<bool> const&>(*all);
  // An invalid result: no valid row.
  if (fits.is_valid(stream) && !fits.value(stream)) {
    throw invalid_input_exception("Value out of range for a cast to {}", target.to_string());
  }
  return cudf::cast(input, type, stream, mr);
}

// A finite DOUBLE may round to a finite FLOAT with precision loss, but must not silently
// become infinity. Existing infinities and NaNs are valid floating-point values. Keep this
// check in agreement with NVRTC's eval_cast_float_to_float.
std::unique_ptr<cudf::column> cast_to_float32(cudf::column_view const& input,
                                              bool try_cast,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  const auto type = cudf::data_type{cudf::type_id::FLOAT32};
  auto result     = cudf::cast(input, type, stream, mr);
  if (input.is_empty()) return result;
  const auto boolean  = cudf::data_type{cudf::type_id::BOOL8};
  auto absolute_input = cudf::unary_operation(input, cudf::unary_operator::ABS, stream, mr);
  auto absolute_result =
    cudf::unary_operation(result->view(), cudf::unary_operator::ABS, stream, mr);
  auto was_not_infinity = cudf::binary_operation(
    absolute_input->view(),
    cudf::numeric_scalar<double>(std::numeric_limits<double>::infinity(), true, stream, mr),
    cudf::binary_operator::NOT_EQUAL,
    boolean,
    stream,
    mr);
  auto became_infinity = cudf::binary_operation(
    absolute_result->view(),
    cudf::numeric_scalar<float>(std::numeric_limits<float>::infinity(), true, stream, mr),
    cudf::binary_operator::EQUAL,
    boolean,
    stream,
    mr);
  auto overflow = cudf::binary_operation(was_not_infinity->view(),
                                         became_infinity->view(),
                                         cudf::binary_operator::LOGICAL_AND,
                                         boolean,
                                         stream,
                                         mr);
  if (try_cast) {
    auto valid = cudf::unary_operation(overflow->view(), cudf::unary_operator::NOT, stream, mr);
    auto null  = cudf::make_default_constructed_scalar(type, stream, mr);
    return cudf::copy_if_else(result->view(), *null, valid->view(), stream, mr);
  }
  auto any = cudf::reduce(
    overflow->view(), *cudf::make_any_aggregation<cudf::reduce_aggregation>(), boolean, stream, mr);
  const auto& failed = static_cast<const cudf::numeric_scalar<bool>&>(*any);
  if (failed.is_valid(stream) && failed.value(stream)) {
    throw invalid_input_exception("Value out of range for a cast to FLOAT");
  }
  return result;
}

}  // namespace

evaluate_result expression_evaluator::evaluate(sirius::ast::cast const& alt, evaluation_mode mode)
{
  auto const ast_supported = ast_supports_cast(alt.child->return_type(), alt.target_type);

  auto const ast_op_count = alt.cudf_ast_op_count();

  // Carrier restores must reach the materialized branch, the only path authorized to use the
  // physical representation tunnel. Semantic casts may use the cuDF AST path.
  if (ast_supported && alt.kind == sirius::ast::cast_kind::semantic &&
      is_cudf_ast_strategy(_policy.strategy) && joins_ast(ast_op_count, mode)) {
    auto child            = evaluate(*alt.child, evaluation_mode::AST);
    auto const& cast_expr = _ast_tree.emplace<cudf::ast::operation>(
      cast_op_to_ast(alt.target_type.id()), child.get_expr());

    if (mode == evaluation_mode::AST) {
      //===----------1: AST Mode----------===//
      return evaluate_result(compose(cast_expr, {&child}));
    }
    //===----------2: MATERIALIZE Mode, evaluate node with AST----------===//
    auto result_column = evaluate_ast(cast_expr);

    release_temporaries({&child});
    return evaluate_result(std::move(result_column));
  }

  //===----------3: MATERIALIZE Mode, evaluate node with unary/binary ops----------===//
  auto const return_type = sirius::require_cudf_type(alt.target_type);
  auto child             = evaluate(*alt.child, evaluation_mode::MATERIALIZE);
  if (child.is_scalar()) {
    child = evaluate_result(
      cudf::make_column_from_scalar(child.get_scalar(), _input_table.num_rows(), _stream, _mr));
  }
  auto const input = child.get_column_view();
  std::unique_ptr<cudf::column> result_column;
  if (alt.kind == sirius::ast::cast_kind::carrier_restore) {
    // A dictionary carrier is a hint: the batch may already hold the restored STRING form.
    if (input.type() == return_type) { return child; }
    // Only planner-certified carrier restoration may tunnel through the representation.
    result_column = sirius::cast_through_rep(input, return_type, _stream, _mr);
  } else if (alt.child->return_type().is_decimal() && alt.target_type.is_integer()) {
    result_column = cast_decimal_to_integer(input, alt.target_type, alt.try_cast, _stream, _mr);
  } else if (return_type.id() == cudf::type_id::STRING &&
             cudf::is_integral_not_bool(input.type())) {
    result_column = cudf::strings::from_integers(input, _stream, _mr);
  } else if (return_type.id() == cudf::type_id::STRING &&
             alt.child->return_type().id() == type_id::HUGEINT) {
    // HUGEINT's carrier is DECIMAL128 with scale 0, which formats as a plain integer.
    result_column = cudf::strings::from_fixed_point(input, _stream, _mr);
  } else if (input.type().id() == cudf::type_id::TIMESTAMP_DAYS &&
             (return_type.id() == cudf::type_id::TIMESTAMP_SECONDS ||
              return_type.id() == cudf::type_id::TIMESTAMP_MILLISECONDS ||
              return_type.id() == cudf::type_id::TIMESTAMP_MICROSECONDS ||
              return_type.id() == cudf::type_id::TIMESTAMP_NANOSECONDS)) {
    result_column = cast_date_to_timestamp(input, return_type, alt.try_cast, _stream, _mr);
  } else if (temporal::has_checked_timestamp_cast(input.type(), return_type)) {
    // Carrier restores were handled above; only semantic casts reach this branch.
    result_column = temporal::cast_timestamp_checked(input, return_type, _stream, _mr);
  } else if (input.type().id() == cudf::type_id::FLOAT64 &&
             return_type.id() == cudf::type_id::FLOAT32) {
    result_column = cast_to_float32(input, alt.try_cast, _stream, _mr);
  } else if (cudf::is_floating_point(input.type()) && cudf::is_integral(return_type) &&
             !cudf::is_boolean(return_type)) {
    // DuckDB rounds FLOAT/DOUBLE to the nearest integer (ties to even) before the range check;
    // cudf::cast alone would truncate toward zero.
    auto const rounded = cudf::round(input, 0, cudf::rounding_method::HALF_EVEN, _stream, _mr);
    result_column =
      has_checked_integer_range(alt.target_type)
        ? cast_to_integer(rounded->view(), alt.target_type, alt.try_cast, _stream, _mr)
        : cudf::cast(rounded->view(), return_type, _stream, _mr);
  } else if (has_checked_integer_range(alt.target_type) && cudf::is_integral(input.type())) {
    // cudf::cast wraps a value outside the target.
    result_column = cast_to_integer(input, alt.target_type, alt.try_cast, _stream, _mr);
  } else {
    if (alt.child->return_type().id() == type_id::HUGEINT) {
      require_hugeint_cast_in_range(input, alt.target_type, _stream, _mr);
    }
    result_column = cudf::cast(input, return_type, _stream, _mr);
  }
  if (mode == evaluation_mode::AST) {
    // The parent is executing in AST mode, so add the materialized result to the AST tree.
    return materialize_as_ast_column(std::move(result_column));
  }
  return evaluate_result(std::move(result_column));
}

}  // namespace sirius
