// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Context-free construction and inspection of immutable physical plans.
 */
#pragma once
#include <sirius-c/plan/plan.h>
#include <sirius/schema.hpp>

#include <concepts>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sirius {
class Bindings;
class Context;
class PrepareOptions;
class PreparedPlan;

/// Predicate operator for Expression::compare(). Values may be copied between threads.
/// @code{.cpp}
/// auto predicate = id->compare(sirius::Comparison::greater, *ten);
/// @endcode
enum class Comparison : sirius_comparison {
  equal         = SIRIUS_COMPARISON_EQUAL,
  not_equal     = SIRIUS_COMPARISON_NOT_EQUAL,
  less          = SIRIUS_COMPARISON_LESS,
  less_equal    = SIRIUS_COMPARISON_LESS_EQUAL,
  greater       = SIRIUS_COMPARISON_GREATER,
  greater_equal = SIRIUS_COMPARISON_GREATER_EQUAL,
};
/// Operator returned by PlanNode::kind(). Values may be copied between threads.
/// @code{.cpp}
/// bool is_scan = scan->kind() == sirius::PlanNodeKind::parquet_scan;
/// @endcode
enum class PlanNodeKind : sirius_plan_node_kind {
  parquet_scan     = SIRIUS_NODE_PARQUET_SCAN,
  filter           = SIRIUS_NODE_FILTER,
  aggregate        = SIRIUS_NODE_AGGREGATE,
  project          = SIRIUS_NODE_PROJECT,
  sort             = SIRIUS_NODE_SORT,
  top_n            = SIRIUS_NODE_TOP_N,
  hash_join        = SIRIUS_NODE_HASH_JOIN,
  nested_loop_join = SIRIUS_NODE_NESTED_LOOP_JOIN,
 output = SIRIUS_NODE_OUTPUT
};

/// Aggregate function of a Measure. Values may be copied between threads.
/// @code{.cpp}
/// auto function = sirius::AggregateFunction::count_star;
/// @endcode
enum class AggregateFunction : sirius_aggregate_function {
  count_star = SIRIUS_AGGREGATE_COUNT_STAR,
  sum        = SIRIUS_AGGREGATE_SUM,
  avg        = SIRIUS_AGGREGATE_AVG,
  min        = SIRIUS_AGGREGATE_MIN,
  max        = SIRIUS_AGGREGATE_MAX,
  count      = SIRIUS_AGGREGATE_COUNT  ///< Of the values of a column that are not NULL.
};
/// What Relation::aggregate() computes from its input: single, the only phase, computes the
/// final value of each measure from the rows of the input.
/// @code{.cpp}
/// auto phase = sirius::AggregatePhase::single;
/// @endcode
enum class AggregatePhase : sirius_aggregate_phase { single = SIRIUS_AGGREGATE_SINGLE };
/// The rows PlanNode::hash_join() returns: inner gives the pairs of rows with equal keys,
/// left_semi each probe row that has a match in the build input, one time, left, a left outer
/// join, each probe row with each of its matches, or one time with NULL build columns if it has
/// none, right_semi each build row that has a match in the probe input, one time, right_anti
/// each build row that has none, null_aware_left_anti, SQL's NOT IN, each probe row that has no
/// match in the build input, or no row if a build key is NULL, and right, a right outer join,
/// each build row with each of its matches, or one time with NULL probe columns if it has none.
/// @code{.cpp}
/// auto type = sirius::JoinType::left_semi;
/// @endcode
enum class JoinType : sirius_join_type {
  inner                = SIRIUS_JOIN_INNER,
  left_semi            = SIRIUS_JOIN_LEFT_SEMI,
  left                 = SIRIUS_JOIN_LEFT,
  right_semi           = SIRIUS_JOIN_RIGHT_SEMI,
  right_anti           = SIRIUS_JOIN_RIGHT_ANTI,
  null_aware_left_anti = SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI,
  right                = SIRIUS_JOIN_RIGHT
};
/// One aggregate measure. count_star counts rows, ignores the column and is Int64. Every other
/// function reads the input column:
/// - count counts the values that are not NULL, of a column of any type, and is Int64.
/// - min and max give the least and the greatest value of a column of any type, where false is
///   less than true, and have the column's type. What they give over a Float32 or Float64 column
///   that holds NaN is not specified yet.
/// - sum adds the values of an Int32, Int64, Float32 or Float64 column. Integer inputs produce
///   Int64; floating-point inputs produce Float64. A sum of integers that does not fit in Int64
///   fails the query; a selector of the overflow behaviour is a later addition.
/// - avg gives the mean of an Int32, Int64, Float32 or Float64 column and is Float64.
/// @code{.cpp}
/// sirius::Measure count{sirius::AggregateFunction::count_star, 0, "cnt"};
/// @endcode
struct Measure {
  AggregateFunction function{AggregateFunction::count_star};  ///< What to compute.
  std::size_t column{};                                       ///< Zero-based input column.
  std::string name;                                           ///< Output column name.
};
/// Direction of a SortKey. Values may be copied between threads.
/// @code{.cpp}
/// auto direction = sirius::SortDirection::descending;
/// @endcode
enum class SortDirection : sirius_sort_direction {
  ascending  = SIRIUS_SORT_ASCENDING,  ///< Least value first.
  descending = SIRIUS_SORT_DESCENDING  ///< Greatest value first.
};
/// Where the NULLs of a SortKey go. Values may be copied between threads.
/// @code{.cpp}
/// auto nulls = sirius::NullOrder::first;
/// @endcode
enum class NullOrder : sirius_null_order {
  last  = SIRIUS_NULLS_LAST,  ///< NULLs after every value.
  first = SIRIUS_NULLS_FIRST  ///< NULLs before every value.
};
/// One key of Relation::sort() or Relation::top_n(): an input column, its direction, and where
/// its NULLs go.
/// @code{.cpp}
/// sirius::SortKey key{0, sirius::SortDirection::descending};
/// @endcode
struct SortKey {
  std::size_t column{};                               ///< Zero-based input column.
  SortDirection direction{SortDirection::ascending};  ///< Least or greatest value first.
  NullOrder nulls{NullOrder::last};                   ///< NULLs after or before every value.
};
/// What the scan end of a runtime filter waits for: never, where the scan starts at once and
/// applies the filter to what it reads after the filter arrives, or build, where the scan
/// produces no row before the hash join that builds the filter has its build input complete.
/// @code{.cpp}
/// auto wait = sirius::FilterWait::build;
/// @endcode
enum class FilterWait : sirius_filter_wait {
  never = SIRIUS_FILTER_WAIT_NEVER,
  build = SIRIUS_FILTER_WAIT_BUILD
};
/// One end of a runtime filter. The host chooses the id. On a hash join the column is a position
/// in the key lists, and the filter holds the build input's values of that key. The wait is
/// stated on the scan end; a hash join's is never.
/// @code{.cpp}
/// sirius::RuntimeFilter built{7, 0};
/// @endcode
struct RuntimeFilter {
  std::uint32_t id{};                   ///< Names the filter.
  std::size_t column{};                 ///< Position in a join's key lists.
  FilterWait wait = FilterWait::never;  ///< What the scan end waits for.
};
/// The options of PlanNode::hash_join(): the runtime filters the join builds.
/// @code{.cpp}
/// sirius::RuntimeFilter filters[] = {{7, 0}};
/// sirius::JoinOptions options{.filters = filters};
/// @endcode
struct JoinOptions {
  std::span<const RuntimeFilter> filters{};  ///< Borrowed for the call.
};

struct CaseBranch;
/** @brief A typed expression retaining its input scope and children.
 * @par Errors
 * Construction returns ErrorCode::allocation_failure if allocation fails and
 * ErrorCode::internal_error for unexpected native failures.
 * @see @ref cpp_plan_construction "Construct a physical plan" for a complete example.
 * @par Thread safety
 * Copies share immutable storage. Concurrent const operations and copying are safe
 * while the source is alive. Assignment and destruction require exclusive access
 * to that wrapper. Copies can be transferred and released on any thread.
 */
class Expression {
 public:
  /// Share ownership of the same immutable object.
  /// @code{.cpp}
  /// sirius::Expression copy = *id;
  /// @endcode
  Expression(const Expression& other) noexcept : handle_(other.handle_)
  {
    sirius_expression_retain(handle_);
  }
  /// Replace this reference with another owning reference.
  /// @code{.cpp}
  /// copy = *id;
  /// @endcode
  Expression& operator=(const Expression& other) noexcept
  {
    sirius_expression_retain(other.handle_);
    sirius_expression_release(handle_);
    handle_ = other.handle_;
    return *this;
  }
  /// Release this owning reference.
  /// @code{.cpp}
  /// { auto copy = *id; }
  /// @endcode
  ~Expression() noexcept { sirius_expression_release(handle_); }

  /// Create a non-null signed 64-bit literal usable with any input node.
  /// @code{.cpp}
  /// auto ten = sirius::Expression::literal_int64(10);
  /// if (!ten) return std::unexpected(ten.error());
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_int64(std::int64_t value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_int64(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Int64 literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_int64(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_int64(
    std::optional<std::int64_t> value) noexcept
  {
    return value ? literal_int64(*value) : literal_null(DataType::int64);
  }

  /// Create a non-null signed 32-bit literal usable with any input node.
  /// @code{.cpp}
  /// auto zero = sirius::Expression::literal_int32(0);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_int32(std::int32_t value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_int32(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Int32 literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_int32(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_int32(
    std::optional<std::int32_t> value) noexcept
  {
    return value ? literal_int32(*value) : literal_null(DataType::int32);
  }

  /// Create a non-null boolean literal usable with any input node.
  /// @code{.cpp}
  /// auto enabled = sirius::Expression::literal_boolean(true);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_boolean(bool value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_boolean(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Boolean literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_boolean(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_boolean(
    std::optional<bool> value) noexcept
  {
    return value ? literal_boolean(*value) : literal_null(DataType::boolean);
  }

  /// Create a non-null Float64 literal with no input scope. Every value is accepted, also an
  /// infinity and NaN; compare() states their order.
  /// @code{.cpp}
  /// auto half = sirius::Expression::literal_float64(0.5);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_float64(double value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_float64(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Float64 literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_float64(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_float64(
    std::optional<double> value) noexcept
  {
    return value ? literal_float64(*value) : literal_null(DataType::float64);
  }

  /// Create a non-null IEEE 754 binary32 literal, including infinity and NaN.
  /// @code{.cpp}
  /// auto half = sirius::Expression::literal_float32(0.5f);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_float32(float value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_float32(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Float32 literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_float32(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_float32(
    std::optional<float> value) noexcept
  {
    return value ? literal_float32(*value) : literal_null(DataType::float32);
  }

  /// Create a non-null Date32 literal with no input scope: days since 1970-01-01.
  /// @code{.cpp}
  /// auto day = sirius::Expression::literal_date32(8766);  // 1994-01-01
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_date32(std::int32_t days) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_date32(days, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a typed Date32 literal from an optional value; std::nullopt gives a NULL of that type.
  /// Engaged values use the same validation as the non-optional overload.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_date32(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_date32(
    std::optional<std::int32_t> value) noexcept
  {
    return value ? literal_date32(*value) : literal_null(DataType::date32);
  }

  /// Create a non-null String literal with no input scope. The literal owns a copy of the
  /// text, which is UTF-8 without NUL.
  /// @code{.cpp}
  /// auto mode = sirius::Expression::literal_string("MAIL");
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_string(
    std::string_view text) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_literal_string(text.data(), text.size(), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Create a String literal from an optional owned string or string view. An engaged value,
  /// including an empty string, is copied and validated as UTF-8 without NUL. An empty optional
  /// gives a String NULL. The optional overload is constrained so existing string literals,
  /// std::string and std::string_view calls keep selecting the non-optional constructor.
  /// @code{.cpp}
  /// auto mode = sirius::Expression::literal_string(std::optional<std::string>{"MAIL"});
  /// @endcode
  template <class Text>
    requires(std::same_as<Text, std::string> || std::same_as<Text, std::string_view>)
  [[nodiscard]] static std::expected<Expression, Error> literal_string(
    const std::optional<Text>& text) noexcept
  {
    return text ? literal_string(std::string_view(*text)) : literal_null(DataType::string);
  }

  /// Create a String NULL while retaining the typed constructor spelling.
  /// @code{.cpp}
  /// auto missing = sirius::Expression::literal_string(std::nullopt);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_string(std::nullopt_t) noexcept
  {
    return literal_null(DataType::string);
  }

  /// Create a NULL literal of a stated type with no input scope, as the choice of a case_()
  /// that gives no value.
  /// @code{.cpp}
  /// auto none = sirius::Expression::literal_null(sirius::DataType::int64);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_null(DataType type) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_literal_null(static_cast<sirius_data_type>(type), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// SQL three-valued AND of this Boolean expression and another of a compatible scope.
  /// @code{.cpp}
  /// auto both = first->and_(*second);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> and_(const Expression& right) const noexcept
  {
    const Expression operands[] = {*this, right};
    return logical(SIRIUS_LOGICAL_AND, operands);
  }

  /// SQL three-valued AND of two or more Boolean expressions of compatible scopes. The result
  /// is one level deeper than its deepest operand, whatever their number.
  /// @code{.cpp}
  /// const sirius::Expression operands[] = {*first, *second, *third};
  /// auto all = sirius::Expression::and_(operands);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> and_(
    std::span<const Expression> operands) noexcept
  {
    return logical(SIRIUS_LOGICAL_AND, operands);
  }

  /// SQL three-valued OR of this Boolean expression and another of a compatible scope.
  /// @code{.cpp}
  /// auto either = first->or_(*second);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> or_(const Expression& right) const noexcept
  {
    const Expression operands[] = {*this, right};
    return logical(SIRIUS_LOGICAL_OR, operands);
  }

  /// SQL three-valued OR of two or more Boolean expressions of compatible scopes. The result
  /// is one level deeper than its deepest operand, whatever their number.
  /// @code{.cpp}
  /// const sirius::Expression operands[] = {*first, *second, *third};
  /// auto any = sirius::Expression::or_(operands);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> or_(
    std::span<const Expression> operands) noexcept
  {
    return logical(SIRIUS_LOGICAL_OR, operands);
  }

  /// This Boolean expression's choice between two expressions of one type: @p then where it
  /// is true, @p otherwise where it is false or NULL.
  /// @code{.cpp}
  /// auto urgent = is_urgent->case_(*one, *zero);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> case_(const Expression& then,
                                                       const Expression& otherwise) const noexcept
  {
    const sirius_case_branch branch{handle_, then.handle_};
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status = sirius_expression_case(&branch, 1, otherwise.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// The choice between expressions of one type: the value of the first of one or more
  /// @p branches whose condition is true, and @p otherwise where no condition is true. The
  /// result is one level deeper than the deepest of the conditions, the values and
  /// @p otherwise, whatever the number of branches.
  /// @code{.cpp}
  /// const sirius::CaseBranch branches[] = {{*is_urgent, *two}, {*is_high, *one}};
  /// auto priority = sirius::Expression::case_(branches, *zero);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> case_(std::span<const CaseBranch> branches,
                                                              const Expression& otherwise) noexcept;

  /// The sum of this expression and another of the same type, Int64 or Float64. Operands are
  /// not coerced; other types return ErrorCode::invalid_argument. The result of an Int64 sum,
  /// difference or product that does not fit in Int64 is not specified yet.
  /// @code{.cpp}
  /// auto total = length->add(*margin);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> add(const Expression& right) const noexcept
  {
    return binary(SIRIUS_BINARY_ADD, right);
  }

  /// This expression minus another of the same type, Int64 or Float64.
  /// @code{.cpp}
  /// auto rest = whole->sub(*part);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> sub(const Expression& right) const noexcept
  {
    return binary(SIRIUS_BINARY_SUBTRACT, right);
  }

  /// The product of this expression and another of the same type, Int64 or Float64.
  /// @code{.cpp}
  /// auto area = width->mul(*height);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> mul(const Expression& right) const noexcept
  {
    return binary(SIRIUS_BINARY_MULTIPLY, right);
  }

  /// This Float64 expression divided by another. Int64 operands return
  /// ErrorCode::invalid_argument. A zero divisor gives an infinity or NaN, not NULL.
  /// @code{.cpp}
  /// auto ratio = part->div(*whole);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> div(const Expression& right) const noexcept
  {
    return binary(SIRIUS_BINARY_DIVIDE, right);
  }

  /// Whether this expression, of any type, is not NULL: a Boolean that is never NULL.
  /// @code{.cpp}
  /// auto present = key->is_not_null();
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> is_not_null() const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_is_not_null(handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Whether this expression, of any type, is NULL: a Boolean that is never NULL.
  /// @code{.cpp}
  /// auto missing = count->is_null();
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> is_null() const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_is_null(handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// The opposite of this Boolean expression, NULL where this expression is NULL: over a
  /// `like` call, a NOT LIKE.
  /// @code{.cpp}
  /// auto plain = special->not_();
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> not_() const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_not(handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Convert between distinct Boolean, Int32, Int64, Float32 and Float64 types, preserving NULL.
  /// Floating-to-integer casts round ties to even before checking range. Integer narrowing
  /// and finite Float64-to-Float32 overflow fail at execution, rather than wrapping or
  /// producing NULL. Floating-point precision loss is allowed. Boolean converts to 0 or 1;
  /// numeric converts to false only for zero, including either signed floating zero.
  /// See sirius_expression_cast() for the full rounding, nonfinite and underflow contract.
  /// Any other pair of types returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto available = availqty->cast(sirius::DataType::float64);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> cast(DataType type) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_cast(handle_, static_cast<sirius_data_type>(type), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Call a builtin function by name. `like` takes a String expression and a String literal
  /// that is not NULL, its pattern, where `%` is any run of characters and `_` is one
  /// character, and gives a Boolean. `year` takes a Date32 expression and gives an Int64.
  /// `substring` takes a String expression and two Int32 literals, a start of at least 1 and a
  /// length of at least 0, and gives a String. The result is nullable as the first argument
  /// is, and belongs to its input node. An unknown name, another argument count or type, or
  /// an expression where a literal is required returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// const sirius::Expression arguments[] = {*type, *pattern};
  /// auto promo = sirius::Expression::call("like", arguments);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> call(
    std::string_view name, std::span<const Expression> arguments) noexcept
  {
    try {
      std::vector<const sirius_expression*> handles;
      handles.reserve(arguments.size());
      for (const auto& argument : arguments)
        handles.push_back(argument.handle_);
      sirius_expression* result = nullptr;
      sirius_error* diagnostic  = nullptr;
      const auto status         = sirius_expression_call(
        name.data(), name.size(), handles.data(), handles.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Expression(result);
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Compare two expressions of the same type. Int64, Int32, Float64, Date32 and String
  /// support all comparisons, strings by byte order. Booleans support equality and
  /// inequality. A Float64 NaN is equal to NaN and greater than every other value, and -0.0
  /// is equal to 0.0. A NULL operand gives a NULL result.
  /// Column references on both sides must come from the same input node. Literals
  /// can be used on either side. An incompatible type, operator, or input node, or
  /// an expression tree deeper than 256 levels, returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto predicate = id->compare(sirius::Comparison::greater, *ten);
  /// if (!predicate) return std::unexpected(predicate.error());
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> compare(Comparison op,
                                                         const Expression& right) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_compare(
      handle_, static_cast<sirius_comparison>(op), right.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Return the result type.
  /// @code{.cpp}
  /// auto type = id->type();
  /// @endcode
  [[nodiscard]] DataType type() const noexcept
  {
    return static_cast<DataType>(sirius_expression_type(handle_));
  }
  /// Return whether the result admits nulls.
  /// @code{.cpp}
  /// auto nullable = id->nullable();
  /// @endcode
  [[nodiscard]] bool nullable() const noexcept { return sirius_expression_nullable(handle_) != 0; }

 private:
  [[nodiscard]] static std::expected<Expression, Error> logical(
    sirius_logical op, std::span<const Expression> operands) noexcept
  {
    try {
      std::vector<const sirius_expression*> handles;
      handles.reserve(operands.size());
      for (const auto& operand : operands)
        handles.push_back(operand.handle_);
      sirius_expression* result = nullptr;
      sirius_error* diagnostic  = nullptr;
      const auto status =
        sirius_expression_logical(op, handles.data(), handles.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Expression(result);
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }
  [[nodiscard]] std::expected<Expression, Error> binary(sirius_binary_operator op,
                                                        const Expression& right) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status = sirius_expression_binary(handle_, op, right.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }
  explicit Expression(sirius_expression* owned) noexcept : handle_(owned) {}
  sirius_expression* handle_;
  friend class Relation;
};
/// One branch of Expression::case_(): @p value where the Boolean @p condition is true.
/// @code{.cpp}
/// sirius::CaseBranch urgent{*is_urgent, *two};
/// @endcode
struct CaseBranch {
  Expression condition;
  Expression value;
};
inline std::expected<Expression, Error> Expression::case_(std::span<const CaseBranch> branches,
                                                          const Expression& otherwise) noexcept
{
  try {
    std::vector<sirius_case_branch> handles;
    handles.reserve(branches.size());
    for (const auto& branch : branches)
      handles.push_back({branch.condition.handle_, branch.value.handle_});
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_case(
      handles.data(), handles.size(), otherwise.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  } catch (const std::bad_alloc&) {
    return std::unexpected(Error{ErrorCode::allocation_failure, {}});
  } catch (const std::length_error&) {
    return std::unexpected(Error{ErrorCode::invalid_argument, {}});
  }
}
/// One output column of Relation::project(): its name and the expression that computes it.
/// @code{.cpp}
/// sirius::NamedExpression column{"area", *area};
/// @endcode
struct NamedExpression {
  std::string name;       ///< Output column name.
  Expression expression;  ///< Computed over the projected node's columns.
};
/** @brief An immutable physical operator retaining its schema, input, and predicate.
 * @par Errors
 * Construction returns ErrorCode::allocation_failure if allocation fails and
 * ErrorCode::internal_error for unexpected native failures.
 * @see @ref cpp_plan_construction "Construct a physical plan" for a complete example.
 * @par Thread safety
 * Copies share immutable storage. Concurrent const operations and copying are safe
 * while the source is alive. Assignment and destruction require exclusive access
 * to that wrapper. Copies can be transferred and released on any thread.
 */
class PlanNode {
 public:
  /// Share ownership of the same immutable object.
  /// @code{.cpp}
  /// sirius::PlanNode copy = scan->node();
  /// @endcode
  PlanNode(const PlanNode& other) noexcept : handle_(other.handle_)
  {
    sirius_plan_node_retain(handle_);
  }
  /// Replace this reference with another owning reference.
  /// @code{.cpp}
  /// copy = *scan;
  /// @endcode
  PlanNode& operator=(const PlanNode& other) noexcept
  {
    sirius_plan_node_retain(other.handle_);
    sirius_plan_node_release(handle_);
    handle_ = other.handle_;
    return *this;
  }
  /// Release this owning reference.
  /// @code{.cpp}
  /// { auto copy = *scan; }
  /// @endcode
  ~PlanNode() noexcept { sirius_plan_node_release(handle_); }

  /// Return the operator kind.
  /// @code{.cpp}
  /// auto kind = scan->kind();
  /// @endcode
  [[nodiscard]] PlanNodeKind kind() const noexcept
  {
    return static_cast<PlanNodeKind>(sirius_plan_node_get_kind(handle_));
  }
  /// Share ownership of the output schema.
  /// @code{.cpp}
  /// auto output_schema = filtered->schema();
  /// @endcode
  [[nodiscard]] Schema schema() const noexcept
  {
    auto* borrowed = sirius_plan_node_schema(handle_);
    sirius_schema_retain(borrowed);
    return Schema(borrowed);
  }
  /// Share ownership of the input node, or return an empty optional for a scan. A filter, a
  /// project node, an aggregate, a sort and a top-N have one, and a hash join and a nested-loop
  /// join give their probe input.
  /// @code{.cpp}
  /// auto input = filtered->input();
  /// @endcode
  [[nodiscard]] std::optional<PlanNode> input() const noexcept
  {
    auto* borrowed = sirius_plan_node_input(handle_);
    if (!borrowed) return std::nullopt;
    sirius_plan_node_retain(borrowed);
    return PlanNode(borrowed);
  }

 private:
  explicit PlanNode(sirius_plan_node* owned) noexcept : handle_(owned) {}
  sirius_plan_node* handle_;
  friend class Plan;
  friend class Relation;
};
/// A terminal that can be used as the root of an executable plan.
class Terminal {
 public:
  /// Share ownership of the node for inspection.
  [[nodiscard]] PlanNode node() const noexcept { return node_; }

 private:
  explicit Terminal(PlanNode node) noexcept : node_(node) {}
  PlanNode node_;
  friend class Relation;
  friend class Plan;
};

/// A row-producing node that can be the input to a relational operator or terminal.
class Relation {
 public:
  /// Recover a relation from an inspected node, including a bare Substrait root.
  [[nodiscard]] static std::optional<Relation> from_node(const PlanNode& node) noexcept
  {
    switch (node.kind()) {
      case PlanNodeKind::parquet_scan:
      case PlanNodeKind::filter:
      case PlanNodeKind::aggregate:
      case PlanNodeKind::project:
      case PlanNodeKind::sort:
      case PlanNodeKind::top_n: return Relation(node);
      case PlanNodeKind::output: return std::nullopt;
    }
    return std::nullopt;
  }

  /// Share ownership of the node for inspection.
  [[nodiscard]] PlanNode node() const noexcept { return node_; }
  [[nodiscard]] Schema schema() const noexcept { return node_.schema(); }

  /// Describe a local Parquet file or an S3 object with an explicit schema.
  /// Construction copies the location and retains the schema. Preparation checks engine
  /// support. The file schema is checked at open and optionally during preparation. Relative
  /// paths use the working directory at preparation time. Plan descriptions redact S3 locations.
  /// See [sirius_plan_scan_parquet in the C reference](../c/plan_8h.html) for the URI grammar
  /// and preparation restrictions. Invalid locations return ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto scan = sirius::Relation::scan_parquet("data.parquet", *schema);
  /// if (!scan) return std::unexpected(scan.error());
  /// @endcode
  [[nodiscard]] static std::expected<Relation, Error> scan_parquet(std::string_view location,
                                                                   const Schema& schema) noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_scan_parquet(
      location.data(), location.size(), schema.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// Reference the column at a zero-based position in this node's output. The
  /// expression retains this node and inherits the field's type and nullability.
  /// An index at or beyond schema().size() returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto id = scan->column(0);
  /// if (!id) return std::unexpected(id.error());
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> column(std::size_t index) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status = sirius_expression_column(node_.handle_, index, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Keep rows for which the predicate is true. False and NULL both discard a row.
  /// The returned node retains this input and its predicate and preserves the schema.
  /// Column references in the predicate must belong to this exact input node.
  /// A non-boolean predicate, a different input, or a node chain deeper than 256
  /// levels returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto filtered = scan->filter(*predicate);
  /// if (!filtered) return std::unexpected(filtered.error());
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> filter(const Expression& predicate) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status = sirius_plan_filter(node_.handle_, predicate.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// Compute one output column per expression, in the given order, for each row of this
  /// node. Column references must belong to this exact node. No column, a repeated name, or
  /// an expression of another node returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::NamedExpression columns[] = {{"area", *area}};
  /// auto projected = filtered->project(columns);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> project(
    std::span<const NamedExpression> columns) const noexcept
  {
    try {
      std::vector<sirius_named_expression> descriptors;
      descriptors.reserve(columns.size());
      for (const auto& column : columns)
        descriptors.push_back({column.expression.handle_, column.name.data(), column.name.size()});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_project(
        node_.handle_, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Compute a grouped aggregation over this node: final values from its rows. The output is
  /// the key columns in the given order followed by one column per measure, of the type
  /// Measure states. Any phase but AggregatePhase::single, a key or measure column out of
  /// range, a repeated key, a sum or an avg of a column that is not Int32, Int64, Float32 or
  /// Float64, a repeated output name, or neither a key nor a measure returns
  /// ErrorCode::invalid_argument.
  /// With keys and no measure, the aggregate gives the distinct keys. Without keys the output
  /// is exactly one row, also over an input of no rows: there a count_star and a count are 0
  /// and every other measure is NULL. With keys, an input of no rows gives no rows.
  /// @code{.cpp}
  /// std::size_t keys[] = {0};
  /// sirius::Measure measures[] = {{sirius::AggregateFunction::count_star, 0, "cnt"}};
  /// auto counted = scan->aggregate(sirius::AggregatePhase::single, keys, measures);
  /// if (!counted) return std::unexpected(counted.error());
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> aggregate(
    AggregatePhase phase,
    std::span<const std::size_t> keys,
    std::span<const Measure> measures) const noexcept
  {
    try {
      std::vector<sirius_measure> descriptors;
      descriptors.reserve(measures.size());
      for (const auto& measure : measures)
        descriptors.push_back({static_cast<sirius_aggregate_function>(measure.function),
                               measure.column,
                               measure.name.data(),
                               measure.name.size()});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_aggregate(node_.handle_,
                                                static_cast<sirius_aggregate_phase>(phase),
                                                keys.data(),
                                                keys.size(),
                                                descriptors.data(),
                                                descriptors.size(),
                                                &result,
                                                &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Order this node's rows by the keys, the first key most significant. The result keeps
  /// this node's schema. No key, a key column out of range or a repeated key column returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::SortKey keys[] = {{0}, {1}};
  /// auto sorted = merged->sort(keys);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> sort(std::span<const SortKey> keys) const noexcept
  {
    try {
      std::vector<sirius_sort_key> descriptors;
      descriptors.reserve(keys.size());
      for (const auto& key : keys)
        descriptors.push_back({key.column,
                               static_cast<sirius_sort_direction>(key.direction),
                               static_cast<sirius_null_order>(key.nulls)});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_sort(
        node_.handle_, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Keep the first `limit` of this node's rows in the order of the keys, the first key most
  /// significant. The result keeps this node's schema. No key, a key column out of range, a
  /// repeated key column or a limit of 0 returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::SortKey keys[] = {{0, sirius::SortDirection::descending}, {1}};
  /// auto first = merged->top_n(100, keys);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> top_n(std::uint64_t limit,
                                                     std::span<const SortKey> keys) const noexcept
  {
    try {
      std::vector<sirius_sort_key> descriptors;
      descriptors.reserve(keys.size());
      for (const auto& key : keys)
        descriptors.push_back({key.column,
                               static_cast<sirius_sort_direction>(key.direction),
                               static_cast<sirius_null_order>(key.nulls)});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_top_n(
        node_.handle_, limit, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Hash join of this node, the probe side, with @p build, whose rows make the hash table.
  /// An inner join gives the row pairs with equal, non-NULL keys: this node's columns, then
  /// the build's. A left semi join gives each row of this node that has such a match, one
  /// time: this node's columns only. A left join gives the inner join's rows and each
  /// row of this node without a match, one time, with NULL build columns: the inner join's
  /// columns, the build's nullable. A right semi join gives each row of @p build that has a
  /// match in this node, one time: the build's columns only. A right anti join gives each row of
  /// @p build that has no match in this node: the build's columns only. A null-aware left anti
  /// join is SQL's NOT IN: each row of this node that has no match, but no row at all if a key
  /// of @p build is NULL, and no row of this node whose key is NULL unless @p build has no row:
  /// this node's columns only. It has one key, and each worker of a stage reads the whole of
  /// @p build, as a broadcast gives it. A right join gives the inner join's rows and each
  /// row of @p build without a match, one time, with NULL columns of this node: the inner
  /// join's columns, this node's nullable. The sides are not swapped. Key spans of different sizes
  /// or no key, a key out of range, keys of different types, more than one key of a null-aware
  /// left anti join, or, where the columns of both sides are in the output, a column name on
  /// both sides returns ErrorCode::invalid_argument.
  ///
  /// The join builds each filter of @p options from the build input's values of the key at
  /// the filter's column, for the scans of this node that name the same id.
  /// A column that is not a key position, an id named twice, a wait
  /// other than FilterWait::never, which is stated on the scan end, or a filter on a left, a
  /// right semi, a right anti, a null-aware left anti or a right join, which build none,
  /// returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// std::size_t order_key[] = {0}, line_key[] = {0};
  /// auto joined = orders->hash_join(*lines, sirius::JoinType::inner, order_key, line_key);
  /// sirius::RuntimeFilter filters[] = {{7, 0}};
  /// auto filtering = orders->hash_join(
  ///   *lines, sirius::JoinType::inner, order_key, line_key, {.filters = filters});
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> hash_join(
    const Relation& build,
    JoinType type,
    std::span<const std::size_t> probe_keys,
    std::span<const std::size_t> build_keys,
    const JoinOptions& options = {}) const noexcept
  {
    if (probe_keys.size() != build_keys.size())
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    try {
      const auto built = runtime_filters(options.filters);
      const sirius_join_options stated{built.data(), built.size()};
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_hash_join(node_.handle_,
                                                build.node_.handle_,
                                                static_cast<sirius_join_type>(type),
                                                probe_keys.data(),
                                                build_keys.data(),
                                                probe_keys.size(),
                                                &stated,
                                                &result,
                                                &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    }
  }

  /// Inner nested-loop join of this node, the probe side, with @p build: each row of this node
  /// with each row of @p build, this node's columns, then the build's. The sides are not
  /// swapped. A condition on the pairs is a filter() of the result, whose predicate reads the
  /// result's columns. A worker pairs the rows it reads: on a stage of several workers each
  /// reads the whole of @p build, as a broadcast gives it. The join builds no runtime filter. A
  /// column name on both sides returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto pairs = sums->nested_loop_join(*total);
  /// auto above = pairs->filter(*predicate);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> nested_loop_join(
    const Relation& build) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status = sirius_plan_nested_loop_join(node_.handle_, build.node_.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// Add the terminal node required by prepare(). The output retains this input.
  [[nodiscard]] std::expected<Terminal, Error> output(std::string_view name) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status =
      sirius_plan_output(node_.handle_, name.data(), name.size(), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Terminal(PlanNode(result));
  }

 private:
  static std::vector<sirius_runtime_filter> runtime_filters(std::span<const RuntimeFilter> filters)
  {
    std::vector<sirius_runtime_filter> descriptors;
    descriptors.reserve(filters.size());
    for (const auto& filter : filters)
      descriptors.push_back(
        {filter.id, filter.column, static_cast<sirius_filter_wait>(filter.wait)});
    return descriptors;
  }
  explicit Relation(PlanNode node) noexcept : node_(node) {}
  PlanNode node_;
};

/** @brief An immutable physical plan with a single root.
 * @par Errors
 * Construction returns ErrorCode::allocation_failure if allocation fails and
 * ErrorCode::internal_error for unexpected native failures.
 * @see @ref cpp_plan_construction "Construct a physical plan" for a complete example.
 * @par Thread safety
 * Copies share immutable storage. Concurrent const operations and copying are safe
 * while the source is alive. Assignment and destruction require exclusive access
 * to that wrapper. Copies can be transferred and released on any thread.
 */
class Plan {
 public:
  /// Share ownership of the same immutable object.
  /// @code{.cpp}
  /// sirius::Plan copy = *plan;
  /// @endcode
  Plan(const Plan& other) noexcept : handle_(other.handle_) { sirius_plan_retain(handle_); }
  /// Replace this reference with another owning reference.
  /// @code{.cpp}
  /// copy = *plan;
  /// @endcode
  Plan& operator=(const Plan& other) noexcept
  {
    sirius_plan_retain(other.handle_);
    sirius_plan_release(handle_);
    handle_ = other.handle_;
    return *this;
  }
  /// Release this owning reference.
  /// @code{.cpp}
  /// { auto copy = *plan; }
  /// @endcode
  ~Plan() noexcept { sirius_plan_release(handle_); }

  /// Finish a plan and retain its root and all reachable nodes. The caller may
  /// release intermediate handles once construction succeeds.
  /// @code{.cpp}
  /// auto plan = sirius::Plan::from_root(*output);
  /// if (!plan) return std::unexpected(plan.error());
  /// @endcode
  [[nodiscard]] static std::expected<Plan, Error> from_root(const Terminal& root) noexcept
  {
    sirius_plan* result      = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_from_root(root.node_.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Plan(result);
  }

  /// Decode a binary Substrait plan into an owned physical plan without opening
  /// sources or initializing a GPU. The bytes are borrowed only during this call.
  /// Malformed or unsupported plans return ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto plan = sirius::Plan::from_substrait(bytes);
  /// if (!plan) return std::unexpected(plan.error());
  /// @endcode
  [[nodiscard]] static std::expected<Plan, Error> from_substrait(
    std::span<const std::uint8_t> bytes) noexcept
  {
    sirius_plan* result      = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status =
      sirius_plan_from_substrait(bytes.data(), bytes.size(), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Plan(result);
  }

  /// Share ownership of the root operator.
  /// @code{.cpp}
  /// auto root = plan->root();
  /// @endcode
  [[nodiscard]] PlanNode root() const noexcept
  {
    auto* borrowed = sirius_plan_root(handle_);
    sirius_plan_node_retain(borrowed);
    return PlanNode(borrowed);
  }
  /// Return an owning copy of the human-readable plan description. Its format is intended
  /// for diagnostics. The returned text can be used after the plan is released.
  /// Returns ErrorCode::allocation_failure if the description cannot fit in the string.
  /// @code{.cpp}
  /// auto description = plan->describe();
  /// if (description) { std::cout << *description; }
  /// @endcode
  [[nodiscard]] std::expected<std::string, Error> describe() const noexcept
  {
    try {
      return std::string(sirius_plan_describe(handle_));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    }
  }

  /// Prepare this plan on a context; the same as Context::prepare() with this plan, and
  /// with the same errors. Defined in `<sirius/context/context.hpp>`.
  /// @code{.cpp}
  /// auto prepared = plan->prepare(**context, sirius::Bindings::local());
  /// if (!prepared) return std::unexpected(prepared.error());
  /// @endcode
  [[nodiscard]] inline std::expected<PreparedPlan, Error> prepare(const Context& context,
                                                                  Bindings bindings) const noexcept;
  /// Prepare this plan on a context with explicit options; the same as Context::prepare_with()
  /// with this plan, and with the same errors. Defined in `<sirius/context/context.hpp>`.
  /// @code{.cpp}
  /// auto options = sirius::PrepareOptions::defaults().with_source_check(
  ///   sirius::SourceCheck::at_prepare);
  /// auto prepared = plan->prepare_with(**context, sirius::Bindings::local(), options);
  /// @endcode
  [[nodiscard]] inline std::expected<PreparedPlan, Error> prepare_with(
    const Context& context, Bindings bindings, PrepareOptions options) const noexcept;

 private:
  friend class Context;
  friend class PreparedPlan;
  explicit Plan(sirius_plan* owned) noexcept : handle_(owned) {}
  sirius_plan* handle_;
};
}  // namespace sirius
