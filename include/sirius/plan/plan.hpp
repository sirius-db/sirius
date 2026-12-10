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
  parquet_scan          = SIRIUS_NODE_PARQUET_SCAN,
  filter                = SIRIUS_NODE_FILTER,
  aggregate             = SIRIUS_NODE_AGGREGATE,
  project               = SIRIUS_NODE_PROJECT,
  sort                  = SIRIUS_NODE_SORT,
  top_n                 = SIRIUS_NODE_TOP_N,
  hash_join             = SIRIUS_NODE_HASH_JOIN,
  nested_loop_join      = SIRIUS_NODE_NESTED_LOOP_JOIN,
  parquet_split_scan    = SIRIUS_NODE_PARQUET_SPLIT_SCAN,
  exchange_sink         = SIRIUS_NODE_EXCHANGE_SINK,
  exchange_source       = SIRIUS_NODE_EXCHANGE_SOURCE,
  output                = SIRIUS_NODE_OUTPUT,
  runtime_filter_sink   = SIRIUS_NODE_RUNTIME_FILTER_SINK,
  runtime_filter_source = SIRIUS_NODE_RUNTIME_FILTER_SOURCE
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
/// What Relation::aggregate() computes from its input: single computes the final value of each
/// measure from the rows of the input, partial computes the state of each measure per group
/// from those rows, and final merges the states of its input into the final values.
/// @code{.cpp}
/// auto phase = sirius::AggregatePhase::partial;
/// @endcode
enum class AggregatePhase : sirius_aggregate_phase {
  single  = SIRIUS_AGGREGATE_SINGLE,
  partial = SIRIUS_AGGREGATE_PARTIAL,
  final   = SIRIUS_AGGREGATE_FINAL
};
/// The rows Relation::hash_join() returns, where left is the joined node and right its
/// argument: inner gives the pairs of rows with equal keys, left_semi each left row that has a
/// match in right, one time, left, a left outer join, each left row with each of its matches,
/// or one time with NULL right columns if it has none, right_semi each right row that has a
/// match in left, one time, right_anti each right row that has none, null_aware_left_anti,
/// SQL's NOT IN, each left row that has no match in right, or no row if a right key is NULL,
/// and right, a right outer join, each right row with each of its matches, or one time with
/// NULL left columns if it has none.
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
/// The build side of Relation::hash_join() or Relation::nested_loop_join(): the input whose
/// rows the join holds, a hash join in its hash table, while it reads the other input. left is
/// the joined node and right its argument; auto_ states no side and leaves the choice to
/// preparation. The build side changes neither the rows a join returns nor its columns.
/// @code{.cpp}
/// auto side = sirius::JoinBuildSide::right;
/// @endcode
enum class JoinBuildSide : sirius_join_build_side {
  auto_ = SIRIUS_JOIN_BUILD_AUTO,
  left  = SIRIUS_JOIN_BUILD_LEFT,
  right = SIRIUS_JOIN_BUILD_RIGHT
};
/// One aggregate measure. count_star counts rows, ignores the column and is Int64. Every other
/// function reads the input column:
/// - count counts the values that are not NULL, of a column of any type, and is Int64.
/// - min and max give the least and the greatest value of a column of any type, where false is
///   less than true, and have the column's type. What they give over a Float32 or Float64 column
///   that holds NaN is not specified yet.
/// - sum adds the values of an Int32, Int64, Float32 or Float64 column. The sum of an Int32 or of
/// an
///   Int64 column is Int64, and the sum of a Float32 or Float64 column is Float64. In the single
///   phase a sum of integers that does not fit in Int64 fails the query; what the partial and the
///   final phase do with such a sum is not specified yet. A selector of the overflow behaviour is a
///   later addition.
/// - avg gives the mean of an Int32, Int64, Float32 or Float64 column and is Float64.
///
/// In the partial phase the state of a measure is one column of that name and type, and of an
/// avg two: the sum of its input under the measure's name, typed as a sum of that input, then
/// its Int64 count under `<name>[count]`. In the final phase the column is the first column of
/// the measure's state, also for a count_star.
/// @code{.cpp}
/// sirius::Measure count{sirius::AggregateFunction::count_star, 0, "cnt"};
/// @endcode
struct Measure {
  AggregateFunction function{AggregateFunction::count_star};  ///< What to compute.
  std::size_t column{};                                       ///< Zero-based input column.
  std::string name;                                           ///< Output column name.
};
/// The state of one measure of a partial aggregate: its function and the type of its input,
/// which a count_star has not.
/// @code{.cpp}
/// sirius::AggregateState sum{sirius::AggregateFunction::sum, sirius::DataType::float64};
/// sirius::AggregateState rows{sirius::AggregateFunction::count_star};
/// @endcode
struct AggregateState {
  AggregateFunction function{AggregateFunction::count_star};  ///< What the measure computes.
  std::optional<DataType> input;  ///< The type the measure reads; none for a count_star.
};
/// One split of a scan: the byte range [offset, offset + length) of a local Parquet file.
/// A split owns the row groups that start inside its range.
/// @code{.cpp}
/// sirius::ScanSplit split{"data.parquet", 0, 4096};
/// @endcode
struct ScanSplit {
  std::string path;        ///< Native path bytes, as for PlanNode::scan_parquet().
  std::uint64_t offset{};  ///< First byte of the range.
  std::uint64_t length{};  ///< Nonzero number of bytes.
};
/// How the rows of an edge are spread over its partitions: hash sends a row to the partition
/// chosen by the hash of its key columns, so rows with equal keys reach one partition, single
/// is one partition that gets every row, and broadcast gives every row to every partition.
/// @code{.cpp}
/// auto scheme = sirius::PartitionScheme::hash;
/// @endcode
enum class PartitionScheme : sirius_partition_scheme {
  hash      = SIRIUS_PARTITION_HASH,
  single    = SIRIUS_PARTITION_SINGLE,
  broadcast = SIRIUS_PARTITION_BROADCAST
};
/// The hash function of PartitionScheme::hash: murmur3 is the 32-bit MurmurHash3 of the key
/// columns, modulo the partition count.
/// @code{.cpp}
/// auto function = sirius::HashFunction::murmur3;
/// @endcode
enum class HashFunction : sirius_hash_function { murmur3 = SIRIUS_HASH_MURMUR3 };
/// The contract of one end of an edge, which Relation::exchange_sink() and every
/// Relation::exchange_source() of the edge state alike. The defaults are a single partition
/// with one sender and no states. The states are those of the partial aggregate whose output
/// crosses the edge, in the last columns that cross it; a sink over a node that has states
/// states them when its port names none.
/// @code{.cpp}
/// sirius::Port by_key{2, sirius::PartitionScheme::hash, sirius::HashFunction::murmur3, {0}, 4, 2};
/// sirius::Port merged{3, sirius::PartitionScheme::single};
/// @endcode
struct Port {
  std::uint32_t edge_id{};                          ///< The number the ends of the edge share.
  PartitionScheme scheme{PartitionScheme::single};  ///< How rows reach the partitions.
  std::optional<HashFunction> hash;                 ///< Stated by a hash scheme only.
  std::vector<std::size_t> keys;       ///< Zero-based key columns, of a hash scheme only.
  std::uint32_t partition_count{1};    ///< At least 1, and 1 for a single scheme.
  std::uint32_t sender_count{1};       ///< The sinks that send on the edge, at least 1.
  std::vector<AggregateState> states;  ///< The states that cross the edge, in column order.
};
/// What PlanNode::runtime_filter_source() waits for: with never its input starts at once and
/// the filter applies to the rows read after it arrives, and with build the node produces no
/// row before the sink of the filter has its input complete.
/// @code{.cpp}
/// auto wait = sirius::FilterWait::build;
/// @endcode
enum class FilterWait : sirius_filter_wait {
  never = SIRIUS_FILTER_WAIT_NEVER,
  build = SIRIUS_FILTER_WAIT_BUILD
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

  /// Share ownership of the right input, the argument of hash_join() or nested_loop_join(),
  /// of a hash join or a nested-loop join. An empty optional for any other node. input() gives
  /// the left input.
  /// @code{.cpp}
  /// auto right = joined->right_input();
  /// @endcode
  [[nodiscard]] std::optional<PlanNode> right_input() const noexcept
  {
    auto* borrowed = sirius_plan_node_right_input(handle_);
    if (!borrowed) return std::nullopt;
    sirius_plan_node_retain(borrowed);
    return PlanNode(borrowed);
  }

  /// The build side that a hash join or a nested-loop join states. Any other node states none
  /// and also gives JoinBuildSide::auto_, so check kind() to tell a join that leaves the choice
  /// to preparation from a node that is not a join.
  /// @code{.cpp}
  /// auto side = joined->join_build_side();
  /// @endcode
  [[nodiscard]] JoinBuildSide join_build_side() const noexcept
  {
    return static_cast<JoinBuildSide>(sirius_plan_node_join_build_side(handle_));
  }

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
  /// Share ownership of the input node, or return an empty optional for a scan.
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
    if (node.kind() == PlanNodeKind::output || node.kind() == PlanNodeKind::exchange_sink)
      return std::nullopt;
    return Relation(node);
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

  /// Describe a scan of local Parquet files by an explicit list of splits. The table name
  /// is a display name. The schema names the columns the scan reads, matched to file columns
  /// by name. Construction copies the name and the splits and retains the schema. An empty
  /// list, a zero-length or overflowing range, two overlapping splits of one path, or a path
  /// that scan_parquet() rejects returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::ScanSplit splits[] = {{"data.parquet", 0, 4096}};
  /// auto scan = sirius::Relation::scan_parquet_splits("weather", splits, *schema);
  /// if (!scan) return std::unexpected(scan.error());
  /// @endcode
  [[nodiscard]] static std::expected<Relation, Error> scan_parquet_splits(
    std::string_view table, std::span<const ScanSplit> splits, const Schema& schema) noexcept
  {
    try {
      std::vector<sirius_scan_split> descriptors;
      descriptors.reserve(splits.size());
      for (const auto& split : splits)
        descriptors.push_back({split.path.data(), split.path.size(), split.offset, split.length});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_scan_parquet_splits(table.data(),
                                                          table.size(),
                                                          descriptors.data(),
                                                          descriptors.size(),
                                                          schema.handle_,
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

  /// Compute a grouped aggregation over this node in the stated phase. With
  /// AggregatePhase::single the output is the key columns in the given order followed by one
  /// column per measure, of the type Measure states. With AggregatePhase::partial it is the key
  /// columns followed by the state columns of each measure, and the result has states: one
  /// AggregateState per measure. With keys and no measure, the aggregate gives the distinct
  /// keys. In the single phase without keys the output is exactly one row, also over an input
  /// of no rows: there a count_star and a count are 0 and every other measure is NULL. With
  /// keys, an input of no rows gives no rows.
  ///
  /// A node has states when it is a partial aggregate or an exchange source whose port states
  /// them; its key columns are the columns before its state columns. With
  /// AggregatePhase::final this node has states equal, in order, to the measures: each measure
  /// has the function of its state and reads its first column, and the keys are this node's
  /// key columns in order. With no measure this node has no state columns and the keys are all
  /// its columns in order. The output columns are those a single phase gives over the rows
  /// the states were computed from.
  ///
  /// An unknown phase, a key or measure column out of range, a repeated key, a sum or an avg of
  /// a column that is not Int32, Int64, Float32 or Float64, a repeated output name, neither a key
  /// nor a measure, or a final phase whose keys or measures are not those its input states returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// std::size_t keys[] = {0};
  /// sirius::Measure measures[] = {{sirius::AggregateFunction::count_star, 0, "cnt"}};
  /// auto partial = scan->aggregate(sirius::AggregatePhase::partial, keys, measures);
  /// if (!partial) return std::unexpected(partial.error());
  /// sirius::Measure merged[] = {{sirius::AggregateFunction::count_star, 1, "cnt"}};
  /// auto counted = partial->aggregate(sirius::AggregatePhase::final, keys, merged);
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

  /// Hash join of this node, the left input, with @p right. An inner join gives the row pairs
  /// with equal, non-NULL keys: this node's columns, then those of @p right. A left semi join
  /// gives each row of this node that has such a match, one time: this node's columns only. A
  /// left join gives the inner join's rows and each row of this node without a match, one
  /// time, with NULL columns of @p right: the inner join's columns, those of @p right
  /// nullable. A right semi join gives each row of @p right that has a match in this node, one
  /// time: the columns of @p right only. A right anti join gives each row of @p right that has
  /// no match in this node: the columns of @p right only. A null-aware left anti join is SQL's
  /// NOT IN: each row of this node that has no match, but no row at all if a key of @p right
  /// is NULL, and no row of this node whose key is NULL unless @p right has no row: this
  /// node's columns only. It has one key, and it must read every row of @p right, not a part
  /// of them. A right join gives the inner join's rows and each row
  /// of @p right without a match, one time, with NULL columns of this node: the inner join's
  /// columns, this node's nullable. The inputs are not swapped.
  ///
  /// @p build_side names the input whose rows make the hash table: this node for
  /// JoinBuildSide::left and @p right for JoinBuildSide::right. JoinBuildSide::auto_ leaves
  /// the choice to preparation. Every type takes each of the three.
  ///
  /// Key spans of different sizes or no key, a key out of range, keys of different types,
  /// more than one key of a null-aware left anti join, or, where the columns of both inputs
  /// are in the output, a column name on both returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// std::size_t order_key[] = {0}, line_key[] = {0};
  /// auto joined = orders->hash_join(
  ///   *lines, sirius::JoinType::inner, sirius::JoinBuildSide::right, order_key, line_key);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> hash_join(
    const Relation& right,
    JoinType type,
    JoinBuildSide build_side,
    std::span<const std::size_t> left_keys,
    std::span<const std::size_t> right_keys) const noexcept
  {
    if (left_keys.size() != right_keys.size())
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_hash_join(node_.handle_,
                                              right.node_.handle_,
                                              static_cast<sirius_join_type>(type),
                                              static_cast<sirius_join_build_side>(build_side),
                                              left_keys.data(),
                                              right_keys.data(),
                                              left_keys.size(),
                                              &result,
                                              &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// Inner nested-loop join of this node, the left input, with @p right: each row of this node
  /// with each row of @p right, this node's columns, then those of @p right. The inputs are
  /// not swapped. A condition on the pairs is a filter() of the result, whose predicate reads
  /// the result's columns. @p build_side names the input whose rows the join holds while it
  /// reads the other, as for hash_join(). The join pairs the rows it reads, so it must read
  /// every row of the input it holds, not a part of them. A column name on both inputs
  /// returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto pairs = sums->nested_loop_join(*total, sirius::JoinBuildSide::right);
  /// auto above = pairs->filter(*predicate);
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> nested_loop_join(
    const Relation& right, JoinBuildSide build_side) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status =
      sirius_plan_nested_loop_join(node_.handle_,
                                   right.node_.handle_,
                                   static_cast<sirius_join_build_side>(build_side),
                                   &result,
                                   &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// Send this node's rows on the edge of @p port. The result is a terminal: it keeps this
  /// node's schema, which is what crosses the edge, and cannot be the input of another node.
  /// The key columns of a hash scheme are columns of this node. An unknown scheme, a hash
  /// scheme without a hash function or a key, a key out of range or repeated, a key or a hash
  /// function of another scheme, no partition, more than one partition of a single scheme, no
  /// sender, states that are not those of this node, or a terminal input returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::Port port{2, sirius::PartitionScheme::hash, sirius::HashFunction::murmur3, {0}, 4, 2};
  /// auto sink = counted->exchange_sink(port);
  /// if (!sink) return std::unexpected(sink.error());
  /// @endcode
  [[nodiscard]] std::expected<Terminal, Error> exchange_sink(const Port& port) const noexcept
  {
    try {
      std::vector<sirius_aggregate_state> states;
      const auto contract      = c_port(port, states);
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status = sirius_plan_exchange_sink(node_.handle_, &contract, &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Terminal(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// The rows of partition @p partition of the edge of @p port. The schema declares the
  /// columns that arrive, by position; the key columns of a hash scheme are columns of it. The
  /// source ends once the senders the port counts have ended the edge. The states of the port
  /// fit the schema: its last columns have the types of the state columns in order. A port
  /// that breaks a rule of Port, states that do not fit, or a partition at or beyond the
  /// partition count returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto source = sirius::Relation::exchange_source(counted->schema(), port, 3);
  /// if (!source) return std::unexpected(source.error());
  /// @endcode
  [[nodiscard]] static std::expected<Relation, Error> exchange_source(
    const Schema& schema, const Port& port, std::uint32_t partition) noexcept
  {
    try {
      std::vector<sirius_aggregate_state> states;
      const auto contract      = c_port(port, states);
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status =
        sirius_plan_exchange_source(schema.handle_, &contract, partition, &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return Relation(PlanNode(result));
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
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

  /// The sink of runtime filter @p filter_id: lets every row of this node pass, and gives the
  /// filter the values of @p column once this node is complete. The result keeps this node's
  /// schema. A filter id names one filter port of an execution: one sink gives the filter its
  /// values, and any number of runtime_filter_source() nodes, in any plan of the execution,
  /// apply it. Construction checks neither that the columns of the two ends have one type nor
  /// that they are in one plan, and it accepts either node over any input. A column out of
  /// range or a terminal input returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto held = orders->runtime_filter_sink(5, 0);
  /// if (!held) return std::unexpected(held.error());
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> runtime_filter_sink(
    std::uint32_t filter_id, std::size_t column) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status =
      sirius_plan_runtime_filter_sink(node_.handle_, filter_id, column, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

  /// A source of runtime filter @p filter_id: keeps the rows of this node whose @p column can
  /// match a value the filter holds. It can let extra rows pass and never drops a row that
  /// matches. The result keeps this node's schema. A column out of range, an unknown wait or a
  /// terminal input returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto kept = lines->runtime_filter_source(5, 0, sirius::FilterWait::build);
  /// if (!kept) return std::unexpected(kept.error());
  /// @endcode
  [[nodiscard]] std::expected<Relation, Error> runtime_filter_source(std::uint32_t filter_id,
                                                                     std::size_t column,
                                                                     FilterWait wait) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_runtime_filter_source(node_.handle_,
                                                          filter_id,
                                                          column,
                                                          static_cast<sirius_filter_wait>(wait),
                                                          &result,
                                                          &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Relation(PlanNode(result));
  }

 private:
  explicit Relation(PlanNode node) noexcept : node_(node) {}
  // `states` holds the state descriptors the result borrows.
  static sirius_port c_port(const Port& port, std::vector<sirius_aggregate_state>& states)
  {
    states.reserve(port.states.size());
    for (const auto& state : port.states)
      states.push_back({static_cast<sirius_aggregate_function>(state.function),
                        state.input ? static_cast<sirius_data_type>(*state.input) : 0});
    return {port.edge_id,
            static_cast<sirius_partition_scheme>(port.scheme),
            port.hash ? static_cast<sirius_hash_function>(*port.hash) : 0,
            port.keys.data(),
            port.keys.size(),
            port.partition_count,
            port.sender_count,
            states.data(),
            states.size()};
  }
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

  /// Borrow the C handle this object owns, valid while it lives, for code that takes a
  /// plan through the C ABI.
  /// @code{.cpp}
  /// const sirius_plan* handle = plan->c_plan();
  /// @endcode
  [[nodiscard]] const sirius_plan* c_plan() const noexcept { return handle_; }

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
