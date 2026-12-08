// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Context-free construction and inspection of immutable physical plans.
 */
#pragma once
#include <sirius-c/plan/plan.h>
#include <sirius/schema.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius {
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
  parquet_scan       = SIRIUS_NODE_PARQUET_SCAN,
  filter             = SIRIUS_NODE_FILTER,
  parquet_split_scan = SIRIUS_NODE_PARQUET_SPLIT_SCAN,
  aggregate          = SIRIUS_NODE_AGGREGATE,
  exchange_sink      = SIRIUS_NODE_EXCHANGE_SINK,
  exchange_source    = SIRIUS_NODE_EXCHANGE_SOURCE,
  output             = SIRIUS_NODE_OUTPUT,
  project            = SIRIUS_NODE_PROJECT,
  sort               = SIRIUS_NODE_SORT,
  hash_join          = SIRIUS_NODE_HASH_JOIN,
  top_n              = SIRIUS_NODE_TOP_N,
  nested_loop_join   = SIRIUS_NODE_NESTED_LOOP_JOIN
};
/// Aggregate function of a Measure. Values may be copied between threads.
/// @code{.cpp}
/// auto function = sirius::AggregateFunction::count_star;
/// @endcode
enum class AggregateFunction : sirius_aggregate_function {
  count_star = SIRIUS_AGGREGATE_COUNT_STAR,
  sum        = SIRIUS_AGGREGATE_SUM,
  avg        = SIRIUS_AGGREGATE_AVG,  ///< Its partial state is two columns: a sum and a count.
  min        = SIRIUS_AGGREGATE_MIN,
  max        = SIRIUS_AGGREGATE_MAX,
  count      = SIRIUS_AGGREGATE_COUNT  ///< Of the values of a column that are not NULL.
};
/// The half of a two-phase aggregation that PlanNode::aggregate() computes: partial states per
/// worker, or the final merge of every worker's states. Or the whole of it: single computes
/// final values from raw rows in one stage, where all rows of a group are on one worker.
/// @code{.cpp}
/// auto phase = sirius::AggregatePhase::partial;
/// @endcode
enum class AggregatePhase : sirius_aggregate_phase {
  partial = SIRIUS_AGGREGATE_PARTIAL,
  final   = SIRIUS_AGGREGATE_FINAL,
  single  = SIRIUS_AGGREGATE_SINGLE
};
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
/// One aggregate measure. In the partial phase, count_star ignores the column, sum adds an
/// Int64 or Float64 input column, min and max give the least and the greatest value of one,
/// count counts the values of one that are not NULL, and avg reads a Float64 one. In the final
/// phase, the column is the input column that holds the measure's partial state. A count_star
/// and a count are Int64, and a sum, a min and a max have their column's type. An avg is
/// Float64: its partial phase gives two columns, the sum under the measure's name and an Int64
/// count under `<name>.count`, and its final phase reads the sum at `column` and the count
/// after it. In the single phase a measure reads its input as in the partial phase and gives
/// its final value: an avg is one column.
/// @code{.cpp}
/// sirius::Measure count{sirius::AggregateFunction::count_star, 0, "cnt"};
/// @endcode
struct Measure {
  AggregateFunction function{AggregateFunction::count_star};  ///< What to compute.
  std::size_t column{};                                       ///< Zero-based input column.
  std::string name;                                           ///< Output column name.
};
/// One key of PlanNode::sort() or PlanNode::top_n(): an input column, its direction, and where
/// its NULLs go.
/// @code{.cpp}
/// sirius::SortKey key{0};
/// @endcode
struct SortKey {
  std::size_t column{};     ///< Zero-based input column.
  bool descending{false};   ///< Largest first.
  bool nulls_first{false};  ///< NULLs before every value.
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
/// One end of a runtime filter. The host chooses the id. On a scan the column is a column of the
/// scan's schema; on a hash join it is a position in the key lists, and the filter holds the
/// build input's values of that key. The wait is stated on the scan end; a hash join's is never.
/// @code{.cpp}
/// sirius::RuntimeFilter built{7, 0};
/// sirius::RuntimeFilter applied{7, 0, sirius::FilterWait::build};
/// @endcode
struct RuntimeFilter {
  std::uint32_t id{};    ///< Names the filter in its instance plan.
  std::size_t column{};  ///< Zero-based scan column, or position in a join's key lists.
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

class WorkerSet;
/// One worker of a set, as WorkerSet::at() returns it: the worker an instance plan runs as.
/// @code{.cpp}
/// sirius::Worker third = leaves->at(2);
/// @endcode
struct Worker;

/** @brief A named group of a fixed number of workers, numbered from zero.
 *
 * A stage runs once on every worker of its set, and an exchange names the set it sends to or
 * receives from. The set does not say where its workers run.
 * @par Errors
 * Construction returns ErrorCode::allocation_failure if allocation fails and
 * ErrorCode::internal_error for unexpected native failures.
 * @par Thread safety
 * Copies share immutable storage. Concurrent const operations and copying are safe
 * while the source is alive. Assignment and destruction require exclusive access
 * to that wrapper. Copies can be transferred and released on any thread.
 */
class WorkerSet {
 public:
  /// Share ownership of the same immutable object.
  /// @code{.cpp}
  /// sirius::WorkerSet copy = *leaves;
  /// @endcode
  WorkerSet(const WorkerSet& other) noexcept : handle_(other.handle_)
  {
    sirius_worker_set_retain(handle_);
  }
  /// Replace this reference with another owning reference.
  /// @code{.cpp}
  /// copy = *leaves;
  /// @endcode
  WorkerSet& operator=(const WorkerSet& other) noexcept
  {
    sirius_worker_set_retain(other.handle_);
    sirius_worker_set_release(handle_);
    handle_ = other.handle_;
    return *this;
  }
  /// Release this owning reference.
  /// @code{.cpp}
  /// { auto copy = *leaves; }
  /// @endcode
  ~WorkerSet() noexcept { sirius_worker_set_release(handle_); }

  /// Create a set of `size` workers. An empty or non-UTF-8 name, or a size of zero, returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto leaves = sirius::WorkerSet::create("frag2", 4);
  /// if (!leaves) return std::unexpected(leaves.error());
  /// @endcode
  [[nodiscard]] static std::expected<WorkerSet, Error> create(std::string_view name,
                                                              std::size_t size) noexcept
  {
    sirius_worker_set* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_worker_set_create(name.data(), name.size(), size, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return WorkerSet(result);
  }

  /// Return the number of workers.
  /// @code{.cpp}
  /// auto width = leaves->size();
  /// @endcode
  [[nodiscard]] std::size_t size() const noexcept { return sirius_worker_set_size(handle_); }

  /// Name worker `index` of this set. The index is checked by Plan::create_instance().
  /// @code{.cpp}
  /// auto third = leaves->at(2);
  /// @endcode
  [[nodiscard]] Worker at(std::size_t index) const noexcept;

 private:
  explicit WorkerSet(sirius_worker_set* owned) noexcept : handle_(owned) {}
  sirius_worker_set* handle_;
  friend class PlanNode;
  friend class Plan;
};
struct Worker {
  WorkerSet set;        ///< The set the worker belongs to.
  std::size_t index{};  ///< Its zero-based number in the set.
};
inline Worker WorkerSet::at(std::size_t index) const noexcept { return Worker{*this, index}; }

/** @brief How an exchange routes its rows to a target worker set, as its sink and its sources
 * state it alike.
 * @par Thread safety
 * A value type. Concurrent const use is safe; copying it copies its key positions.
 */
class Exchange {
 public:
  /// Send each row to the worker of `targets` chosen by a hash of the key columns, which are
  /// zero-based positions in the columns that cross the exchange. Equal keys reach the same
  /// worker.
  /// @code{.cpp}
  /// auto by_key = sirius::Exchange::hash({0}, *merges);
  /// @endcode
  [[nodiscard]] static Exchange hash(std::vector<std::size_t> keys, WorkerSet targets) noexcept
  {
    return Exchange(SIRIUS_EXCHANGE_HASH, std::move(keys), std::move(targets));
  }
  /// Send every row to the one worker of `target`, a set of size 1.
  /// @code{.cpp}
  /// auto to_root = sirius::Exchange::gather(*root);
  /// @endcode
  [[nodiscard]] static Exchange gather(WorkerSet target) noexcept
  {
    return Exchange(SIRIUS_EXCHANGE_GATHER, {}, std::move(target));
  }
  /// Send every row to every worker of `targets`.
  /// @code{.cpp}
  /// auto to_every_join = sirius::Exchange::broadcast(*joins);
  /// @endcode
  [[nodiscard]] static Exchange broadcast(WorkerSet targets) noexcept
  {
    return Exchange(SIRIUS_EXCHANGE_BROADCAST, {}, std::move(targets));
  }

 private:
  Exchange(sirius_exchange_mode mode, std::vector<std::size_t> keys, WorkerSet targets) noexcept
    : mode_(mode), keys_(std::move(keys)), targets_(std::move(targets))
  {
  }
  sirius_exchange_mode mode_;
  std::vector<std::size_t> keys_;
  WorkerSet targets_;
  friend class PlanNode;
};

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

  /// Create a non-null Float64 literal with no input scope. A value that is not finite
  /// returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto rate = sirius::Expression::literal_float64(0.05);
  /// @endcode
  [[nodiscard]] static std::expected<Expression, Error> literal_float64(double value) noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_literal_float64(value, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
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
    return logical(SIRIUS_LOGICAL_AND, right);
  }

  /// SQL three-valued OR of this Boolean expression and another of a compatible scope.
  /// @code{.cpp}
  /// auto either = first->or_(*second);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> or_(const Expression& right) const noexcept
  {
    return logical(SIRIUS_LOGICAL_OR, right);
  }

  /// This Boolean expression's choice between two expressions of one type: @p then where it
  /// is true, @p otherwise where it is false or NULL.
  /// @code{.cpp}
  /// auto urgent = is_urgent->case_(*one, *zero);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> case_(const Expression& then,
                                                       const Expression& otherwise) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_case(handle_, then.handle_, otherwise.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// The sum of this expression and another of the same type, Int64 or Float64. Operands are
  /// not coerced; other types return ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto total = price->add(*tax);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> add(const Expression& right) const noexcept
  {
    return arithmetic(SIRIUS_ARITHMETIC_ADD, right);
  }

  /// This expression minus another of the same type, Int64 or Float64.
  /// @code{.cpp}
  /// auto rest = one->sub(*discount);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> sub(const Expression& right) const noexcept
  {
    return arithmetic(SIRIUS_ARITHMETIC_SUBTRACT, right);
  }

  /// The product of this expression and another of the same type, Int64 or Float64.
  /// @code{.cpp}
  /// auto revenue = price->mul(*discount);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> mul(const Expression& right) const noexcept
  {
    return arithmetic(SIRIUS_ARITHMETIC_MULTIPLY, right);
  }

  /// This Float64 expression divided by another. Int64 operands return
  /// ErrorCode::invalid_argument. A zero divisor gives an infinity or NaN, not NULL.
  /// @code{.cpp}
  /// auto share = promo->div(*total);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> div(const Expression& right) const noexcept
  {
    return arithmetic(SIRIUS_ARITHMETIC_DIVIDE, right);
  }

  /// Whether this String expression matches @p pattern, where `%` is any run of characters and
  /// `_` is one character; there is no escape character. The result is Boolean, nullable as
  /// this expression is.
  /// @code{.cpp}
  /// auto promo = type->like("PROMO%");
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> like(std::string_view pattern) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_like(handle_, pattern.data(), pattern.size(), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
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
  /// like(), a NOT LIKE.
  /// @code{.cpp}
  /// auto plain = comment->like("%special%requests%")->not_();
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> not_() const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_not(handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// The value of this Int32 or Int64 expression as a Float64, nullable as this expression is.
  /// Any other input type or @p type returns ErrorCode::invalid_argument.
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

  /// The calendar year of this Date32 expression: an Int64, nullable as this expression is.
  /// @code{.cpp}
  /// auto order_year = order_date->year();
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> year() const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status         = sirius_expression_year(handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// @p length characters of this String expression from character @p start, where the first
  /// character is 1: a String, nullable as this expression is. A @p start under 1, a @p length
  /// under 0 or an input that is not a String returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto country_code = phone->substring(1, 2);
  /// @endcode
  [[nodiscard]] std::expected<Expression, Error> substring(std::int32_t start,
                                                           std::int32_t length) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status = sirius_expression_substring(handle_, start, length, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }

  /// Compare two expressions of the same type. Int64, Int32, Float64, Date32 and String
  /// support all comparisons, strings by byte order. Booleans support equality and
  /// inequality. A NULL operand gives a NULL result.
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
  [[nodiscard]] std::expected<Expression, Error> logical(sirius_logical op,
                                                         const Expression& right) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status = sirius_expression_logical(handle_, op, right.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }
  [[nodiscard]] std::expected<Expression, Error> arithmetic(sirius_arithmetic op,
                                                            const Expression& right) const noexcept
  {
    sirius_expression* result = nullptr;
    sirius_error* diagnostic  = nullptr;
    const auto status =
      sirius_expression_arithmetic(handle_, op, right.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Expression(result);
  }
  explicit Expression(sirius_expression* owned) noexcept : handle_(owned) {}
  sirius_expression* handle_;
  friend class PlanNode;
};
/// One output column of PlanNode::project(): its name and the expression that computes it.
/// @code{.cpp}
/// sirius::NamedExpression column{"revenue", *revenue};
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
  /// sirius::PlanNode copy = *scan;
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

  /// Describe a local Parquet file or an S3 object with an explicit schema.
  /// Construction copies the location and retains the schema. Opening the source and
  /// checking its schema and engine support are deferred to future preparation. Relative
  /// paths use the working directory at preparation time. Plan descriptions redact S3 locations.
  /// See [sirius_plan_scan_parquet in the C reference](../c/plan_8h.html) for the URI grammar
  /// and preparation restrictions. Invalid locations return ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto scan = sirius::PlanNode::scan_parquet("data.parquet", *schema);
  /// if (!scan) return std::unexpected(scan.error());
  /// @endcode
  [[nodiscard]] static std::expected<PlanNode, Error> scan_parquet(std::string_view location,
                                                                   const Schema& schema) noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_scan_parquet(
      location.data(), location.size(), schema.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
  }

  /// Describe a scan of local Parquet files by an explicit list of splits. The table name
  /// is a display name. The schema names the columns the scan reads, matched to file columns
  /// by name. Construction copies the name and the splits and retains the schema. An empty
  /// list, a zero-length or overflowing range, two overlapping splits of one path, or a path
  /// that scan_parquet() rejects returns ErrorCode::invalid_argument.
  ///
  /// For each of @p filters the scan keeps only the rows whose column can match a build key of
  /// the hash join that builds the filter of that id: one in the same instance plan. A
  /// filter can let extra rows through and never drops a row that matches. The scan produces no
  /// row before the join of every filter that states FilterWait::build has its build input
  /// complete; a filter that states FilterWait::never holds the scan back for nothing and
  /// misses the rows read before it arrives. A column out of range or an id named twice returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::ScanSplit splits[] = {{"data.parquet", 0, 4096}};
  /// auto scan = sirius::PlanNode::scan_parquet_splits("weather", splits, *schema);
  /// if (!scan) return std::unexpected(scan.error());
  /// sirius::RuntimeFilter filters[] = {{7, 0, sirius::FilterWait::build}};
  /// auto filtered = sirius::PlanNode::scan_parquet_splits("weather", splits, *schema, filters);
  /// @endcode
  [[nodiscard]] static std::expected<PlanNode, Error> scan_parquet_splits(
    std::string_view table,
    std::span<const ScanSplit> splits,
    const Schema& schema,
    std::span<const RuntimeFilter> filters = {}) noexcept
  {
    try {
      std::vector<sirius_scan_split> descriptors;
      descriptors.reserve(splits.size());
      for (const auto& split : splits)
        descriptors.push_back({split.path.data(), split.path.size(), split.offset, split.length});
      const auto applied       = runtime_filters(filters);
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_scan_parquet_splits(table.data(),
                                                          table.size(),
                                                          descriptors.data(),
                                                          descriptors.size(),
                                                          schema.handle_,
                                                          applied.data(),
                                                          applied.size(),
                                                          &result,
                                                          &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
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
    const auto status         = sirius_expression_column(handle_, index, &result, &diagnostic);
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
  [[nodiscard]] std::expected<PlanNode, Error> filter(const Expression& predicate) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_filter(handle_, predicate.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
  }

  /// Compute one output column per expression, in the given order, for each row of this
  /// node. Column references must belong to this exact node. No column, a repeated name, or
  /// an expression of another node returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::NamedExpression columns[] = {{"revenue", *revenue}};
  /// auto projected = filtered->project(columns);
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> project(
    std::span<const NamedExpression> columns) const noexcept
  {
    try {
      std::vector<sirius_named_expression> descriptors;
      descriptors.reserve(columns.size());
      for (const auto& column : columns)
        descriptors.push_back({column.expression.handle_, column.name.data(), column.name.size()});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status =
        sirius_plan_project(handle_, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// Compute one phase of a grouped aggregation over this node. The output is the key
  /// columns in the given order followed by one column per measure, of the type Measure
  /// states (two for a partial avg: its Float64 sum, then its Int64 count), so a partial
  /// aggregate's output is the state a final aggregate reads. A key or measure column out
  /// of range, a repeated key, a measure column that is not Int64 or Float64 (an avg reads
  /// Float64, and a final count Int64), a repeated output name, or neither a key nor a
  /// measure returns ErrorCode::invalid_argument. With keys and no measure, every phase
  /// gives the distinct keys.
  /// @code{.cpp}
  /// std::size_t keys[] = {0};
  /// sirius::Measure measures[] = {{sirius::AggregateFunction::count_star, 0, "cnt"}};
  /// auto partial = scan->aggregate(sirius::AggregatePhase::partial, keys, measures);
  /// if (!partial) return std::unexpected(partial.error());
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> aggregate(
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
      const auto status        = sirius_plan_aggregate(handle_,
                                                static_cast<sirius_aggregate_phase>(phase),
                                                keys.data(),
                                                keys.size(),
                                                descriptors.data(),
                                                descriptors.size(),
                                                &result,
                                                &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// End a stage by sending this node's rows through exchange `exchange_id`, the number
  /// both ends of the exchange share. The stage is named after it: `S<exchange_id>`.
  /// The result is a terminal and cannot be the input of another node. A key out of range
  /// or repeated, a hash without keys, a gather to a set of more than one worker, a
  /// broadcast with keys, or a terminal input returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto sink = partial->exchange_sink(2, sirius::Exchange::hash({0}, *merges));
  /// if (!sink) return std::unexpected(sink.error());
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> exchange_sink(
    std::uint32_t exchange_id, const Exchange& exchange) const noexcept
  {
    const auto routing       = c_exchange(exchange);
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status =
      sirius_plan_exchange_sink(handle_, exchange_id, &routing, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
  }

  /// Start a stage with the rows of exchange `exchange_id`. The schema declares the columns
  /// that arrive, by position. `exchange` is the description the exchange's sink states, whose
  /// targets are the worker set of the stage that reads; the key positions of a hash are
  /// columns of the schema. The source ends once every worker of `senders` has ended the
  /// exchange. A description that its sink would refuse returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto source = sirius::PlanNode::exchange_source(
  ///   2, partial->schema(), sirius::Exchange::hash({0}, *merges), *leaves);
  /// if (!source) return std::unexpected(source.error());
  /// @endcode
  [[nodiscard]] static std::expected<PlanNode, Error> exchange_source(
    std::uint32_t exchange_id,
    const Schema& schema,
    const Exchange& exchange,
    const WorkerSet& senders) noexcept
  {
    const auto routing       = c_exchange(exchange);
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_exchange_source(
      exchange_id, schema.handle_, &routing, senders.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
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
  /// the filter's column, for the scans of this node that name the same id
  /// (scan_parquet_splits()). A column that is not a key position, an id named twice, a wait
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
  [[nodiscard]] std::expected<PlanNode, Error> hash_join(
    const PlanNode& build,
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
      const auto status        = sirius_plan_hash_join(handle_,
                                                build.handle_,
                                                static_cast<sirius_join_type>(type),
                                                probe_keys.data(),
                                                build_keys.data(),
                                                probe_keys.size(),
                                                &stated,
                                                &result,
                                                &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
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
  [[nodiscard]] std::expected<PlanNode, Error> nested_loop_join(
    const PlanNode& build) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status = sirius_plan_nested_loop_join(handle_, build.handle_, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
  }

  /// Share ownership of the build input of a hash join or a nested-loop join, or return an
  /// empty optional for any other node. input() returns a join's probe input.
  /// @code{.cpp}
  /// auto build = joined->build_input();
  /// @endcode
  [[nodiscard]] std::optional<PlanNode> build_input() const noexcept
  {
    auto* borrowed = sirius_plan_node_build_input(handle_);
    if (!borrowed) return std::nullopt;
    sirius_plan_node_retain(borrowed);
    return PlanNode(borrowed);
  }

  /// Order this node's rows by the keys, the first key most significant. The result keeps
  /// this node's schema. No key, a key column out of range or a repeated key column returns
  /// ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// sirius::SortKey keys[] = {{0}, {1}};
  /// auto sorted = merged->sort(keys);
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> sort(std::span<const SortKey> keys) const noexcept
  {
    try {
      std::vector<sirius_sort_key> descriptors;
      descriptors.reserve(keys.size());
      for (const auto& key : keys)
        descriptors.push_back({key.column, key.descending, key.nulls_first});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status =
        sirius_plan_sort(handle_, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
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
  /// sirius::SortKey keys[] = {{0, true}, {1}};
  /// auto first = merged->top_n(100, keys);
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> top_n(std::uint64_t limit,
                                                     std::span<const SortKey> keys) const noexcept
  {
    try {
      std::vector<sirius_sort_key> descriptors;
      descriptors.reserve(keys.size());
      for (const auto& key : keys)
        descriptors.push_back({key.column, key.descending, key.nulls_first});
      sirius_plan_node* result = nullptr;
      sirius_error* diagnostic = nullptr;
      const auto status        = sirius_plan_top_n(
        handle_, limit, descriptors.data(), descriptors.size(), &result, &diagnostic);
      if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
      return PlanNode(result);
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    } catch (const std::length_error&) {
      return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    }
  }

  /// End a stage by returning this node's rows to the caller under a name. The result is a
  /// terminal and cannot be the input of another node.
  /// @code{.cpp}
  /// auto result = source->output("result");
  /// if (!result) return std::unexpected(result.error());
  /// @endcode
  [[nodiscard]] std::expected<PlanNode, Error> output(std::string_view name) const noexcept
  {
    sirius_plan_node* result = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status = sirius_plan_output(handle_, name.data(), name.size(), &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PlanNode(result);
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
  /// Share ownership of the input node, or return an empty optional for a scan or an
  /// exchange source. A filter, a project node, an aggregate, a sort, a top-N, an exchange sink
  /// and an output have one, and a hash join and a nested-loop join give their probe input.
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
  static sirius_exchange c_exchange(const Exchange& exchange) noexcept
  {
    return {
      exchange.mode_, exchange.keys_.data(), exchange.keys_.size(), exchange.targets_.handle_};
  }
  static std::vector<sirius_runtime_filter> runtime_filters(std::span<const RuntimeFilter> filters)
  {
    std::vector<sirius_runtime_filter> descriptors;
    descriptors.reserve(filters.size());
    for (const auto& filter : filters)
      descriptors.push_back(
        {filter.id, filter.column, static_cast<sirius_filter_wait>(filter.wait)});
    return descriptors;
  }
  sirius_plan_node* handle_;
  friend class Plan;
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
  /// auto plan = sirius::Plan::from_root(*filtered);
  /// if (!plan) return std::unexpected(plan.error());
  /// @endcode
  [[nodiscard]] static std::expected<Plan, Error> from_root(const PlanNode& root) noexcept
  {
    sirius_plan* result      = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_from_root(root.handle_, &result, &diagnostic);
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

  /// Create the instance form of one stage: the plan that `worker` runs. `terminal` is the
  /// stage's exchange sink or output, which names the stage: `S<k>` for the sink of exchange
  /// k, and `S:<output name>` for an output. Every worker of the set gets its own instance;
  /// instances of a stage differ in what the host gives each worker, such as its scan splits.
  /// A node that is not a terminal, or a worker index at or beyond the size of its set,
  /// returns ErrorCode::invalid_argument.
  /// @code{.cpp}
  /// auto instance = sirius::Plan::create_instance(leaves->at(3), *sink);
  /// if (!instance) return std::unexpected(instance.error());
  /// @endcode
  [[nodiscard]] static std::expected<Plan, Error> create_instance(const Worker& worker,
                                                                  const PlanNode& terminal) noexcept
  {
    sirius_plan* result      = nullptr;
    sirius_error* diagnostic = nullptr;
    const auto status        = sirius_plan_create_instance(
      terminal.handle_, worker.set.handle_, worker.index, &result, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return Plan(result);
  }

  /// Return the worker number an instance plan runs as, or an empty optional for a plan
  /// made by from_root().
  /// @code{.cpp}
  /// auto worker = instance->worker();
  /// @endcode
  [[nodiscard]] std::optional<std::size_t> worker() const noexcept
  {
    if (!sirius_plan_is_instance(handle_)) return std::nullopt;
    return sirius_plan_instance_worker(handle_);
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

 private:
  explicit Plan(sirius_plan* owned) noexcept : handle_(owned) {}
  sirius_plan* handle_;
};
}  // namespace sirius
