// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Context-free construction and inspection of immutable physical plans.
 */
#pragma once
#include <sirius-c/plan/plan.h>
#include <sirius/schema.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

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
  parquet_scan = SIRIUS_NODE_PARQUET_SCAN,
  filter       = SIRIUS_NODE_FILTER,
  output       = SIRIUS_NODE_OUTPUT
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
  friend class Relation;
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
    switch (node.kind()) {
      case PlanNodeKind::parquet_scan:
      case PlanNodeKind::filter: return Relation(node);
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
