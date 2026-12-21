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
#include "expression_evaluator/query_policy.hpp"

// sirius
#include <expression/ast/node.hpp>  // sirius::ast::node + 11 alternative types
#include <expression_evaluator/expression_evaluator_strategy.hpp>
#include <expression_evaluator/like_multiliteral.hpp>
#include <expression_evaluator/nvrtc/nvrtc_project_sink.hpp>
#include <expression_evaluator/nvrtc/supportability.hpp>
#include <expression_evaluator/query_caches.hpp>

// cudf
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <variant>

// cuda
#include <cuda/memory_resource>
#include <cuda/stream>

// standard library
#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace sirius {

/**
 * @brief The AND of a scan's Filter Set (the filters DuckDB pushed into the scan), or what is left
 * of it after the scan applied some of the filters, as the predicate of an @c expression_evaluator.
 * Non-owning.
 */
struct filter_set_predicate {
  sirius::ast::node const* predicate;  ///< The predicate, which must outlive the evaluator.
};

/**
 * @brief The expression_evaluator is responsible for evaluating Sirius AST expressions on the GPU
 * using cuDF.
 *
 * It builds a tree of AST trees whose edges are 'AST breakers', i.e., expression
 * operations that don't have cuDF AST equivalents (e.g., LIKE, SUBSTRING, CASE, etc.). Each AST
 * tree is then interpreted or JIT-compiled with cuDF to produce the final result. If the
 * expression_evaluator_strategy is MATERIALIZE, expression nodes use direct unary/binary kernels;
 * floating comparisons use a small interpreted AST to preserve NaN semantics, never AST JIT.
 * To control how many nodes should be in an AST tree before we
 * evaluate in AST mode (rather than MATERIALIZE mode), toggle the `min_ast_size` parameter in the
 * constructor.
 */
class expression_evaluator {
  using expr_ref = std::reference_wrapper<cudf::ast::expression const>;

 public:
  static constexpr std::size_t default_min_ast_size = 2;
  /// All-constant IN lists longer than this use a `cudf::contains` lookup under every strategy
  /// instead of a chain of equality comparisons, which is faster for long lists and keeps the cuDF
  /// JIT kernel's input count, and so its compile time, small.
  static constexpr std::size_t max_ast_in_list_size = 16;
  /// Under AST_JIT, a subtree that lowers to more cuDF AST operators than this does not become one
  /// AST: its operands are evaluated separately, each as its own AST when it fits, and combined
  /// with unary/binary kernels. Every operand of an AST is a separate input of the cuDF JIT
  /// kernel, so this bounds the kernel's size and compile time.
  static constexpr std::size_t max_ast_jit_op_count = 128;

  /**
   * @brief The result of adding an expression to the executor's AST tree.
   *
   * It stores the reference to the AST node corresponding to the expression, as well as the indices
   * of any temporary scalars or columns that need to be kept alive for the AST node to be valid.
   * When the tree to which this AST node belongs is evaluated, these scalars and columns are
   * released.
   */
  struct ast_result {
    expr_ref expr;  ///< The reference to the AST node corresponding to the expression.
    std::vector<std::size_t> temp_scalar_indices;  ///< The indices of the temp scalars that need to
                                                   ///< be kept alive for this AST expression.
    std::vector<std::size_t> temp_column_indices;  ///< The indices of the temp columns that need to
                                                   ///< be kept alive for this AST expression.

    /**
     * @brief Construct an ast_result with the given AST node reference and no temporary scalars or
     * columns
     *
     * @param e The reference to the AST node corresponding to the expression
     */
    ast_result(expr_ref e) : expr(e) {}

    /**
     * @brief Construct an ast_result with the given AST node reference and scalar and column
     * indices.
     *
     * @param e The reference to the AST node corresponding to the expression
     * @param scalar_indices The indices of the temp scalars that need to be kept alive for this AST
     * expression.
     * @param column_indices The indices of the temp columns that need to be kept alive for this AST
     * expression.
     */
    ast_result(expr_ref e,
               std::vector<std::size_t> scalar_indices,
               std::vector<std::size_t> column_indices)
      : expr(e),
        temp_scalar_indices(std::move(scalar_indices)),
        temp_column_indices(std::move(column_indices))
    {
    }
  };

  /**
   * @brief The result placeholder for executing an expression.
   *
   * It holds either 1) an ast_result if the expression was added to the AST tree,
   *                 2) a cudf::column_view if the expression is a BOUND_REFERENCE evaluated in
   *                    MATERIALIZE mode,
   *                 3) a std::unique_ptr<cudf::scalar> if the expression is a BOUND_CONSTANT
   *                    evaluated in MATERIALIZE mode.
   *                 4) a std::unique_ptr<cudf::column> if the expression is an interior
   *                    node evaluated in MATERIALIZE mode.
   */
  struct evaluate_result {
    std::variant<ast_result,
                 cudf::column_view,
                 std::unique_ptr<cudf::scalar>,
                 std::unique_ptr<cudf::column>>
      payload;

    evaluate_result() = delete;

    /// @brief Constructs an evaluate_result holding an AST expression reference.
    evaluate_result(ast_result ast_payload) : payload(std::move(ast_payload)) {}

    /// @brief Constructs an evaluate_result holding a non-owning column view (e.g. a bound
    /// reference in MATERIALIZE mode).
    evaluate_result(cudf::column_view column_view_payload) : payload(column_view_payload) {}

    /// @brief Constructs an evaluate_result holding an owning scalar (e.g. a bound constant in
    /// MATERIALIZE mode).
    evaluate_result(std::unique_ptr<cudf::scalar> scalar_payload)
      : payload(std::move(scalar_payload))
    {
    }

    /// @brief Constructs an evaluate_result holding an owning column (e.g. an interior expression
    /// node evaluated in MATERIALIZE mode).
    evaluate_result(std::unique_ptr<cudf::column> column_payload)
      : payload(std::move(column_payload))
    {
    }

    /// @brief Returns true if the payload holds an ast_result.
    [[nodiscard]] bool is_ast() const { return std::holds_alternative<ast_result>(payload); }

    /// @brief Returns true if the payload holds a cudf::scalar.
    [[nodiscard]] bool is_scalar() const
    {
      return std::holds_alternative<std::unique_ptr<cudf::scalar>>(payload);
    }

    /// @brief Returns true if the payload holds a cudf::column_view.
    [[nodiscard]] bool is_column_view() const
    {
      return std::holds_alternative<cudf::column_view>(payload);
    }

    /// @brief Returns true if the payload holds an owned cudf::column.
    [[nodiscard]] bool is_owned_column() const
    {
      return std::holds_alternative<std::unique_ptr<cudf::column>>(payload);
    }

    /**
     * @brief Returns the AST expression reference from the payload.
     * @throws std::runtime_error if the payload does not hold an ast_result.
     */
    [[nodiscard]] expr_ref get_expr() const;

    /**
     * @brief Returns a const reference to the cudf::scalar held by the payload.
     * @throws std::runtime_error if the payload does not hold a cudf::scalar.
     */
    [[nodiscard]] cudf::scalar const& get_scalar() const;

    /**
     * @brief Returns a column_view of the result.
     *
     * If the payload holds a cudf::column_view, it is returned directly. If it holds a
     * std::unique_ptr<cudf::column>, a view of the owned column is returned.
     *
     * @throws std::runtime_error if the payload holds an ast_result or a cudf::scalar.
     */
    [[nodiscard]] cudf::column_view get_column_view() const;

    /**
     * @brief Moves the owned cudf::column out of the payload.
     * @throws std::runtime_error if the payload does not hold a std::unique_ptr<cudf::column>.
     */
    [[nodiscard]] std::unique_ptr<cudf::column> release_column();
  };

  /**
   * @brief The mode in which to evaluate an expression.
   *
   * This is used internally by the expression executor to switch between trying to add expression
   * nodes to the AST tree or materializing them as cudf::columns during execution. The mode is
   * determined by the expression_evaluator_strategy and the min_ast_size parameters of the
   * constructor, but can also be overridden for individual expressions by passing the desired mode
   * to the evaluate method. Note that if an expression is executed in AST mode, it is added to the
   * AST tree and the result is an ast_result; if it is executed in MATERIALIZE mode, it is executed
   * directly and the result is a column or scalar. The evaluation_mode parameter of the evaluate
   * method is just a hint and is not strictly enforced, e.g., if you pass evaluation_mode::AST but
   * the expression node is an AST breaker, it will be executed in MATERIALIZE mode instead.
   */
  enum class evaluation_mode {
    AST,
    MATERIALIZE,
  };

  /**
   * @brief Construct a expression_evaluator with the given set of expressions (for PROJECTION
   * operators).
   *
   * @param expressions The expressions to evaluate.
   * @param resource_ref The ::cuda::mr::device_resource_ref to pass to cuDF APIs for allocations.
   * @param stream The ::cuda::stream_ref in which to evaluate any cuDF operations.
   * @param policy Expression strategy and regex JIT policy, copied from the query snapshot.
   * Standalone callers use fixed defaults; SQL execution passes its policy explicitly.
   * @param min_ast_size The minimum number of nodes in an AST tree before we switch from
   * MATERIALIZE mode to AST mode. If an expression subtree rooted at a given node produces an AST
   * with N operators and N < min_ast_size, the expression will be evaluated operator-by-operator
   * (in MATERIALIZE mode). Otherwise, the executor will try to evaluate the expression subtree by
   * adding nodes to the AST tree.
   * @param like_swar_fastpath Whether eligible multi-literal LIKE expressions use the SWAR kernel.
   * @param expression_caches Query-owned expression caches shared across task-local evaluators. A
   * null value creates evaluator-local caches.
   */
  expression_evaluator(
    duckdb::vector<std::unique_ptr<sirius::ast::node>> const& expressions,
    ::cuda::mr::device_resource_ref resource_ref = cudf::get_current_device_resource_ref(),
    ::cuda::stream_ref stream                    = cudf::get_default_stream(),
    expression_query_policy policy               = {},
    std::size_t min_ast_size                     = default_min_ast_size,
    bool like_swar_fastpath                      = false,
    std::shared_ptr<expression_query_caches const> expression_caches = nullptr);

  /**
   * @brief Construct a expression_evaluator with the given expression (for FILTER operators).
   *
   * @param expression The expressions to evaluate.
   * @param resource_ref The ::cuda::mr::device_resource_ref to pass to cuDF APIs for allocations.
   * @param stream The ::cuda::stream_ref in which to evaluate any cuDF operations.
   * @param policy Expression strategy and regex JIT policy, copied from the query snapshot.
   * Standalone callers use fixed defaults; SQL execution passes its policy explicitly.
   * @param min_ast_size The minimum number of nodes in an AST tree before we switch from
   * MATERIALIZE mode to AST mode. If an expression subtree rooted at a given node produces an AST
   * with N operators and N < min_ast_size, the expression will be evaluated operator-by-operator
   * (in MATERIALIZE mode). Otherwise, the executor will try to evaluate the expression subtree by
   * adding nodes to the AST tree.
   * @param like_swar_fastpath Whether eligible multi-literal LIKE expressions use the SWAR kernel.
   * @param expression_caches Query-owned expression caches shared across task-local evaluators. A
   * null value creates evaluator-local caches.
   */
  expression_evaluator(
    sirius::ast::node const& expression,
    ::cuda::mr::device_resource_ref resource_ref = cudf::get_current_device_resource_ref(),
    ::cuda::stream_ref stream                    = cudf::get_default_stream(),
    expression_query_policy policy               = {},
    std::size_t min_ast_size                     = default_min_ast_size,
    bool like_swar_fastpath                      = false,
    std::shared_ptr<expression_query_caches const> expression_caches = nullptr);

  /**
   * @brief Non-owning ctor for call sites that hold a raw sirius::ast::node pointer
   * (e.g., NLJ lambda over cuDF expressions, parquet scan filter pushdown).
   *
   * The caller retains ownership; the executor only reads from the node tree.
   *
   * @param like_swar_fastpath Whether eligible multi-literal LIKE expressions use the SWAR kernel.
   * @param expression_caches Query-owned expression caches shared across task-local evaluators. A
   * null value creates evaluator-local caches.
   */
  expression_evaluator(
    sirius::ast::node const* expression,
    ::cuda::mr::device_resource_ref resource_ref = cudf::get_current_device_resource_ref(),
    ::cuda::stream_ref stream                    = cudf::get_default_stream(),
    expression_query_policy policy               = {},
    std::size_t min_ast_size                     = default_min_ast_size,
    bool like_swar_fastpath                      = false,
    std::shared_ptr<expression_query_caches const> expression_caches = nullptr);

  /**
   * @brief Construct an expression_evaluator for the predicate of a scan's Filter Set.
   *
   * DuckDB runs the filters of a Filter Set separately, cheapest first by a static estimate, after
   * skipping row groups by zone map, so no order of the AND's operands is DuckDB's. Under
   * `NVRTC_JIT` a filter therefore raises Overflow Poison only on the rows that no other filter of
   * the set excludes, in whatever order the filters are written; an AND directly under the
   * predicate's AND belongs to the set. A filter whose operation throws an error is evaluated
   * again on the rows the other filters keep, so the error is raised only if every order of the
   * filters raises it. Within one filter DuckDB keeps the written order, so an OR raises such an
   * error only for the rows its earlier operands leave undecided.
   * select(), select_with_survivors() and evaluate() all evaluate the predicate this way, and only
   * the truth of each row of evaluate()'s column is meaningful.
   *
   * A predicate DuckDB evaluates in one FILTER operator takes the other constructors: its operands
   * run in their written order.
   *
   * @param filters The predicate; the caller retains ownership.
   * @param like_swar_fastpath Whether eligible multi-literal LIKE expressions use the SWAR kernel.
   * @param expression_caches Query-owned expression caches shared across task-local evaluators. A
   * null value creates evaluator-local caches.
   */
  explicit expression_evaluator(
    filter_set_predicate filters,
    ::cuda::mr::device_resource_ref resource_ref = cudf::get_current_device_resource_ref(),
    ::cuda::stream_ref stream                    = cudf::get_default_stream(),
    expression_query_policy policy               = {},
    std::size_t min_ast_size                     = default_min_ast_size,
    bool like_swar_fastpath                      = false,
    std::shared_ptr<expression_query_caches const> expression_caches = nullptr);

  /**
   * @brief Non-owning ctor for a pre-filtered list of expressions (e.g. the projection operator's
   * subset of select_list entries that actually need evaluation, after pulling out pure
   * BOUND_REF passthroughs).
   *
   * The caller retains ownership of the nodes; the executor only reads from them. The output
   * table produced by evaluate() contains one column per entry in @p expressions, in the same
   * order.
   *
   * @param like_swar_fastpath Whether eligible multi-literal LIKE expressions use the SWAR kernel.
   * @param expression_caches Query-owned expression caches shared across task-local evaluators. A
   * null value creates evaluator-local caches.
   */
  expression_evaluator(
    std::vector<sirius::ast::node const*> expressions,
    ::cuda::mr::device_resource_ref resource_ref = cudf::get_current_device_resource_ref(),
    ::cuda::stream_ref stream                    = cudf::get_default_stream(),
    expression_query_policy policy               = {},
    std::size_t min_ast_size                     = default_min_ast_size,
    bool like_swar_fastpath                      = false,
    std::shared_ptr<expression_query_caches const> expression_caches = nullptr);

  /**
   * @brief Executes the current set of expressions against the given input batch and emits a new
   * output batch with the results.
   *
   * @param input The read-only locked input batch against which to evaluate expressions.
   * @return A new idle batch containing the results of expression evaluation.
   */
  std::unique_ptr<cudf::table> evaluate(cudf::table_view input);

  /**
   * @brief Select the rows passing the predicate, materializing only @p output_indices.
   *
   * The predicate is evaluated over the full @p input, so columns referenced only by the
   * predicate (pure filter columns) are available to it but are never materialized in the
   * result. Output column @c i is the filtered @p input column @c output_indices[i], so the
   * caller controls both projection and column order in a single gather.
   *
   * @param input The read-only locked input batch from which to select rows.
   * @param output_indices Indices into @p input's columns to materialize, in output order.
   *        Must be non-empty: a 0-column result cannot carry a row count, so count(*)-style
   *        filters with no output columns must use the all-columns select() overload.
   * @return A new idle batch containing the selected rows and columns.
   */
  std::unique_ptr<cudf::table> select(cudf::table_view input,
                                      std::span<cudf::size_type const> output_indices);

  /**
   * @brief select(), plus the positions of the rows that survived.
   *
   * @p survivors comes back as an INT32 column holding the input row index of
   * each output row, ascending. Its purpose is late materialization: a scan
   * that filters no longer emits its chunk's rows in order, so a pin-order
   * rowid can only be reconstructed from where the survivors were. Costs one
   * extra gather over a row-index sequence, so it is a separate entry point
   * rather than a widening of select().
   */
  std::unique_ptr<cudf::table> select_with_survivors(
    cudf::table_view input,
    std::span<cudf::size_type const> output_indices,
    std::unique_ptr<cudf::column>& survivors);

  /**
   * @brief Selects rows from the input batch based on the executor's (singular) expression.
   *
   * @param input The read-only locked input batch from which to select rows.
   * @return A new idle batch containing the selected rows.
   *
   * @note This method should only be used when there are no pure filter columns in @p input;
   *       otherwise, the intermediate gather step materializes them unnecessarily.
   */
  std::unique_ptr<cudf::table> select(cudf::table_view input);

  /**
   * @brief Makes select() evaluate an AND or OR at the top of the predicate as DuckDB's filter
   * does: each operand only on the rows that earlier operands left undecided.
   *
   * An operand then raises no error for a row that an earlier operand decided. DuckDB keeps the
   * plan's operand order whenever an operand can raise, so this matches DuckDB for a predicate in
   * plan order, such as a FILTER operator's. DuckDB's scans order their filters by cost, so scans
   * leave it off and construct the evaluator from a filter_set_predicate instead, which keeps
   * the written order only within one filter.
   *
   * This covers the errors an operation throws. The Overflow Poison of an `NVRTC_JIT` kernel
   * follows the same rows without it, through Poison Scopes.
   */
  void enable_short_circuit() noexcept { _short_circuit = true; }

  /**
   * @brief Evaluate a single Sirius AST node and return its execution result.
   *
   * Dispatches via std::visit over @p expr's variant to the matching private
   * per-alternative overload; every alternative evaluates natively on the
   * Sirius AST.
   *
   * @param expr The Sirius AST node to evaluate.
   * @param mode AST hint vs. MATERIALIZE hint; honored only where the node kind
   *             supports AST mode. AST breakers (case_expr, coalesce, op_try,
   *             etc.) always materialize regardless of the hint.
   * @param position `condition` for an expression DuckDB evaluates as a condition: a filter
   * predicate, a CASE WHEN, or an AND/OR operand of one. Only the truth of each row of the result
   * is then meaningful. Under NVRTC_JIT an AND or OR in a condition runs a later operand that can
   * raise only on the rows the earlier operands leave undecided, in one kernel when a kernel can
   * compute it; anything else is evaluated as a value. `filter_set` for the predicate of a Filter
   * Set: under NVRTC_JIT an AND keeps the Overflow Poison of an operand only on the rows no other
   * operand excludes, an OR is a condition, and only the truth of each row of the result is
   * meaningful.
   */
  evaluate_result evaluate(sirius::ast::node const& expr,
                           evaluation_mode mode             = evaluation_mode::AST,
                           nvrtc::operand_position position = nvrtc::operand_position::value);

  /// Number of numeric restoration casts issued by the most recent top-level evaluation.
  /// Exposed so tests can verify repeated references share one cached restoration.
  [[nodiscard]] std::size_t restored_reference_cast_count_for_testing() const noexcept
  {
    return _restored_reference_cast_count;
  }

  /// Number of comparison/BETWEEN nodes the most recent top-level evaluation executed directly on
  /// a narrowed carrier (no restoration cast). Exposed so tests can verify the narrow-domain path
  /// engaged instead of merely producing correct results through a restore.
  [[nodiscard]] std::size_t narrow_domain_comparison_count_for_testing() const noexcept
  {
    return _narrow_domain_comparison_count;
  }

  /// Number of AST JIT evaluations over the evaluator lifetime, for backend-selection tests.
  [[nodiscard]] std::size_t ast_jit_evaluation_count_for_testing() const noexcept
  {
    return _ast_jit_evaluation_count;
  }

  /// Number of shared LIKE-cache lookups over the evaluator lifetime.
  [[nodiscard]] std::size_t like_shared_cache_lookup_count_for_testing() const noexcept
  {
    return _like_shared_cache_lookup_count;
  }

  /// Number of Materialization Boundaries evaluated as `NVRTC_JIT` kernel inputs over the
  /// evaluator lifetime.
  [[nodiscard]] std::size_t materialization_boundary_count_for_testing() const noexcept
  {
    return _materialization_boundary_count;
  }

  /// Number of CASE, COALESCE and predicate AND or OR evaluations that ran row-selectively over the
  /// evaluator lifetime, for tests that tell a selective retry from an eager success.
  [[nodiscard]] std::size_t selective_evaluation_count_for_testing() const noexcept
  {
    return _selective_evaluation_count;
  }

 private:
  using like_classification_memo =
    std::map<std::string, like_multiliteral_cache::entry_ptr, std::less<>>;

  std::vector<sirius::ast::node const*> _ast_expressions;  ///< The AST expressions to evaluate
  const expression_query_policy _policy;  ///< Immutable policy retained for every evaluation
  ::cuda::mr::device_resource_ref _mr;  ///< The allocator to pass to cudf APIs for any allocations
  ::cuda::stream_ref _stream{
    cudaStream_t{}};          ///< The stream in which to evaluate any cuDF operations
  std::size_t _min_ast_size;  ///< The minimum number of nodes in an AST tree before we switch from
                              ///< MATERIALIZE mode to AST mode
  bool _like_swar_fastpath;   ///< Whether eligible multi-literal LIKE expressions use SWAR
  std::shared_ptr<expression_query_caches const> _expression_caches;
  /// How DuckDB evaluates the predicate of select(): `condition` in a FILTER operator, `filter_set`
  /// for a scan's Filter Set.
  nvrtc::operand_position _predicate_position{nvrtc::operand_position::condition};
  like_classification_memo _like_classifications;
  std::size_t _like_shared_cache_lookup_count{0};
  std::size_t _ast_jit_evaluation_count{0};
  std::size_t _materialization_boundary_count{0};
  std::size_t _selective_evaluation_count{0};
  bool _in_eager_conditional{false};  ///< An enclosing conditional's eager pass, which retries
  bool _in_selective_pass{false};     ///< This evaluator runs part of a selective pass
  bool _short_circuit{false};         ///< select() short-circuits a top-level AND or OR
  cudf::table_view _input_table;      ///< The input table for expression evaluation
  std::vector<std::unique_ptr<cudf::column>>
    _output_columns;  ///< The output columns generated by expression evaluation (one per
                      ///< expression)

  cudf::ast::tree
    _ast_tree;  ///< The AST tree maintaining the set of AST nodes during expression evaluation.
  std::vector<std::unique_ptr<cudf::scalar>>
    _temp_scalars;  ///< The temporary scalars that need to be kept alive for the AST nodes in
                    ///< _ast_tree.
  std::vector<std::unique_ptr<cudf::column>>
    _temp_columns;  ///< The temporary columns that need to be kept alive for the AST nodes in
                    ///< _ast_tree.

  // Numeric reference restorations live in _temp_columns so AST references address them through the
  // combined-table layout. AST results built over these cache entries deliberately advertise no
  // releasable indices to release_temporaries: a restoration stays alive for the whole top-level
  // evaluation.
  struct restored_reference_cache_entry {
    std::uint32_t column_index;     ///< The index of the input column in the original table
    cudf::data_type target_type;    ///< The target type for the numeric restoration
    std::size_t temp_column_index;  ///< The index of the CAST temporary column in _temp_columns
  };
  std::vector<restored_reference_cache_entry> _restored_reference_cache;
  std::size_t _restored_reference_cast_count{0};   ///< For observability/testing
  std::size_t _narrow_domain_comparison_count{0};  ///< For observability/testing

  /// Measured magnitude bounds of HUGEINT input columns, shared by every expression of one
  /// top-level evaluation; nullopt where the bound could not be established.
  std::vector<std::pair<std::uint32_t, std::optional<unsigned __int128>>> _hugeint_reference_bounds;

  [[nodiscard]] like_multiliteral_cache::entry_ptr const& get_or_classify_like(
    std::string_view pattern);

  /// An upper bound on |v| over every value @p node can produce, from constants, the types of
  /// integer casts and measured HUGEINT input columns; nullopt when unknown or not below 2^127.
  [[nodiscard]] std::optional<unsigned __int128> hugeint_magnitude_bound(
    sirius::ast::node const& node);

  /// Throws not_implemented_exception, falling back to DuckDB, when the HUGEINT ADD, SUB or MUL
  /// @p call could pass 2^127. cuDF wraps where DuckDB raises an overflow error.
  void require_hugeint_arithmetic_in_range(sirius::ast::function_call const& call,
                                           evaluate_result const& left,
                                           evaluate_result const& right);

  // Evaluate the executor's single boolean predicate over @p input and return the resulting
  // mask column (the sole column of evaluate()'s output). Shared by both select() overloads.
  std::unique_ptr<cudf::column> compute_mask(cudf::table_view input);

  // Evaluates every expression over @p input, as evaluate(input) documents. @p position says how
  // DuckDB evaluates the expressions: a projection list as values, a filter predicate as a
  // condition, of which only the truth of each row is meaningful.
  std::unique_ptr<cudf::table> evaluate_roots(cudf::table_view input,
                                              nvrtc::operand_position position);

  // Materialize a single evaluate_result into an owned cudf::column matching @p expr's declared
  // return type.
  std::unique_ptr<cudf::column> materialize_result_column(sirius::ast::node const& expr,
                                                          evaluate_result result);

  // Pre-evaluated in-tree Materialization Boundaries and the augmented input table view binding
  // them to synthetic column indices.
  struct materialized_boundary_state {
    std::vector<std::unique_ptr<cudf::column>> boundary_cols;
    std::vector<cudf::column_view> combined_views;
    nvrtc::boundary_column_map boundary_map;

    [[nodiscard]] cudf::table_view combined_table() const noexcept
    {
      return cudf::table_view{combined_views};
    }
  };

  // Evaluates the Materialization Boundaries of an nvrtc::compile_plan into columns appended to the
  // input in plan order, or returns std::nullopt when a kernel cannot read one of those columns.
  // Each boundary is evaluated in a Poison Scope of its own, and its Poison Mask goes with its
  // column.
  [[nodiscard]] std::optional<materialized_boundary_state> evaluate_materialization_boundaries(
    std::span<sirius::ast::node const* const> boundaries);

  // The boundary map and this evaluator's LIKE policy, as the NVRTC_JIT sinks take them.
  [[nodiscard]] nvrtc::sink_options nvrtc_sink_options(
    nvrtc::boundary_column_map const* boundary_map = nullptr);

  // Runs `run` over the kernel input of `plan`: the input table, with the plan's evaluated
  // Materialization Boundaries appended when it has any. Returns std::nullopt, without running
  // `run`, when a kernel cannot read one of those columns.
  template <typename Run>
  std::optional<std::invoke_result_t<Run&, cudf::table_view, nvrtc::boundary_column_map const*>>
  run_compile_plan(nvrtc::compile_plan const& plan, Run&& run);

  // The output of the fused NVRTC_JIT kernel of a projection list: one column per computed root.
  struct nvrtc_projection {
    std::vector<std::size_t> roots;  // The positions in the list of the roots the kernel computed.
    std::unique_ptr<cudf::table> table;  // One column per entry of `roots`, in the same order.
  };

  // Attempt to evaluate, via a single fused NVRTC_JIT kernel, every expression of `expressions`
  // that such a kernel can compute, evaluating the Materialization Boundaries of its plan first.
  // Returns std::nullopt if no fused kernel can compute the projection, including when the
  // signature exceeds CUDA's parameter budget. Boundary evaluation may already have run.
  // The kernel translates the expressions for `position`, and its Overflow Poison goes where
  // deliver_poison() sends it.
  std::optional<nvrtc_projection> try_evaluate_nvrtc_with_boundaries(
    std::span<sirius::ast::node const* const> expressions, nvrtc::operand_position position);

  // Poison Scopes: nvrtc/poison_mask.hpp describes the mechanism.

  // The Poison Mask collecting what is reported while one guarded part of an expression is
  // evaluated, or null where DuckDB evaluates every row.
  nvrtc::poison_mask* _poison_scope{nullptr};

  // The value of a guarded part of an expression and the rows on which it carries Overflow Poison.
  // The value is unspecified on those rows.
  struct guarded_result {
    evaluate_result value;
    nvrtc::poison_mask poison;
  };

  // Evaluates `expr` on the materialize path in a fresh Poison Scope, as evaluate(expr,
  // MATERIALIZE, position) does. The enclosing scope is current again on every path out.
  guarded_result evaluate_guarded(
    sirius::ast::node const& expr,
    nvrtc::operand_position position = nvrtc::operand_position::value);

  // Hands on Overflow Poison that no guard dropped: merges it into the current Poison Scope, or
  // raises invalid_input_exception when there is none. Does nothing for an empty mask.
  void deliver_poison(nvrtc::poison_mask poison);

  // nvrtc::poison_mask::select over an evaluation result: a scalar `selector` stands for every row.
  [[nodiscard]] nvrtc::poison_mask select_poison(evaluate_result const& selector,
                                                 nvrtc::row_test test,
                                                 nvrtc::poison_mask passing,
                                                 nvrtc::poison_mask failing);

  // Attempt to evaluate a single boolean filter predicate via the NVRTC_JIT FilterSink kernel
  // (using Sparse-to-Dense Compaction), evaluating the Materialization Boundaries of its plan
  // first. Returns std::nullopt if no kernel can compute the predicate. Boundary evaluation may
  // already have run.
  std::optional<std::unique_ptr<cudf::table>> try_select_nvrtc_with_boundaries(
    cudf::table_view input,
    cudf::table_view projected_input,
    std::unique_ptr<cudf::column>* out_survivors = nullptr);

  // Whether a node whose subtree lowers to @p ast_op_count cuDF AST operators is evaluated as part
  // of an AST: always when an enclosing AST requested it, otherwise when the subtree reaches
  // _min_ast_size and, under AST_JIT, stays within max_ast_jit_op_count. An enclosing AST's count
  // includes its operands', so an AST started within the limit stays within it. Callers check the
  // strategy themselves.
  [[nodiscard]] bool joins_ast(std::size_t ast_op_count, evaluation_mode mode) const noexcept;

  // Execute the AST tree rooted at the given expression reference and return the result as a
  // column.
  std::unique_ptr<cudf::column> evaluate_ast(expr_ref root_expr);

  /**
   * @brief Stores a materialized column as a temporary and returns an ast_result referencing it.
   *
   * This is used by AST breakers (e.g. CASE, unsupported CAST) that cannot represent their logic
   * as cudf AST nodes. When called with evaluation_mode::AST from a parent expression, they
   * materialize their result, stash it in _temp_columns, and return an ast_result with a
   * column_reference pointing to the temp column's index in the combined table.
   */
  evaluate_result materialize_as_ast_column(std::unique_ptr<cudf::column> column);

  /**
   * @brief Evaluates @p expr in MATERIALIZE mode and broadcasts a scalar result to a column with
   * one row per input row.
   *
   * Use it for operands that a handler reads as a column. DuckDB can leave a constant operand
   * unfolded: statistics propagation reduces `coalesce(<non-null constant>, x)` to the constant
   * after constant folding has run, leaving e.g. `month(DATE '2020-02-01')`.
   */
  evaluate_result evaluate_as_column(sirius::ast::node const& expr);

  // Conditional evaluation (CASE, COALESCE, and AND and OR in a predicate). DuckDB evaluates each
  // branch or operand only on the rows that reach it, so it never raises an error for another row.

  /**
   * @brief Returns @p eager, or @p selective when @p eager raises a row-dependent error.
   *
   * @p eager evaluates every branch over every row, which is cheaper but raises for invalid rows a
   * branch does not select. Checked operations raise `invalid_input_exception`, or
   * `not_implemented_exception` when DuckDB must produce the error, and a branch whose type the GPU
   * cannot map raises `duckdb::InvalidInputException`. On any of these, the temporaries of the
   * failed pass are released and @p selective evaluates each branch only on its rows, so an error
   * it raises is legitimate. Other exceptions, such as out-of-memory, propagate.
   *
   * Only the outermost conditional retries. One nested in an eager pass runs @p eager alone and
   * leaves its error to the enclosing retry, and one nested in a selective pass runs @p selective
   * alone, so nested conditionals cost at most one eager and one selective pass at any depth.
   *
   * @param eager_is_exact False when @p eager can raise an error that no retry catches, such as
   * an error() THEN after the first WHEN; @p selective then runs at once.
   */
  evaluate_result with_selective_retry(
    std::function<evaluate_result()> const& eager,
    std::function<std::unique_ptr<cudf::column>()> const& selective,
    bool eager_is_exact = true);

  /// Runs @p evaluation and returns the row-dependent error it raises, one of those that
  /// with_selective_retry() lists, or null when it returns. Other exceptions propagate.
  [[nodiscard]] static std::exception_ptr row_dependent_error(
    std::function<void()> const& evaluation);

  /**
   * @brief Evaluates @p expr on the rows of the input where @p selection is true.
   *
   * A child evaluator evaluates @p expr over a compacted copy of the columns it references, which
   * keeps this evaluator's AST state intact. The result holds one row per selected row, in input
   * order, cast to @p type.
   *
   * @param expr The expression to evaluate.
   * @param selection A null-free BOOL8 column with one row per input row, or nullptr for all rows.
   * @param type The type of the result.
   * @param predicate Evaluates @p expr with evaluate_predicate(), as a WHEN or an operand of a
   * predicate's AND or OR.
   * @return nullptr, without evaluating @p expr, when @p selection selects no row.
   */
  std::unique_ptr<cudf::column> evaluate_on_selected_rows(sirius::ast::node const& expr,
                                                          cudf::column_view const* selection,
                                                          cudf::data_type type,
                                                          bool predicate = false);

  /// Writes the rows of @p value, in order, to the rows of @p target where the null-free
  /// @p selection is true. @p value has one row per true row of @p selection.
  std::unique_ptr<cudf::column> scatter_selected(cudf::column_view const& value,
                                                 cudf::column_view const& target,
                                                 cudf::column_view const& selection);

  /**
   * @brief Evaluates the predicate @p expr on the rows @p candidates selects, or on all rows when
   * it is nullptr.
   *
   * @return A null-free BOOL8 column over all input rows, true where @p expr passed and false
   * elsewhere, or nullptr when @p candidates selects no row.
   */
  std::unique_ptr<cudf::column> evaluate_mask_on_selected_rows(sirius::ast::node const& expr,
                                                               cudf::column const* candidates);

  /// The rows @p candidates selects, or all rows when it is nullptr, where @p decided is false.
  std::unique_ptr<cudf::column> undecided_rows(cudf::column const* candidates,
                                               cudf::column_view const& decided);

  /// @p result as an owned column: a scalar fills every input row and a view is copied.
  std::unique_ptr<cudf::column> to_owned_column(evaluate_result result);

  /// @p column cast to @p type when its type differs. Both types must be fixed-width.
  std::unique_ptr<cudf::column> cast_to_type(std::unique_ptr<cudf::column> column,
                                             cudf::data_type type);

  evaluate_result evaluate_case_eagerly(sirius::ast::case_expr const& expr);
  std::unique_ptr<cudf::column> evaluate_case_selectively(sirius::ast::case_expr const& expr);
  evaluate_result evaluate_coalesce_eagerly(sirius::ast::coalesce const& expr);
  std::unique_ptr<cudf::column> evaluate_coalesce_selectively(sirius::ast::coalesce const& expr);

  /**
   * @brief Evaluates @p expr in MATERIALIZE mode as a predicate, the way DuckDB's Select evaluates
   * a filter or a WHEN.
   *
   * An AND or OR at the top evaluates eagerly. If that raises a row-dependent error, it evaluates
   * each operand only on the rows that earlier operands left undecided, and each operand is itself
   * a predicate. Any other node evaluates as usual. The result is true for the rows that pass, and
   * may read false where a value-context AND or OR reads NULL.
   */
  evaluate_result evaluate_predicate(sirius::ast::node const& expr);
  std::unique_ptr<cudf::column> evaluate_conjunction_selectively(
    sirius::ast::conjunction const& expr);

  /**
   * @brief Evaluates @p expr in MATERIALIZE mode as the predicate of a Filter Set.
   *
   * An AND or OR at the top evaluates eagerly. If that raises a row-dependent error, an OR, which
   * is one filter, evaluates as evaluate_predicate() does. An AND evaluates its filters one after
   * another, each as a predicate on the rows the earlier ones kept, and puts off a filter that
   * raises until the others have run: DuckDB runs the filters in an order the plan does not show,
   * so the error stands only if every order raises it. Any other node evaluates as usual. The
   * result is true for the rows that pass, and may read false where a value-context AND or OR
   * reads NULL.
   */
  evaluate_result evaluate_filter_set_predicate(sirius::ast::node const& expr);
  std::unique_ptr<cudf::column> evaluate_filter_set_selectively(
    sirius::ast::conjunction const& expr);

  // Return a cached strict numeric restoration for one input reference. MATERIALIZE mode receives
  // a non-owning view; AST mode receives a reference to the cache-owned _temp_columns entry.
  evaluate_result get_or_create_restored_reference(std::uint32_t column_index,
                                                   cudf::data_type target_type,
                                                   evaluation_mode mode);

  // Narrow-domain comparison support (compressed materialization). Narrowing is value-preserving
  // (same values, same family, same DECIMAL scale — no offset), so a comparison between a
  // narrowed reference and constants exactly representable in its carrier yields identical
  // results computed at the narrow width. These helpers let comparison/BETWEEN skip the
  // full-column restoration cast for that shape; every ineligible shape falls back to the
  // restore path.
  //
  // Returns the narrowed input carrier when @p column_operand is a reference whose materialized
  // carrier is a strict narrowing of its declared native type AND every entry of @p
  // constant_operands is a constant exactly representable in that carrier (typed NULLs always are).
  // Returns `std::nullopt` otherwise.
  [[nodiscard]] std::optional<cudf::data_type> narrow_domain_carrier(
    sirius::ast::node const& column_operand,
    std::initializer_list<sirius::ast::node const*> constant_operands) const;

  // Return the shared carrier when both operands are in-range references and
  // narrow_domain_reference_pair_eligible accepts their logical types and materialized carriers.
  // Return std::nullopt otherwise.
  [[nodiscard]] std::optional<cudf::data_type> narrow_domain_reference_pair_carrier(
    sirius::ast::node const& lhs, sirius::ast::node const& rhs) const;

  // Evaluate a numeric constant as a scalar of @p carrier (a narrowed integer or fixed-point
  // carrier). Callers must have validated representability via narrow_domain_carrier.
  evaluate_result evaluate_constant_in_carrier(sirius::ast::constant const& expr,
                                               cudf::data_type carrier,
                                               evaluation_mode mode);

  // Park @p device_scalar (a concrete cudf scalar type — cudf::ast::literal's constructors are
  // typed) and return it as an evaluate_result: AST mode emplaces a literal over the scalar and
  // stores the ownership in _temp_scalars, advertising the index for release; MATERIALIZE mode
  // returns the owning scalar directly.
  template <typename ScalarPtr>
  evaluate_result finish_scalar(ScalarPtr device_scalar, evaluation_mode mode)
  {
    if (mode == evaluation_mode::AST) {
      auto const& literal_ref    = _ast_tree.emplace<cudf::ast::literal>(*device_scalar);
      auto const temp_scalar_idx = _temp_scalars.size();
      _temp_scalars.push_back(std::move(device_scalar));
      return evaluate_result(
        ast_result(literal_ref, {temp_scalar_idx}, std::vector<std::size_t>{}));
    }
    return evaluate_result(std::move(device_scalar));
  }

  // Evaluate one comparison/BETWEEN operand: under an engaged @p narrow_carrier, a reference
  // passes through at its materialized narrow width and a constant materializes in the carrier;
  // without one, the operand takes the ordinary dispatch.
  evaluate_result evaluate_narrow_domain_operand(sirius::ast::node const& operand,
                                                 std::optional<cudf::data_type> narrow_carrier,
                                                 evaluation_mode mode);

  // Flatten the AST children's kept-alive temporary indices into one ast_result for the composed
  // expression @p e. Non-AST children contribute nothing.
  [[nodiscard]] static ast_result compose(expr_ref e,
                                          std::initializer_list<evaluate_result const*> children);

  // Release the temporary scalars and columns kept alive by the AST results in @p children.
  void release_temporaries(std::initializer_list<evaluate_result const*> children);

  // Leaf Sirius-AST nodes — dispatch targets for the std::visit-based
  // evaluate(sirius::ast::node, mode) above.
  evaluate_result evaluate(sirius::ast::reference const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::constant const& expr, evaluation_mode mode);

  // Interior Sirius-AST nodes — 11 alternatives total (BOUND_OPERATOR's kinds
  // split across unary_op, coalesce, and in_list).
  evaluate_result evaluate(sirius::ast::between const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::case_expr const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::cast const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::comparison const& expr, evaluation_mode mode);
  // `position` is other than `value` only under NVRTC_JIT; see evaluate(node, mode, position).
  evaluate_result evaluate(sirius::ast::conjunction const& expr,
                           evaluation_mode mode,
                           nvrtc::operand_position position = nvrtc::operand_position::value);
  // The AND of a Filter Set on the materialize path: every operand over all rows in a Poison Scope
  // of its own, and the Overflow Poison of the rows that no operand excludes delivered.
  evaluate_result evaluate_filter_set(sirius::ast::conjunction const& expr);
  // The Kleene AND or OR of two operands of a conjunction, either of which may be a scalar.
  evaluate_result combine_operands(evaluate_result output,
                                   evaluate_result child,
                                   sirius::ast::conjunction::kind op);
  evaluate_result evaluate(sirius::ast::function_call const& expr, evaluation_mode mode);
  // Runs the function's libcudf kernel, whose result may be narrower than the declared type.
  evaluate_result evaluate_function_kernel(sirius::ast::function_call const& expr);
  evaluate_result evaluate(sirius::ast::unary_op const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::coalesce const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::in_list const& expr, evaluation_mode mode);
  evaluate_result evaluate(sirius::ast::aggregate const& expr, evaluation_mode mode);
};

}  // namespace sirius
