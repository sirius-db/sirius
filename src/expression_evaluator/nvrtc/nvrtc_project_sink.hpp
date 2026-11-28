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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <expression/ast/node.hpp>
#include <expression_evaluator/like_multiliteral.hpp>
#include <expression_evaluator/nvrtc/boundary_column_map.hpp>
#include <expression_evaluator/nvrtc/constant_pool_cache.hpp>
#include <expression_evaluator/nvrtc/poison_mask.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

/**
 * @file
 * @brief The `NVRTC_JIT` entry points of @c expression_evaluator that run one fused kernel:
 *        `evaluate_project_sink` for a projection list and `evaluate_filter_sink` for a filter
 *        predicate.
 *
 * `expression_evaluator` first plans each kernel with `plan_project_sink` or `plan_filter_sink`
 * (`supportability.hpp`), evaluates the plan's Materialization Boundaries, and passes their columns
 * through the `boundary_column_map` in `sink_options`.
 *
 * Both sinks raise the Overflow Poison that reaches them. `expression_evaluator` also runs
 * `evaluate_project_sink` for a Nested Kernel, whose rows a guard outside the kernel may exclude;
 * with `poison_delivery::report` such a kernel returns its poisoned rows as a `poison_mask`
 * (`poison_mask.hpp`) and leaves the decision to the evaluator.
 */

namespace sirius::nvrtc {

/** @brief Per-evaluation options shared by both @c evaluate_project_sink and @c
 * evaluate_filter_sink. */
struct sink_options {
  boundary_column_map const* boundary_map{
    nullptr};  ///< Pre-evaluated Materialization Boundary nodes mapped to synthetic column
               ///< indices in the input, or null when the input is the original table.
  bool like_swar_fastpath{false};   ///< Whether constant `%lit%...%` patterns may use the SWAR
                                    ///< matcher (the `like_swar_fastpath` setting).
  like_classifier classify_like{};  ///< The evaluator's memoized pattern classification.
  constant_pool_cache const* constant_pools{
    nullptr};  ///< The query's constant pool copies; required when a kernel has a non-empty
               ///< string constant or a Constant List.
  bool fuse_multiply_add{false};  ///< Whether the kernels are compiled with fused multiply-add
                                  ///< (the `nvrtc_jit_fuse_multiply_add` setting).
};

/** @brief What a `ProjectSink` kernel does with the Overflow Poison that reaches it. */
enum class poison_delivery : std::uint8_t {
  raise,   ///< Raise the SQL error: DuckDB evaluates every row of the kernel's expressions.
  report,  ///< Return the poisoned rows as a `poison_mask`: an outside guard may exclude them.
};

/**
 * @brief How `expression_evaluator` uses one `ProjectSink` kernel; the default is a projection
 * list.
 */
struct project_sink_mode {
  /**
   * @brief How DuckDB evaluates the expressions. `condition` translates each with
   * `translation_context::produce_condition`, so only the truth of each output is meaningful.
   */
  operand_position roots{operand_position::value};
  /** @brief Where the Overflow Poison of the outputs goes. */
  poison_delivery poison{poison_delivery::raise};
};

/** @brief Result of @c evaluate_project_sink. */
struct project_sink_result {
  std::unique_ptr<cudf::table> table;  ///< One column per expression, in projection order.
  std::size_t narrow_domain_comparison_count{0};  ///< Comparisons emitted at a narrowed carrier.
  poison_mask poison;  ///< The rows on which an output carries Overflow Poison; non-empty only
                       ///< under `poison_delivery::report`.
};

/** @brief Result of @c evaluate_filter_sink. */
struct filter_sink_result {
  std::unique_ptr<cudf::table> table;       ///< The surviving rows of the projected input.
  std::unique_ptr<cudf::column> survivors;  ///< Ascending INT32 indices of the surviving rows.
  std::size_t narrow_domain_comparison_count{0};  ///< Comparisons emitted at a narrowed carrier.
};

/**
 * @brief Compiles (or fetches from `codegen::jit::KernelCache`) and executes a single fused
 *        multi-output `ProjectSink` CUDA kernel for @p expressions over @p input.
 *
 * @param expressions The non-null expression trees to evaluate in projection order.
 * @param input The input table view.
 * @param stream The CUDA stream on which to allocate outputs and launch the kernel.
 * @param mr The device memory resource used for output column allocations.
 * @param options Boundary map, LIKE policy, constant pool cache, and fused multiply-add choice.
 * @param mode Whether the expressions are conditions, and whether Overflow Poison is raised or
 * reported. Reporting changes the kernel only when an output can carry Overflow Poison: it then
 * writes one more bitmask, and is a different kernel from the raising one.
 * @return The projected table, the translation statistics, and under `poison_delivery::report` the
 * poisoned rows, at which the table's values are unspecified.
 * @throws invalid_input_exception under `poison_delivery::raise` when an output carries Overflow
 * Poison, and in either mode when a scalar subquery produced more than one row.
 */
[[nodiscard]] project_sink_result evaluate_project_sink(
  std::span<sirius::ast::node const* const> expressions,
  cudf::table_view const& input,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  sink_options const& options = {},
  project_sink_mode mode      = {});

/**
 * @brief Compiles (or fetches from `codegen::jit::KernelCache`) and executes a `FilterSink` CUDA
 *        kernel for @p predicate over @p input using `Sparse-to-Dense Compaction`.
 *
 * @param predicate The boolean filter expression tree to evaluate.
 * @param input The input table view (possibly augmented with synthetic boundary columns).
 * @param projected_input The table view of output columns to materialize for surviving rows.
 * @param want_survivors Whether to also return the surviving row indices (used by
 *                       `select_with_survivors`).
 * @param stream The CUDA stream on which to allocate outputs and launch the kernel.
 * @param mr The device memory resource used for output column allocations.
 * @param options Boundary map, LIKE policy, constant pool cache, and fused multiply-add choice.
 * @return The surviving rows of @p projected_input, the survivors when requested, and the
 *         translation statistics.
 */
[[nodiscard]] filter_sink_result evaluate_filter_sink(sirius::ast::node const& predicate,
                                                      cudf::table_view const& input,
                                                      cudf::table_view const& projected_input,
                                                      bool want_survivors,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr,
                                                      sink_options const& options = {});

}  // namespace sirius::nvrtc
