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
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <expression_evaluator/nvrtc/overflow_site.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

/**
 * @file
 * @brief `poison_mask`, the Overflow Poison of values that were computed outside the kernel that
 * consumes them.
 *
 * Inside one NVRTC kernel, Overflow Poison is the `overflow` bit of a Register Value, and the
 * kernel's own CASE, COALESCE, TRY and condition AND or OR decide which rows keep it. A Nested
 * Kernel has no such guard around it: the guard that excludes some of its rows is evaluated
 * elsewhere, by `expression_evaluator` on the materialize path or by the kernel that reads the
 * Nested Kernel's result through a Materialization Boundary. `evaluate_project_sink` therefore
 * returns the poisoned rows of a Nested Kernel as a `poison_mask` instead of raising.
 * `expression_evaluator` collects the masks of one guarded part of an expression in a Poison Scope
 * (`merge`), lets each materialize-path guard keep only the rows that select the guarded part
 * (`select`), hands the mask of a Materialization Boundary to the consuming kernel through
 * `boundary_column`, where `translation_context` binds it as the `overflow` bit of the boundary's
 * Register Value, and raises what is left where no scope remains (`raise_overflow`).
 *
 * Poison is dropped only by `poison_mask::select` and by the guards inside a kernel. Every other
 * step keeps it, so a guard that is missing a `select` raises for rows DuckDB skips, and never
 * hides an error.
 */

namespace sirius::nvrtc {

using mask_buffer = typename decltype(cudf::column::contents::null_mask)::element_type;

/** @brief Which rows of a selector column `poison_mask::select` takes from its `passing` mask. */
enum class row_test : std::uint8_t {
  is_true,  ///< The rows whose BOOL8 selector value is valid and true.
  is_null,  ///< The rows whose selector value is NULL.
};

/**
 * @brief The rows of one evaluation whose value carries Overflow Poison, and the Overflow Sites
 * that can have raised it.
 *
 * A mask covers the rows of the evaluator's input table, row 0 at bit 0. It is either empty, which
 * means no row is poisoned and costs no device memory, or it owns a bitmask in which at least one
 * row's bit is set. The payload and the validity of a value at a poisoned row are unspecified: such
 * a row either raises or is discarded by the guard that drops its poison.
 *
 * The device work of `merge` and `select` is ordered on the stream they are given, and they run
 * only when poison exists.
 */
class poison_mask {
 public:
  /** @brief Constructs the empty mask. */
  poison_mask() noexcept = default;

  /**
   * @brief Adopts the bitmask a kernel wrote.
   *
   * @pre At least one of the bits [0, @p num_rows) of @p bits is set.
   *
   * @param bits One bit per row, set where the row is poisoned, in words of `cudf::bitmask_type`.
   * Bits at and after @p num_rows are ignored.
   * @param num_rows The number of rows @p bits covers.
   * @param sites The overflow sites of the kernel, which borrow nodes of the evaluated expression
   * trees.
   */
  poison_mask(mask_buffer bits, cudf::size_type num_rows, std::vector<overflow_site> sites);

  /** @brief Returns whether no row is poisoned. */
  [[nodiscard]] bool empty() const noexcept { return _bits == nullptr; }

  /** @brief Returns the device bitmask, or null when the mask is empty. */
  [[nodiscard]] cudf::bitmask_type const* bits() const noexcept
  {
    return empty() ? nullptr : static_cast<cudf::bitmask_type const*>(_bits->data());
  }

  /** @brief Returns the overflow sites that can have raised the poison; none for an empty mask. */
  [[nodiscard]] std::span<overflow_site const> sites() const noexcept { return _sites; }

  /**
   * @brief Adds the poisoned rows and the overflow sites of @p other to this mask.
   *
   * @param other A mask over the same rows.
   * @param stream The stream on which to order the device work.
   * @param mr The device memory resource of the united bitmask.
   * @throws internal_exception if both masks are non-empty and cover different numbers of rows.
   */
  void merge(poison_mask other, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Returns the mask that takes each row from @p passing where @p test holds for the row of
   * @p selector, and from @p failing elsewhere.
   *
   * This is how a guard drops poison: the part of an expression that DuckDB evaluates only on some
   * rows keeps its poison only there. Under `row_test::is_true` a NULL selector row takes @p
   * failing. Returns the empty mask without device work when both masks are empty.
   *
   * @param selector One value per row; BOOL8 under `row_test::is_true`, any type under
   *                 `row_test::is_null`. Read only when a mask is non-empty.
   * @param test Which rows take @p passing.
   * @param passing The poison of the part evaluated on the rows that pass.
   * @param failing The poison of what the other rows evaluate.
   * @param stream The stream on which to order the device work.
   * @param mr The device memory resource of the returned bitmask.
   * @throws internal_exception if a non-empty mask does not cover exactly the rows of @p selector.
   */
  [[nodiscard]] static poison_mask select(cudf::column_view const& selector,
                                          row_test test,
                                          poison_mask passing,
                                          poison_mask failing,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr);

  /**
   * @brief Returns @p condition with TRUE in place of its value on the poisoned rows.
   *
   * This is how the AND of a Filter Set keeps a filter's poisoned rows from being excluded by that
   * filter itself: only another filter of the set may exclude them.
   *
   * @param condition One BOOL8 value per row, whose value at a poisoned row is not read.
   * @param stream The stream on which to order the device work.
   * @param mr The device memory resource of the returned column.
   * @return A copy of @p condition for the empty mask.
   * @throws internal_exception if the mask is non-empty and does not cover exactly the rows of @p
   *         condition.
   */
  [[nodiscard]] std::unique_ptr<cudf::column> true_where_poisoned(
    cudf::column_view const& condition,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const;

 private:
  std::unique_ptr<mask_buffer> _bits;  ///< Null exactly when no row is poisoned.
  cudf::size_type _num_rows{0};        ///< The rows `_bits` covers.
  std::vector<overflow_site> _sites;   ///< In the order they were reported, without repeats.
};

}  // namespace sirius::nvrtc
