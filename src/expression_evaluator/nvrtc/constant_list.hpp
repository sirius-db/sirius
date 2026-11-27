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

#include <cudf/types.hpp>

#include <expression/ast/node.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

/**
 * @file
 * @brief What the host knows about a Constant List: the constants of one IN list that an
 *        `NVRTC_JIT` kernel reads from a device array instead of comparing them one by one.
 *
 * A kernel that compares every value of an IN list in its own statement grows with the list, in
 * source, in compile time and in run time, and is a different kernel for every list length. A
 * Constant List keeps a long list out of the kernel: `translation_context::produce_in_list` asks
 * `partition_in_list` which values travel that way and emits one call of the device runtime's
 * `eval_in_constant_list` for them, and `kernel_arguments` encodes them with
 * `encode_constant_list` into the kernel's constant pool and passes the kernel their address and
 * count. Neither the values nor their number appear in the kernel source.
 *
 * Nothing here touches a device.
 */

namespace sirius::nvrtc {

/**
 * @brief Returns the largest number of constants of @p element_type that an IN list compares one
 *        by one; a list with more of them passes them as a Constant List.
 *
 * Up to this many constants the comparisons run no slower than the search of a Constant List, and
 * above it they run slower and take longer to compile. The limit depends on what an equality of
 * the type costs. The limits are measured, not configurable: see "Constant Lists" in
 * `docs/super-sirius/expression-executor.md`.
 */
[[nodiscard]] std::size_t constant_list_inline_limit(cudf::data_type element_type) noexcept;

/**
 * @brief How the values of one IN list reach the kernel. The nodes are borrowed from the list.
 */
struct in_list_operands {
  /** @brief The constants of one Constant List; empty when the list has none. */
  std::vector<sirius::ast::constant const*> listed;
  /** @brief The values the kernel compares with the probe one by one, in list order. */
  std::vector<sirius::ast::node const*> compared;
};

/**
 * @brief Splits the values of @p expr between a Constant List and one-by-one comparisons.
 *
 * A value can be listed when it is a non-NULL constant of exactly @p probe_type, the cuDF type of
 * the probe's Register Value (for a DECIMAL that includes the scale), because the device search
 * compares elements with the probe without converting either. Such values are listed only when
 * there are more of them than `constant_list_inline_limit`. Of the NULL constants only the first
 * is kept: the result of IN depends on whether the list holds a NULL, not on how many.
 *
 * DuckDB compares every value with the probe by equality and joins the results with a Kleene OR,
 * so neither the order of the values nor a repeated value changes a result.
 */
[[nodiscard]] in_list_operands partition_in_list(sirius::ast::in_list const& expr,
                                                 cudf::data_type probe_type);

/**
 * @brief The bytes a kernel reads a Constant List from.
 */
struct encoded_constant_list {
  /**
   * @brief The values, with no address in them, so equal lists give equal bytes wherever the bytes
   *        are placed.
   *
   * A fixed-width list is the array of its distinct values in ascending order. FLOAT and DOUBLE
   * use DuckDB's order and equality: NaN is above every other value, all NaNs are equal and `-0.0`
   * equals `0.0`, so the array holds at most one NaN and one zero. A STRING list is `count`
   * entries of `abi::str_list_entry` followed by the characters; an entry's offset counts from the
   * first byte of the block, and the entries ascend by length and then by their bytes as unsigned
   * values.
   */
  std::string bytes;
  /** @brief The number of distinct values, at least 1. */
  std::int32_t count{0};
  /** @brief The alignment the device address of the first byte must have. */
  std::size_t alignment{1};
};

/**
 * @brief Encodes the constants @p values of cuDF type @p element_type as the device runtime's
 *        `constant_list_contains` searches them.
 *
 * @param element_type The cuDF type of every value, a Register Value type.
 * @param values Non-NULL constants of @p element_type, at least one, in any order and with
 * repeats.
 * @throws internal_exception if @p values is empty, or if the list does not fit the 32-bit count
 * and offsets of the kernel ABI
 */
[[nodiscard]] encoded_constant_list encode_constant_list(
  cudf::data_type element_type, std::span<sirius::ast::constant const* const> values);

}  // namespace sirius::nvrtc
