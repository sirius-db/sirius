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

/**
 * @file
 * @brief The AND of a Filter Set: the filters DuckDB pushed into one scan.
 *
 * An optional fragment of the NVRTC expression evaluator device runtime: only a kernel in which a
 * filter that can carry Overflow Poison is followed by another filter of its Filter Set is compiled
 * behind it.
 *
 * DuckDB runs the filters of a Filter Set separately, in an order of its own, so a filter counts
 * only on the rows that no other filter of the set excludes. Unlike `eval_kleene_and`, which
 * preserves Overflow Poison even for FALSE AND ..., these helpers drop the poison of a row that
 * either operand excludes.
 */

/** @brief Whether a filter of a Filter Set excludes the row: not TRUE and not poisoned. */
__device__ __forceinline__ bool filter_set_excludes(reg_val<bool> filter)
{
  return !filter.overflow && !(filter.valid && filter.val);
}

/**
 * @brief AND of two filters of a Filter Set: FALSE where either excludes the row, else TRUE with
 *        the Overflow Poison of both.
 *
 * Only the truth of the result is meaningful: it is FALSE where the Kleene AND is NULL.
 */
__device__ __forceinline__ reg_val<bool> filter_set_and(reg_val<bool> acc, reg_val<bool> rhs)
{
  if (filter_set_excludes(acc) || filter_set_excludes(rhs)) {
    return reg_val<bool>{false, true, false};
  }
  return reg_val<bool>{true, true, acc.overflow || rhs.overflow};
}
