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

#include <sirius/exception.hpp>

namespace sirius {

/** @brief Reports the SQL error raised by a scalar subquery with more than one row. */
[[noreturn]] inline void raise_subquery_error()
{
  throw invalid_input_exception(
    "[expression_evaluator:case]: More than one row returned by a subquery used as an "
    "expression.");
}

}  // namespace sirius
