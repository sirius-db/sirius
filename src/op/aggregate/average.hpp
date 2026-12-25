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

#include <cuda/memory_resource>
#include <cuda/stream>

#include <memory>

namespace sirius::op {

/**
 * @brief AVG as FLOAT64 from its merged SUM column @p sum and COUNT column @p count.
 *
 * A DECIMAL sum is divided like DuckDB divides it: the unscaled integer sum over `count * P`,
 * where P is 10^scale rounded to DOUBLE the way DuckDB rounds it (exact up to scale 22). Rounding
 * the scaled sum, the sum, the count or `count * P` to one DOUBLE first would make equal averages
 * over different counts differ in the last bit. Instead the sum and the count are each split into
 * two DOUBLEs, `count * P` is kept as two DOUBLEs, and the quotient is formed in double-double and
 * rounded once. Before that rounding its relative error is a few units of 2^-106 (below 2^-102)
 * over the whole DECIMAL128 sum and INT64 count range, so the result is the correctly rounded
 * value of `sum / (count * P)` unless that quotient lies within such a distance of a midpoint
 * between two DOUBLEs, where it may round to the other neighbor. DuckDB divides in `long double`
 * (113-bit on aarch64, 64-bit on x86-64), or in DOUBLE for DECIMAL inputs of width 4 or less, so
 * the two can still differ in the last bit where DuckDB's own quotient is not correctly rounded.
 * An integer AVG's sum is a DECIMAL128 with scale 0, so it takes the same path with P = 1. Any
 * other sum is cast to FLOAT64 and divided. A row is NULL when @p sum or @p count is.
 */
std::unique_ptr<cudf::column> average_as_double(cudf::column_view const& sum,
                                                cudf::column_view const& count,
                                                ::cuda::stream_ref stream,
                                                ::cuda::mr::device_resource_ref mr);

/// Finalize list AVG from a DECIMAL128 sum and INT64 count using DuckDB's rounding.
std::unique_ptr<cudf::column> list_average_as_double(cudf::column_view const& sum,
                                                     cudf::column_view const& count,
                                                     bool use_double,
                                                     ::cuda::stream_ref stream,
                                                     ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op
