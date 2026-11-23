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
 * @brief FLOAT and DOUBLE casts to DECIMAL and to HUGEINT, which round in integer arithmetic.
 *
 * An optional fragment of the NVRTC expression evaluator device runtime: only a kernel with such a
 * cast is compiled behind it.
 *
 * The casts round, compare and convert through the bits of the DOUBLE and not with floating-point
 * instructions, which decide the run time of such a kernel: measured on a GB300, a double-precision
 * instruction per row adds up to a third of the time a kernel takes to load and store the rows, and
 * `round` alone is two of them.
 */

/** @brief The bits of the magnitude of a DOUBLE, which order as the magnitudes do, a NaN last. */
__device__ __forceinline__ uint64_t magnitude_bits(double x)
{
  return static_cast<uint64_t>(__double_as_longlong(x)) & 0x7FFFFFFFFFFFFFFFULL;
}

/**
 * @brief The integer nearest to the DOUBLE whose magnitude has the bits @p bits.
 *
 * A tie goes to the even integer with `TiesToEven`, as `rint` rounds, and away from zero without,
 * as `round` does.
 *
 * @pre The DOUBLE is finite and below 2^(width of U - 1).
 */
template <typename U, bool TiesToEven>
__device__ __forceinline__ U rounded_magnitude(uint64_t bits)
{
  // The magnitude is significand * 2^exponent. Zero and the subnormals get a significand they do
  // not have, with an exponent that rounds them to 0 all the same.
  int const exponent         = static_cast<int>(bits >> 52) - 1075;
  uint64_t const significand = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
  if (exponent >= 0) { return static_cast<U>(significand) << exponent; }
  if (exponent < -54) { return U{0}; }  // below 1/4
  uint64_t const whole    = significand >> -exponent;
  uint64_t const fraction = significand << (64 + exponent);  // the dropped bits, left-aligned
  constexpr uint64_t half = 0x8000000000000000ULL;
  bool up                 = fraction >= half;
  if constexpr (TiesToEven) { up = fraction > half || (fraction == half && (whole & 1) != 0); }
  return static_cast<U>(whole + (up ? 1 : 0));
}

/**
 * @brief @p in times @p scale_pow10, rounded half away from zero, as a DECIMAL's integer.
 *
 * This is DuckDB's `DoubleToDecimalCast`: a FLOAT is widened first, and it is the rounded value
 * that must lie strictly inside +/- @p limit_pow10; a NaN or an infinity overflows. That range lies
 * inside the carrier's (10^9, 10^18 and 10^38 fit 32, 64 and 128 bits).
 *
 * @param scale_pow10 The literal 1e<scale> of the destination.
 * @param limit_pow10 The literal 1e<precision> of the destination.
 */
template <typename DstRep, typename SrcFloat>
__device__ __forceinline__ reg_val<DstRep> eval_cast_float_to_dec(reg_val<SrcFloat> in,
                                                                  double scale_pow10,
                                                                  double limit_pow10)
{
  using U             = conditional_t<sizeof(DstRep) == 16, unsigned __int128, uint64_t>;
  double const scaled = static_cast<double>(in.val) * scale_pow10;
  // The rounded value is inside the limit exactly when the magnitude is below `bound`: half a unit
  // under the limit where a DOUBLE of that size still has a fraction, and the limit itself from
  // 2^52 on, where every DOUBLE is an integer. Both are literals once the helper is inlined.
  double const bound  = limit_pow10 < 4503599627370496.0 ? limit_pow10 - 0.5 : limit_pow10;
  uint64_t const bits = magnitude_bits(scaled);
  bool const outside  = bits >= magnitude_bits(bound);
  U const magnitude   = rounded_magnitude<U, false>(outside ? 0 : bits);
  bool const negative = __double_as_longlong(scaled) < 0;
  return operation_result<DstRep>(
    static_cast<DstRep>(negative ? U{0} - magnitude : magnitude), in.valid, in.overflow, outside);
}

/**
 * @brief FLOAT or DOUBLE to HUGEINT, as DuckDB's integer cast converts it.
 *
 * The value is rounded to the nearest integer with ties to even, as `eval_cast_float_to_int`
 * rounds, and DuckDB's `ConvertFloatingToBigint` then requires it to lie strictly between -2^127
 * and 2^127: -2^127 overflows although the type holds it, and so do a NaN and an infinity. A DOUBLE
 * of that size is an integer, so the unrounded magnitude decides.
 */
template <typename SrcFloat>
__device__ __forceinline__ reg_val<__int128_t> eval_cast_float_to_hugeint(reg_val<SrcFloat> in)
{
  double const value  = static_cast<double>(in.val);
  uint64_t const bits = magnitude_bits(value);
  bool const outside  = bits >= magnitude_bits(170141183460469231731687303715884105728.0);
  unsigned __int128 const magnitude =
    rounded_magnitude<unsigned __int128, true>(outside ? 0 : bits);
  bool const negative = __double_as_longlong(value) < 0;
  return operation_result<__int128_t>(
    static_cast<__int128_t>(negative ? 0 - magnitude : magnitude), in.valid, in.overflow, outside);
}
