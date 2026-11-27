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
 * @brief Constants shared between the host code generator and the generated kernels.
 *
 * Fragment 1 of the NVRTC expression evaluator device runtime.
 */

namespace sirius::nvrtc::abi {

/** @brief Component selector of the `year(...)` .. `microsecond(...)` extraction functions. */
enum class extract_component : int {
  YEAR        = 0,
  MONTH       = 1,
  DAY         = 2,
  HOUR        = 3,
  MINUTE      = 4,
  SECOND      = 5,
  MILLISECOND = 6,
  MICROSECOND = 7,
};

/**
 * @brief Bit set in status word 0 by a kernel when a poisoned (overflowed) value reached a sink.
 */
inline constexpr unsigned status_overflow_bit = 1U;

/**
 * @brief Bit set in status word 0 when a `CASE ... THEN error(...)` arm was selected on some row.
 */
inline constexpr unsigned status_subquery_error_bit = 2U;

/**
 * @brief One string of a STRING Constant List: where its bytes start, counted from the first byte
 *        of the list's block, and how many there are.
 *
 * The host's `encode_constant_list` writes the entries and the device runtime's
 * `constant_list_contains` searches them, so both take the layout from here.
 */
struct str_list_entry {
  int offset;
  int len;
};
static_assert(sizeof(str_list_entry) == 8 && alignof(str_list_entry) == 4,
              "a STRING Constant List block holds two 32-bit integers per entry");

//===----------FACTS THE HOST AND THE KERNELS BOTH DECIDE BY----------===//
// These are functions: unlike a function, a namespace-scope variable becomes an object in the
// module of every kernel, used or not.

/** @brief Ticks per second of TIMESTAMP, the precision DuckDB's timestamp range is defined in. */
constexpr long long microsecond_ticks_per_second() { return 1'000'000LL; }

/**
 * @brief Whether a cast that rounds a timestamp to @p dst_ticks_per_second can fail.
 *
 * DuckDB's `TryCastTimestampBase` requires the rounded value of a precision coarser than
 * microseconds to convert back to a microsecond timestamp. `translation_context` records an
 * Overflow Site for exactly the casts `eval_cast_ts_round_down` checks, so both read this.
 */
constexpr bool timestamp_coarsening_can_overflow(long long dst_ticks_per_second)
{
  return dst_ticks_per_second < microsecond_ticks_per_second();
}

/** @brief The significand bits of the floating-point type of @p size bytes: FLOAT or DOUBLE. */
constexpr int significand_bits(unsigned long long size) { return size == 4 ? 24 : 53; }

/**
 * @brief The largest n for which a significand of @p bits bits holds 10^n exactly, which is the
 * largest with 5^n < 2^bits: 10 for FLOAT and 22 for DOUBLE.
 */
constexpr int max_exact_pow10(int bits)
{
  int n = 0;
  for (unsigned long long pow5 = 5; pow5 < (1ULL << bits); pow5 *= 5) {
    ++n;
  }
  return n;
}

/**
 * @brief The most decimal digits of which a significand of @p bits bits holds every integer
 * exactly: 7 for FLOAT and 15 for DOUBLE.
 */
constexpr int max_exact_digits(int bits)
{
  int n = 0;
  for (unsigned long long pow10 = 10; pow10 <= (1ULL << bits); pow10 *= 10) {
    ++n;
  }
  return n;
}

/**
 * @brief Whether a cast of DECIMAL(@p precision, @p scale) to the floating-point type of @p bits
 * significand bits needs `nearest_decimal_quotient`.
 *
 * It does not where one conversion gives the nearest value: at scale 0, and where the integer and
 * 10^scale are both always exact in that type, which are the bounds of the single-division path of
 * DuckDB's `TryCastDecimalToFloatingPoint`. `eval_cast_dec_to_float` selects its code by this, and
 * `translation_context` adds the optional fragment that defines `nearest_decimal_quotient` to
 * exactly the kernels that need it.
 */
constexpr bool decimal_to_float_needs_nearest_quotient(int bits, int precision, int scale)
{
  return scale != 0 && (precision > max_exact_digits(bits) || scale > max_exact_pow10(bits));
}

}  // namespace sirius::nvrtc::abi
