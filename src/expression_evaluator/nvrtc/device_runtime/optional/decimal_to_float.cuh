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
 * @brief The FLOAT or DOUBLE nearest to a DECIMAL that one division cannot convert.
 *
 * An optional fragment of the NVRTC expression evaluator device runtime: only a kernel that casts
 * such a DECIMAL (`abi::decimal_to_float_needs_nearest_quotient`) is compiled behind it.
 */

/** @brief A divisor shifted left by `shift` bits so that its highest bit is set. */
template <typename U>
struct normalized_divisor {
  U value;
  int shift;
};

/** @brief 5^exponent, normalized. */
template <typename U>
constexpr normalized_divisor<U> normalized_pow5(int exponent)
{
  U value = 1;
  for (int i = 0; i < exponent; ++i) {
    value *= 5;
  }
  int shift = 0;
  while ((value >> (sizeof(U) * 8 - 1)) == 0) {
    value <<= 1;
    ++shift;
  }
  return normalized_divisor<U>{value, shift};
}

/** @brief The number of zero bits above the highest set bit of the nonzero @p v. */
__device__ __forceinline__ int leading_zero_bits(uint64_t v)
{
  return __clzll(static_cast<long long>(v));
}

__device__ __forceinline__ int leading_zero_bits(unsigned __int128 v)
{
  uint64_t const high = static_cast<uint64_t>(v >> 64);
  return high != 0 ? leading_zero_bits(high) : 64 + leading_zero_bits(static_cast<uint64_t>(v));
}

/**
 * @brief The FLOAT or DOUBLE nearest to @p n / 10^Scale, ties to the even significand, for any @p
 * n.
 *
 * 10^Scale is 5^Scale times a power of two, so only the division by 5^Scale has to be computed.
 * Both operands are shifted until their highest bit is set, which leaves a quotient in (1/2, 2),
 * and a restoring division produces one bit of it per step, three more than the destination's
 * significand has. The last bit is then set if a remainder is left: that is the quotient rounded to
 * odd, with at least two bits more than the significand, and rounding such a value to nearest gives
 * the correctly rounded exact quotient (Boldo and Melquiond, "Emulation of a FMA and correctly
 * rounded sums: proved algorithms using rounding to odd", 2008). For DOUBLE the one rounding is the
 * conversion of the quotient to DOUBLE, and for FLOAT it is the final conversion of an exact
 * DOUBLE; the scaling by a power of two is exact.
 *
 * The function is not inlined and its loop is not unrolled: the rows that reach it are few, and a
 * kernel holds one copy of it however many casts it has.
 *
 * @tparam Int `int64_t` or `__int128_t`, whose unsigned type must hold 5^Scale.
 */
template <typename DstFloat, int Scale, typename Int>
__device__ __noinline__ DstFloat pow10_quotient(Int n)
{
  using U = make_unsigned_t<Int>;
  static_assert(Scale >= 1 && Scale <= (sizeof(U) == 8 ? 27 : 55), "5^Scale fits the working type");
  constexpr int quotient_bits = sirius::nvrtc::abi::significand_bits(sizeof(DstFloat)) + 3;
  constexpr normalized_divisor<U> divisor = normalized_pow5<U>(Scale);
  // The unsigned negation is defined for the lowest value too.
  bool const negative = n < 0;
  U const magnitude   = negative ? U{0} - static_cast<U>(n) : static_cast<U>(n);
  // A zero magnitude shifts to zero, leaves every quotient bit clear and returns +0.
  int const shift   = leading_zero_bits(magnitude | U{1});
  U remainder       = magnitude << shift;
  uint64_t quotient = remainder >= divisor.value ? 1 : 0;
  if (quotient != 0) { remainder -= divisor.value; }
#pragma unroll 1
  for (int i = 1; i < quotient_bits; ++i) {
    // remainder >= gap is 2 * remainder >= divisor without leaving U.
    U const gap    = divisor.value - remainder;
    bool const bit = remainder >= gap;
    remainder      = bit ? remainder - gap : remainder + remainder;
    quotient       = quotient * 2 + (bit ? 1 : 0);
  }
  quotient |= remainder != 0 ? 1 : 0;
  // |n| / 10^Scale = quotient * 2^exponent, and the result is at least 10^-38, far from the
  // subnormal doubles, so the power of two is built from its exponent bits.
  int const exponent   = divisor.shift - shift - Scale - (quotient_bits - 1);
  double const nearest = static_cast<double>(quotient) *
                         __longlong_as_double(static_cast<long long>(exponent + 1023) << 52);
  return static_cast<DstFloat>(negative ? -nearest : nearest);
}

template <typename DstFloat, int Scale, typename SrcRep>
__device__ __forceinline__ DstFloat nearest_decimal_quotient(SrcRep n)
{
  using wide         = conditional_t<sizeof(SrcRep) == 16, __int128_t, int64_t>;
  constexpr int bits = sirius::nvrtc::abi::significand_bits(sizeof(DstFloat));
  wide const value   = n;
  if constexpr (Scale <= sirius::nvrtc::abi::max_exact_pow10(bits)) {
    // 10^Scale is exact, so a row whose integer is exact too takes one division. That division is
    // computed for every row, from the low 64 bits, and is not branched around: the compiler then
    // shares it between casts of the same value, and only the call below is conditional.
    using U               = make_unsigned_t<wide>;
    constexpr U max_exact = U{1} << bits;
    DstFloat const one_division =
      exact_operands_quotient<DstFloat, Scale>(static_cast<int64_t>(value));
    // -max_exact <= value <= max_exact in one comparison.
    bool const is_exact = static_cast<U>(value) + max_exact <= 2 * max_exact;
    return is_exact ? one_division : pow10_quotient<DstFloat, Scale>(value);
  } else {
    return pow10_quotient<DstFloat, Scale>(value);
  }
}
