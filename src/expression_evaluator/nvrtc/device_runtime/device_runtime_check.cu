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

/**
 * @file
 * @brief Checks the device runtime by compiling it with nvcc on every build: for syntax errors, and
 *        for the results of the functions that can be evaluated at compile time.
 */
#include "device_runtime.cuh"

namespace {

//===----------CONSTANT LIST: FIXED WIDTH----------===//
constexpr int32_t int_list[] = {-7, -2, 0, 5, 9, 40};

constexpr bool in_int_list(int32_t value, int32_t n)
{
  return constant_list_contains(value, int_list, n);
}

// The first and the last value, and values below, between and above the values.
static_assert(in_int_list(-7, 6) && in_int_list(40, 6) && in_int_list(0, 6) && in_int_list(5, 6));
static_assert(!in_int_list(-8, 6) && !in_int_list(41, 6) && !in_int_list(1, 6) &&
              !in_int_list(-3, 6));
// Every prefix of the list, down to one and two values.
static_assert(in_int_list(-7, 1) && !in_int_list(-2, 1) && !in_int_list(-8, 1));
static_assert(in_int_list(-7, 2) && in_int_list(-2, 2) && !in_int_list(0, 2) &&
              !in_int_list(-5, 2));
static_assert(in_int_list(9, 5) && !in_int_list(40, 5) && in_int_list(0, 3) && !in_int_list(5, 3));

constexpr double nan_value        = __builtin_nan("");
constexpr double infinity_value   = __builtin_inf();
constexpr double double_list[]    = {-infinity_value, -1.5, 0.0, 2.25, infinity_value, nan_value};
constexpr double negative_zeros[] = {-3.0, -0.0, 4.0};

// NaN is the highest value and equals itself; without one in the list it matches nothing.
static_assert(constant_list_contains(nan_value, double_list, 6));
static_assert(constant_list_contains(-nan_value, double_list, 6));
static_assert(!constant_list_contains(nan_value, double_list, 5));
static_assert(constant_list_contains(infinity_value, double_list, 6) &&
              constant_list_contains(-infinity_value, double_list, 6) &&
              constant_list_contains(2.25, double_list, 6) &&
              !constant_list_contains(2.5, double_list, 6));
// Either zero matches either zero.
static_assert(constant_list_contains(-0.0, double_list, 6) &&
              constant_list_contains(0.0, negative_zeros, 3) &&
              constant_list_contains(-0.0, negative_zeros, 3));

//===----------CONSTANT LIST: STRING----------===//
// "", "b", "ab", "ac", "abc": ascending by length, then by bytes. Offsets count from
// `string_block`.
constexpr char string_block[]             = "babacabc";
constexpr str_list_entry string_list[]    = {{0, 0}, {0, 1}, {1, 2}, {3, 2}, {5, 3}};
constexpr char high_byte_block[]          = "a\xff";
constexpr str_list_entry high_byte_list[] = {{0, 1}, {1, 1}};

constexpr bool in_string_list(char const* text, int32_t len, int32_t n = 5)
{
  return constant_list_contains(str_view{text, len, text + len}, string_list, string_block, n);
}

static_assert(in_string_list("", 0) && in_string_list("b", 1) && in_string_list("ab", 2) &&
              in_string_list("ac", 2) && in_string_list("abc", 3));
// Shorter and longer than every value of its prefix, and equal in length but for the last byte.
static_assert(!in_string_list("a", 1) && !in_string_list("abcd", 4) && !in_string_list("ad", 2) &&
              !in_string_list("aa", 2) && !in_string_list("abz", 3) && !in_string_list("c", 1));
static_assert(in_string_list("", 0, 1) && !in_string_list("b", 1, 1) && in_string_list("b", 1, 2) &&
              !in_string_list("ab", 2, 2));
// Bytes compare as unsigned values: 0xff orders above 'a'.
static_assert(
  constant_list_contains(str_view{"\xff", 1, nullptr}, high_byte_list, high_byte_block, 2) &&
  constant_list_contains(str_view{"a", 1, nullptr}, high_byte_list, high_byte_block, 2) &&
  !constant_list_contains(str_view{"b", 1, nullptr}, high_byte_list, high_byte_block, 2));

}  // namespace
