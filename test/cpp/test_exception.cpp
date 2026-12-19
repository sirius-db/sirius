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

#include "catch.hpp"
#include "sirius/exception.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>

static_assert(!std::is_same_v<sirius::internal_exception, sirius::not_implemented_exception>);
static_assert(!std::is_same_v<sirius::internal_exception, sirius::invalid_input_exception>);
static_assert(!std::is_same_v<sirius::not_implemented_exception, sirius::invalid_input_exception>);
static_assert(!std::is_base_of_v<sirius::exception, sirius::unjoined_gpu_work>);
static_assert(std::is_nothrow_default_constructible_v<sirius::unjoined_gpu_work>);

TEMPLATE_TEST_CASE("Sirius message-bearing exceptions share a catchable base",
                   "[exception]",
                   sirius::internal_exception,
                   sirius::not_implemented_exception,
                   sirius::invalid_input_exception)
{
  STATIC_REQUIRE_FALSE(std::is_same_v<TestType, sirius::exception>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<std::string, TestType>);

  const std::string message = "error with {braces}";
  CHECK_THROWS_MATCHES(
    throw TestType(message), sirius::exception, Catch::Matchers::Message(message));
  CHECK_THROWS_MATCHES(
    throw TestType("error {}", 42), sirius::exception, Catch::Matchers::Message("error 42"));
  CHECK_THROWS_AS(throw TestType("error"), std::runtime_error);
}

TEST_CASE("Query interruption has a Sirius exception type", "[exception][interrupt]")
{
  CHECK_THROWS_MATCHES(throw sirius::query_interrupted{},
                       sirius::exception,
                       Catch::Matchers::Message("Query interrupted"));
}
