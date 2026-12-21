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
#include "utils/host_allocation_fault.hpp"

#include <catch.hpp>

#include <exception>
namespace sirius::test {
// Recreate the fixture on each pass. Count only the operation, never setup or Catch diagnostics.
template <typename Scenario>
void sweep_allocations(Scenario scenario)
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  std::size_t count = 0;
  for (std::size_t ordinal = 0; ordinal <= count; ++ordinal) {
    CAPTURE(ordinal, count);
    // The scenario can inject on the view owner's thread. Join it before checking Catch.
    bool fired             = false;
    auto inject_at_ordinal = [&](auto operation) {
      std::exception_ptr error;
      fault inject(fault::every_allocation_scope, ordinal);
      try {
        operation();
      } catch (...) {
        error = std::current_exception();
      }
      fired                  = inject.fired();
      auto const allocations = inject.stop();
      if (ordinal == 0) { count = allocations; }
      return error;
    };
    scenario(inject_at_ordinal, ordinal);
    REQUIRE(count > 0);
    REQUIRE(fired == (ordinal != 0));
  }
}

}  // namespace sirius::test
