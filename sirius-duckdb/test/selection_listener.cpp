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

#define CATCH_CONFIG_EXTERNAL_INTERFACES
#include "catch.hpp"

#include <cstdlib>
#include <fstream>
#include <string>

namespace {

// Catch only fails unmatched selectors with --warn NoTests, and never fails malformed
// filters. Both events reach listeners regardless of the reporter or its destination.
struct SelectionListener : Catch::TestEventListenerBase {
  using TestEventListenerBase::TestEventListenerBase;

  void noMatchingTestCases(std::string const& spec) override
  {
    errors += "no tests matched " + spec + "\n";
  }

  void reportInvalidArguments(std::string const& spec) override
  {
    errors += "invalid filter " + spec + "\n";
  }

  void testRunEnded(Catch::TestRunStats const& stats) override
  {
    // The wrapper owns the file. Keep diagnostics out of the caller's XML or JUnit stream.
    if (auto const* path = std::getenv("SIRIUS_SQL_TEST_REPORT")) {
      std::ofstream(path) << stats.totals.testCases.total() << '\n' << errors;
    }
  }

  std::string errors;
};

CATCH_REGISTER_LISTENER(SelectionListener)

}  // namespace
