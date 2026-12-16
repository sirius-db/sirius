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
#include <iostream>
#include <string>

namespace {

// Catch only fails unmatched selectors with --warn NoTests, and never fails malformed
// filters. Both events reach listeners regardless of the reporter or its destination.
struct SelectionListener : Catch::TestEventListenerBase {
  explicit SelectionListener(Catch::ReporterConfig const& config) : TestEventListenerBase(config)
  {
    // Catch has saved the original stdout buffer for its reporter. DuckDB writes progress
    // directly to cout, which otherwise inserts progress lines inside XML opening tags.
    auto const* options = dynamic_cast<Catch::Config const*>(m_config.get());
    if (std::getenv("SIRIUS_SQL_TEST_REPORT") && options && options->getFilename().empty() &&
        (options->getReporterName() == "junit" || options->getReporterName() == "xml")) {
      original_stdout = std::cout.rdbuf(std::cerr.rdbuf());
    }
  }

  ~SelectionListener() override
  {
    if (original_stdout) { std::cout.rdbuf(original_stdout); }
  }

  void noMatchingTestCases(std::string const& spec) override
  {
    errors += "no tests matched " + spec + "\n";
  }

  void reportInvalidArguments(std::string const& spec) override
  {
    errors += "invalid filter " + spec + "\n";
  }

  // A file whose queries are all skipped on this engine passes with no assertion, and a
  // file that stops at an error in `set ignore_error_messages` passes with a skipped part.
  void testCaseEnded(Catch::TestCaseStats const& stats) override
  {
    // --output-sql prints each file's SQL instead of running it.
    if (stats.totals.assertions.total() == 0 && !m_config->outputSQL()) {
      errors += "no assertions in " + stats.testInfo.name + "\n";
    }
    if (stats.totals.skippedTests > 0) {
      errors += "skipped part of " + stats.testInfo.name + "\n";
    }
  }

  void testRunEnded(Catch::TestRunStats const& stats) override
  {
    // The wrapper owns the file. Keep diagnostics out of the caller's XML or JUnit stream.
    if (auto const* path = std::getenv("SIRIUS_SQL_TEST_REPORT")) {
      std::ofstream(path) << stats.totals.testCases.total() << '\n' << errors;
    }
  }

  std::string errors;
  std::streambuf* original_stdout = nullptr;
};

CATCH_REGISTER_LISTENER(SelectionListener)

}  // namespace
