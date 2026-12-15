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

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <concepts>

namespace sirius::test {

/// Whether `share_scans_with_scalar_subqueries` is expected to rewrite a query when enabled.
enum class scan_sharing_expectation { shared, not_shared };

/**
 * @brief Run a GPU-versus-CPU comparison with `enable_scalar_subquery_scan_sharing` on, then off,
 * and check that scalar subquery scan sharing fired only in the run with it on, and there only when
 * @p expectation is `scan_sharing_expectation::shared`
 *
 * @tparam Compare     Callable that runs the query on @p con and compares its GPU result to the
 *                     CPU's
 * @param con          Connection the query runs on
 * @param compare      Runs the comparison
 * @param expectation  Whether the rewrite applies to the query
 */
template <std::invocable Compare>
void compare_with_and_without_scan_sharing(
  duckdb::Connection& con,
  Compare compare,
  scan_sharing_expectation expectation = scan_sharing_expectation::shared)
{
  auto const shares = [&] {
    return get_transparent_execution_stats(con).scalar_subquery_scan_shares;
  };
  bool const expect_shared = expectation == scan_sharing_expectation::shared;
  for (bool const on : {true, false}) {
    CAPTURE(on);
    scoped_sirius_setting setting{con, "enable_scalar_subquery_scan_sharing", on};
    auto const before = shares();
    compare();
    CHECK((shares() > before) == (on && expect_shared));
  }
}

}  // namespace sirius::test
