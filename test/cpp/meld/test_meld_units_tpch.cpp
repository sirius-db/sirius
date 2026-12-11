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

// The 22 TPC-H queries with meld_units on, over the SF 0.1 data the other integration tests use,
// natively stored and as Parquet. Each must match DuckDB on the CPU, and what Meld took of it must
// be what test/meld/tpch_expectations.yaml says: which filters, projections, joins and aggregates
// ran in Meld, and why each of the others stayed with Sirius.

#include "meld/meld_units_pass.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/tpch_queries.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

/// What Meld took of one query: the operators it ran, and those left with Sirius with why.
struct report {
  std::vector<std::string> in_meld;
  std::vector<std::pair<std::string, std::string>> with_sirius;

  bool operator==(report const&) const = default;
};

report report_of(std::vector<sirius::meld::placement> const& placements)
{
  report observed;
  for (auto const& placement : placements) {
    auto name = sirius::op::SiriusPhysicalOperatorToString(placement.type);
    if (placement.in_meld()) {
      observed.in_meld.push_back(std::move(name));
    } else {
      observed.with_sirius.emplace_back(std::move(name), placement.why);
    }
  }
  std::sort(observed.in_meld.begin(), observed.in_meld.end());
  std::sort(observed.with_sirius.begin(), observed.with_sirius.end());
  return observed;
}

/// @p observed as an entry of the expectations file, to paste over the one there.
std::string spelled(std::string const& label, report const& observed)
{
  std::string text = "  " + label + ":\n    in_meld: [";
  for (std::size_t i = 0; i < observed.in_meld.size(); ++i) {
    text += (i ? ", " : "") + observed.in_meld[i];
  }
  text += "]\n    with_sirius:";
  if (observed.with_sirius.empty()) { text += " []"; }
  text += "\n";
  for (auto const& [name, why] : observed.with_sirius) {
    text += "      - [" + name + ", \"" + why + "\"]\n";
  }
  return text;
}

fs::path expectations_path()
{
  return fs::path{SIRIUS_PROJECT_ROOT} / "test/meld/tpch_expectations.yaml";
}

/// The entry for @p label, or for @p fallback where @p label has none.
std::optional<report> expected(std::string const& label, std::string const& fallback)
{
  static YAML::Node const document = YAML::LoadFile(expectations_path().string())["queries"];
  YAML::Node const entry           = document[label] ? document[label] : document[fallback];
  if (!entry) { return std::nullopt; }
  report wanted;
  wanted.in_meld = entry["in_meld"].as<std::vector<std::string>>();
  for (auto const& stays : entry["with_sirius"]) {
    wanted.with_sirius.emplace_back(stays[0].as<std::string>(), stays[1].as<std::string>());
  }
  std::sort(wanted.in_meld.begin(), wanted.in_meld.end());
  std::sort(wanted.with_sirius.begin(), wanted.with_sirius.end());
  return wanted;
}

fs::path tpch_db_path()
{
  char const* env = std::getenv("SIRIUS_INTEGRATION_TEST_DB_PATH");
  return env
           ? fs::path(env)
           : fs::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/duckdb/integration.duckdb";
}

constexpr std::array<std::string_view, 8> kTables = {
  "nation", "region", "customer", "orders", "part", "partsupp", "supplier", "lineitem"};

class MeldTpchFixture : public sirius::test::GpuExecutionFixture {
 public:
  ~MeldTpchFixture() { con->Query("SET meld_units = false;"); }

  void use_native()
  {
    REQUIRE(fs::exists(tpch_db_path()));
    run_ok("ATTACH IF NOT EXISTS '" + tpch_db_path().string() + "' AS tpch (READ_ONLY);");
    run_ok("USE tpch;");
  }

  void use_parquet()
  {
    auto const dir = fs::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet";
    for (auto const table : kTables) {
      run_ok("CREATE VIEW IF NOT EXISTS " + std::string(table) +
             " AS SELECT * FROM read_parquet('" +
             (dir / (std::string(table) + ".parquet")).string() + "');");
    }
  }

  /// Runs @p spec with meld_units on against the CPU, and checks what Meld took of it.
  void check(sirius::test::tpch_query_spec const& spec, std::string const& scan)
  {
    auto const label = std::format("Q{:02}", spec.number);
    run_ok("SET meld_units = true;");
    if (spec.float_tolerance) {
      // Q1's averages, which the GPU sums in another order.
      compare_gpu_vs_cpu_approx(std::string(spec.sql), {6, 7, 8}, *spec.float_tolerance);
    } else {
      compare_gpu_vs_cpu(std::string(spec.sql));
    }
    auto const observed = report_of(sirius::meld::latest_placements());
    auto const wanted   = expected(label + "_" + scan, label);
    // Catch2 wraps a message at 80 columns, so the entry is written out whole as well.
    auto const written = fs::temp_directory_path() / ("meld_tpch_observed_" + scan + ".yaml");
    static std::set<std::string> started;
    std::ofstream(written, started.insert(scan).second ? std::ios::trunc : std::ios::app)
      << spelled(label, observed);
    INFO("observed, for " << expectations_path().string() << ", also in " << written.string()
                          << ":\n"
                          << spelled(label, observed));
    REQUIRE(wanted.has_value());
    CHECK(observed == *wanted);
  }
};

}  // namespace

TEST_CASE_METHOD(MeldTpchFixture, "meld_units - TPC-H Q1-Q22", "[meld_units][integration][TPC-H]")
{
  use_native();
  for (auto const& spec : sirius::test::kTpchQueries) {
    DYNAMIC_SECTION("Q" << spec.number) { check(spec, "native"); }
  }
}

TEST_CASE_METHOD(MeldTpchFixture,
                 "meld_units - TPC-H Q1-Q22 parquet",
                 "[meld_units][integration][TPC-H][parquet]")
{
  use_parquet();
  for (auto const& spec : sirius::test::kTpchQueries) {
    DYNAMIC_SECTION("Q" << spec.number) { check(spec, "parquet"); }
  }
}
