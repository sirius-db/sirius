// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <paimon/fs/file_system_factory.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

namespace sirius::op::scan::paimon_plan_test {

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
inline constexpr auto planned      = paimon_append_plan::decision::raw;
inline constexpr auto option_route = paimon_split_decision::raw;
#else
inline constexpr auto planned      = paimon_append_plan::decision::missing_split_eligibility;
inline constexpr auto option_route = paimon_split_decision::missing_split_eligibility;
#endif

struct planner {
  std::filesystem::path root;
  paimon_read_metadata metadata{root.string(), "main", {}, 0, 2, {}};
  std::weak_ptr<void> retained;
  paimon_planning_environment env{std::make_shared<int>(1),
                                  {},
                                  {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
                                  [this](uint64_t bytes) -> std::shared_ptr<void> {
                                    REQUIRE(bytes == env.limits.max_pool_bytes);
                                    if (!retained.expired()) return {};
                                    auto grant = std::make_shared<int>(1);
                                    retained   = grant;
                                    return grant;
                                  }};
  explicit planner(std::filesystem::path table = sirius::test::paimon_reference_db() /
                                                 "append_basic")
    : root(std::move(table))
  {
    sirius::test::load_paimon_modules();
    std::ifstream file(root / "schema/schema-0");
    REQUIRE(file.good());
    std::ostringstream json;
    json << file.rdbuf();
    metadata.schema_json = json.str();
    auto local           = paimon::FileSystemFactory::Get("local", metadata.path, {});
    REQUIRE(local.ok());
    env.filesystem = std::move(local).value();
  }
  auto run(std::vector<int32_t> ids = {1, 0}) { return plan_paimon_append(metadata, ids, env, {}); }
};

template <class F>
void refuses(paimon_refusal expected, F call, char const* detail = nullptr)
{
  try {
    call();
    FAIL("expected the planner to refuse");
  } catch (paimon_planning_error const& error) {
    INFO(error.what());
    REQUIRE(error.reason == expected);
    if (detail) CHECK_THAT(error.what(), Catch::Matchers::ContainsSubstring(detail));
  }
}

}  // namespace sirius::op::scan::paimon_plan_test
