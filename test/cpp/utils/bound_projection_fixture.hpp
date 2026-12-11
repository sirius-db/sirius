// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/parquet_fixture_utils.hpp"

#include <duckdb/common/string_util.hpp>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace sirius::test {

inline std::string write_bound_projection(scratch_dir const& scratch, std::string const& kind)
{
  auto path = scratch.file(kind + ".parquet");
  auto script =
    std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/planner/write_bound_projection.py";
  auto quote = [](std::string const& s) {
    return "'" + duckdb::StringUtil::Replace(s, "'", "'\\''") + "'";
  };
  auto command = "python3 -B " + quote(script.string()) + " " + quote(kind) + " " + quote(path);
  REQUIRE(std::system(command.c_str()) == 0);
  return path;
}

}  // namespace sirius::test
