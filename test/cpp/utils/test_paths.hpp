// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace sirius::test {

// A relocated executable must never search the build checkout for missing inputs.
inline std::filesystem::path test_project_root()
{
  auto const* root = std::getenv("SIRIUS_TEST_PROJECT_ROOT");
  if (!root) return SIRIUS_PROJECT_ROOT;
  if (!std::filesystem::path(root).is_absolute() || !std::filesystem::is_directory(root)) {
    throw std::runtime_error("Invalid SIRIUS_TEST_PROJECT_ROOT");
  }
  return root;
}

}  // namespace sirius::test
