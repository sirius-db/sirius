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
#include "catch.hpp"
#include "op/scan/paimon/paimon_native_read.hpp"
#include "utils/sirius_test_env.hpp"

#include <dlfcn.h>
#include <paimon/memory/memory_pool.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
namespace sirius::test::paimon {
struct native_fixture {
  std::shared_ptr<::paimon::MemoryPool> pool{::paimon::GetMemoryPool()};

  native_fixture()
  {
    static bool const loaded = [] {
      auto const* sdk_lib = std::getenv("SIRIUS_TEST_PAIMON_SDK_LIB_DIR");
      for (auto path :
           {SIRIUS_PAIMON_LOCAL_MODULE, SIRIUS_PAIMON_AVRO_MODULE, SIRIUS_PAIMON_PARQUET_MODULE}) {
        auto module_path = std::filesystem::path(path);
        if (sdk_lib && *sdk_lib) {
          module_path = std::filesystem::path(sdk_lib) / module_path.filename();
        }
        auto module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!module) throw std::runtime_error(dlerror());
        // SDK's process-global registry owns factories from this DSO until exit.
        // Keep its mapping resident; per-reader dlclose would leave dangling factories.
      }
      return true;
    }();
    (void)loaded;
  }
};
inline sirius::op::scan::paimon_read_metadata fixture_metadata()
{
  auto path = test_project_root() /
              "test/cpp/integration/data/paimon_conformance/warehouse/reference.db/append_basic";
  std::ifstream file(path / "schema/schema-0");
  REQUIRE(file.good());
  std::ostringstream schema;
  schema << file.rdbuf();
  sirius::op::scan::paimon_read_metadata metadata{path.string(), "main", schema.str(), 0, 1, {}};
  return metadata;
}
}  // namespace sirius::test::paimon
