// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/test_paths.hpp"

#include <dlfcn.h>
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
#include <paimon/memory/memory_pool.h>
#endif

namespace sirius::test {

inline std::filesystem::path paimon_reference_db()
{
  return std::filesystem::canonical(
    test_project_root() / "test/cpp/integration/data/paimon_conformance/warehouse/reference.db");
}

inline void load_paimon_modules()
{
  // The SDK registers factories on dlopen. They must stay loaded for the process lifetime.
  static const bool loaded = [] {
    auto const* dir = std::getenv("SIRIUS_TEST_PAIMON_SDK_LIB_DIR");
    if ((dir && !std::filesystem::path(dir).is_absolute()) ||
        (!dir && std::getenv("SIRIUS_TEST_PROJECT_ROOT"))) {
      throw std::runtime_error("Expected an absolute SIRIUS_TEST_PAIMON_SDK_LIB_DIR");
    }
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    Dl_info core{};
    if (!dladdr(reinterpret_cast<void const*>(&paimon::GetMemoryPool), &core) || !core.dli_fname)
      throw std::runtime_error("Cannot locate the linked Paimon SDK");
    auto linked = std::filesystem::canonical(core.dli_fname).parent_path();
#endif
    for (std::filesystem::path module :
         {SIRIUS_PAIMON_LOCAL_MODULE, SIRIUS_PAIMON_AVRO_MODULE, SIRIUS_PAIMON_PARQUET_MODULE}) {
      if (dir) module = std::filesystem::path(dir) / module.filename();
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
      if (!std::filesystem::equivalent(module, linked / module.filename()))
        throw std::runtime_error("Paimon module differs from the linked SDK");
#endif
      if (!dlopen(module.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        auto error = dlerror();
        throw std::runtime_error(error ? error : "Cannot load Paimon SDK test module");
      }
    }
    return true;
  }();
  (void)loaded;
}

}  // namespace sirius::test
