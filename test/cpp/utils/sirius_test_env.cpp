/*
 * Copyright 2025, Sirius Contributors.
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

#include "sirius_test_env.hpp"

#include "catch.hpp"
#include "util/env_guard.hpp"

#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime.h>

#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <duckdb/main/config.hpp>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace sirius::test {

std::filesystem::path integration_config_path()
{
  if (auto const* path = std::getenv("SIRIUS_TEST_INTEGRATION_CONFIG"); path && *path) {
    return std::filesystem::absolute(path);
  }
  return std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "integration" /
         "integration.yaml";
}

namespace {

void trim_cuda_memory_pools_impl()
{
  int original_device{};
  int device_count{};
  if (cudaGetDevice(&original_device) != cudaSuccess ||
      cudaGetDeviceCount(&device_count) != cudaSuccess) {
    return;
  }

  for (int device = 0; device < device_count; ++device) {
    if (cudaSetDevice(device) != cudaSuccess) { continue; }
    (void)cudaDeviceSynchronize();
    cudaMemPool_t pool{};
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
      (void)cudaMemPoolTrimTo(pool, /*minBytesToKeep=*/0);
    }

    // Sirius and a number of test fixtures use RMM resources with their own
    // non-default async pool.  Trimming only the CUDA default pool leaves
    // those allocations resident and can starve an isolated child process.
    auto current               = rmm::mr::get_current_device_resource_ref();
    cudaMemPool_t current_pool = nullptr;
    if (auto* adaptor =
          ::cuda::mr::resource_cast<cucascade::memory::reservation_aware_resource_adaptor>(
            &current)) {
      auto upstream = adaptor->get_upstream_resource();
      if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream)) {
        current_pool = mr->pool_handle();
      } else if (auto* mr =
                   ::cuda::mr::resource_cast<rmm::mr::cuda_async_view_memory_resource>(&upstream)) {
        current_pool = mr->pool_handle();
      } else if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_managed_memory_resource>(
                   &upstream)) {
        current_pool = mr->pool_handle();
      }
    } else if (auto* mr =
                 ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&current)) {
      current_pool = mr->pool_handle();
    } else if (auto* mr =
                 ::cuda::mr::resource_cast<rmm::mr::cuda_async_view_memory_resource>(&current)) {
      current_pool = mr->pool_handle();
    } else if (auto* mr =
                 ::cuda::mr::resource_cast<rmm::mr::cuda_async_managed_memory_resource>(&current)) {
      current_pool = mr->pool_handle();
    }
    if (current_pool != nullptr) { (void)cudaMemPoolTrimTo(current_pool, 0); }
  }
  (void)cudaSetDevice(original_device);
}

}  // namespace

void trim_cuda_memory_pools_for_testing() { trim_cuda_memory_pools_impl(); }

shared_test_env* g_shared_env           = nullptr;
shared_test_env* g_integration_env      = nullptr;
shared_test_env* g_integration_env_2gpu = nullptr;

std::unique_ptr<duckdb::DuckDB> open_sirius_db(char const* path,
                                               std::filesystem::path const& config_path)
{
  sirius::util::env_guard const config("SIRIUS_CONFIG_FILE", config_path.string());
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  duckdb::DBConfig db_config;
  db_config.SetOptionByName("allow_unsigned_extensions", duckdb::Value::BOOLEAN(true));
  return std::make_unique<duckdb::DuckDB>(path, &db_config);
}

std::filesystem::path write_config_admitting(std::filesystem::path const& base,
                                             int limit,
                                             std::filesystem::path const& out)
{
  std::ifstream input(base);
  std::string yaml((std::istreambuf_iterator<char>(input)), {});
  auto const root = yaml.find("sirius:");
  if (root == std::string::npos) {
    throw std::runtime_error("no sirius: root in " + base.string());
  }
  yaml.insert(root + 7, "\n  max_concurrent_queries: " + std::to_string(limit));
  std::ofstream(out) << yaml;
  return out;
}

shared_test_env::shared_test_env(const std::filesystem::path& config_path)
  : config_path_(config_path)
{
  create_db();
}

shared_test_env::~shared_test_env()
{
  // Destroy DuckDB — this releases the SiriusContext
  db_.reset();
}

void shared_test_env::create_db()
{
  // Creating DuckDB triggers the extension load callback, which reads the config
  // and creates + initializes the SiriusContext.
  db_ = open_sirius_db(nullptr, config_path_);

  // Disable Sirius for any other DuckDB instances created by tests (e.g. operator
  // tests that use their own memory manager) so they don't create a SiriusContext.
  setenv("SIRIUS_DISABLE", "1", 1);
}

duckdb::Connection shared_test_env::make_connection() { return duckdb::Connection(*db_); }

duckdb::DuckDB& shared_test_env::database() { return *db_; }

void shared_test_env::pause()
{
  // Destroy DuckDB — releases SiriusContext so isolated tests
  // can create their own DuckDB with a different config.
  db_.reset();
  trim_cuda_memory_pools_impl();
}

void shared_test_env::resume()
{
  // Recreate DuckDB with the shared config — reinitializes SiriusContext.
  create_db();
}

shared_test_env* acquire_integration_env_for(int num_gpus)
{
  if (num_gpus == 1) { return g_integration_env; }
  if (num_gpus == 2) { return has_gpus(2) ? g_integration_env_2gpu : nullptr; }
  return nullptr;
}

bool has_gpus(int n)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) { count = 0; }
  if (count >= n) { return true; }
  if (std::getenv("SIRIUS_TEST_SINGLE_GPU") != nullptr) {
    FAIL("test needs " << n << " GPUs but runs in a single-GPU shard; tag it [multi_gpu]");
  }
  WARN("test needs " << n << " GPUs, " << count << " visible; skipping");
  return false;
}

}  // namespace sirius::test
