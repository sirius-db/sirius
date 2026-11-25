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

/**
 * @file test_nvrtc_lifetime_fault.cpp
 * @brief Verifies what the `NVRTC_JIT` evaluator leaves behind when a CUDA call fails between two
 *        steps that belong together: a string-constant upload that was claimed but not started.
 */

#include "utils/cuda_status_fault.hpp"

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/string_constant_cache.hpp>

#include <stdexcept>
#include <string>

using sirius::test::scoped_cuda_status_fault;

TEST_CASE(
  "string_constant_cache - an acquisition that fails before its upload starts leaves no "
  "upload for later acquisitions to wait on",
  "[nvrtc_jit][string_constant_cache][cuda_status_fault]")
{
  std::string const pool = "a pool of string constants";
  rmm::cuda_stream stream;
  sirius::nvrtc::string_constant_cache const cache;
  {
    // The stream's last-use event is created between claiming the pool and uploading it.
    scoped_cuda_status_fault fault{scoped_cuda_status_fault::create_event,
                                   cudaErrorMemoryAllocation};
    CHECK_THROWS_WITH(cache.acquire(pool, stream),
                      Catch::Matchers::ContainsSubstring("event create"));
    CHECK(fault.consumed());
  }
  // An entry left behind has no upload running: the acquisition below would wait on it for good.
  REQUIRE(cache.upload_count_for_testing() == 0);

  auto const copy = cache.acquire(pool, stream);
  std::string host(pool.size(), '\0');
  REQUIRE(cudaMemcpyAsync(
            host.data(), copy.data(), pool.size(), cudaMemcpyDeviceToHost, stream.value()) ==
          cudaSuccess);
  stream.synchronize();
  CHECK(host == pool);
  CHECK(cache.upload_count_for_testing() == 1);
}
