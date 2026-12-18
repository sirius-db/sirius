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
 *        steps that belong together: a string-constant upload that was claimed but not started, and
 *        a sink whose kernel is queued when the sink's next step fails.
 */

#include "ast_test_support.hpp"
#include "utils/cuda_status_fault.hpp"

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/constant_pool_cache.hpp>
#include <expression_evaluator/nvrtc/nvrtc_project_sink.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <semaphore>
#include <string>
#include <utility>

using sirius::test::scoped_cuda_status_fault;
using namespace sirius::expr_test;

TEST_CASE("constant_pool_cache - acquisitions with a pending upload retry after it fails",
          "[nvrtc_jit][constant_pool_cache][cuda_status_fault]")
{
  using namespace std::chrono_literals;
  using sirius::nvrtc::constant_pool_cache;
  std::string const pool = "a pool of string constants";
  std::array<rmm::cuda_stream, 3> streams;
  constant_pool_cache const cache;
  std::binary_semaphore upload_claimed{0};
  std::binary_semaphore fail_upload{0};
  std::counting_semaphore<2> pending_found{0};
  bool uploader_released     = false;
  auto const wait_for_worker = [](auto const& worker) {
    if (worker.wait_for(10s) != std::future_status::ready) {
      std::fputs("constant_pool_cache test: an acquisition did not finish\n", stderr);
      std::abort();
    }
  };

  auto uploader = std::async(std::launch::async, [&] {
    scoped_cuda_status_fault fault(
      scoped_cuda_status_fault::create_event, cudaErrorMemoryAllocation, 0, nullptr, {}, [&] {
        upload_claimed.release();
        uploader_released = fail_upload.try_acquire_for(30s);
      });
    return cache.acquire(pool, streams[0]);
  });
  if (!upload_claimed.try_acquire_for(10s)) {
    fail_upload.release();
    wait_for_worker(uploader);
    FAIL("the uploader did not claim the pool");
  }

  auto const acquire_pending = [&](int index) {
    // Each consumer creates its first last-use event after retaining the pending entry.
    scoped_cuda_status_fault observe(
      scoped_cuda_status_fault::create_event, cudaSuccess, 0, nullptr, {}, [&] {
        pending_found.release();
      });
    return cache.acquire(pool, streams[index]);
  };
  auto first  = std::async(std::launch::async, acquire_pending, 1);
  auto second = std::async(std::launch::async, acquire_pending, 2);
  auto const acquired_pending =
    pending_found.try_acquire_for(10s) && pending_found.try_acquire_for(10s);
  fail_upload.release();
  wait_for_worker(uploader);
  wait_for_worker(first);
  wait_for_worker(second);
  REQUIRE(acquired_pending);
  CHECK(uploader_released);
  CHECK_THROWS_WITH(uploader.get(), Catch::Matchers::ContainsSubstring("event create"));

  auto const first_copy  = first.get();
  auto const second_copy = second.get();
  CHECK(first_copy.data() == second_copy.data());
  CHECK(cache.upload_count_for_testing() == 1);
  std::string actual(pool.size(), '\0');
  REQUIRE(cudaMemcpyAsync(actual.data(),
                          first_copy.data(),
                          actual.size(),
                          cudaMemcpyDeviceToHost,
                          streams[1].value()) == cudaSuccess);
  streams[1].synchronize();
  CHECK(actual == pool);
}

TEST_CASE(
  "constant_pool_cache - an acquisition that fails before its upload starts leaves no "
  "upload for later acquisitions to wait on",
  "[nvrtc_jit][constant_pool_cache][cuda_status_fault]")
{
  std::string const pool = "a pool of string constants";
  rmm::cuda_stream stream;
  sirius::nvrtc::constant_pool_cache const cache;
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

  (void)cache.acquire(pool, stream);
  CHECK(cache.upload_count_for_testing() == 1);
}

namespace {

/** Returns an INT32 column holding 0, 1, ... with no nulls. */
std::unique_ptr<cudf::column> make_sequence(cudf::size_type num_rows,
                                            rmm::cuda_stream const& stream,
                                            ::cuda::mr::device_resource_ref mr)
{
  return cudf::sequence(
    num_rows, cudf::numeric_scalar<std::int32_t>(0, true, stream, mr), stream, mr);
}

/** Returns `column 0 > threshold` over an INTEGER column. */
std::unique_ptr<ast_node> greater_than(std::int32_t threshold)
{
  return make_cmp(sirius::comparison_type::gt,
                  make_ref_typed(0, sirius::logical_type::make(sirius::type_id::INTEGER)),
                  make_int_const(threshold));
}

}  // namespace

TEST_CASE(
  "NVRTC_JIT filter - a rejected scatter launch leaves the sink only after the queued "
  "predicate kernel has completed",
  "[nvrtc_jit][kernel_launches][cuda_status_fault]")
{
  // More than one tile of rows, so that the filter launches a predicate and a scatter kernel.
  constexpr cudf::size_type num_rows = 9000;
  // Stream-ordered, so that freeing the sink's buffers never waits on the host for the stream.
  rmm::mr::cuda_async_memory_resource mr;
  rmm::cuda_stream stream;
  auto const column = make_sequence(num_rows, stream, mr);
  cudf::table_view const input{{column->view()}};
  auto const predicate = greater_than(4500);
  auto const filter    = [&] {
    return sirius::nvrtc::evaluate_filter_sink(
      *predicate, input, input, /*want_survivors=*/false, stream, mr);
  };

  REQUIRE(filter().table->num_rows() == num_rows - 4501);

  scoped_cuda_status_fault fault{
    scoped_cuda_status_fault::launch_kernel, cudaErrorInvalidResourceHandle, 1, stream.value()};
  CHECK_THROWS_WITH(filter(),
                    Catch::Matchers::ContainsSubstring("sirius_nvrtc_filter_scatter_kernel"));
  CHECK(fault.consumed());
  CHECK(fault.observed_stream_count() == 1);
  CHECK(fault.all_submitted_streams_joined());
}

TEST_CASE(
  "NVRTC_JIT projection - a kernel that cannot be kept loaded past the sink completes "
  "before the error leaves the sink",
  "[nvrtc_jit][kernel_launches][cuda_status_fault]")
{
  constexpr cudf::size_type num_rows = 1000;
  rmm::mr::cuda_async_memory_resource mr;
  rmm::cuda_stream stream;
  auto const column = make_sequence(num_rows, stream, mr);
  cudf::table_view const input{{column->view()}};
  // A comparison of a column without nulls is never NULL and cannot overflow, so the sink reads no
  // status back and returns without waiting for its kernel.
  auto const expression = greater_than(500);
  std::array<sirius::ast::node const*, 1> const expressions{expression.get()};
  auto const project = [&] {
    auto result = sirius::nvrtc::evaluate_project_sink(expressions, input, stream, mr);
    REQUIRE(result);
    return std::move(*result);
  };

  REQUIRE(project().table->num_rows() == num_rows);
  stream.synchronize();

  scoped_cuda_status_fault fault{
    scoped_cuda_status_fault::record_event, cudaErrorInvalidResourceHandle, 0, stream.value()};
  CHECK_THROWS_WITH(project(), Catch::Matchers::ContainsSubstring("kernel retire"));
  CHECK(fault.consumed());
  CHECK(fault.observed_stream_count() == 1);
  CHECK(fault.all_submitted_streams_joined());
}
