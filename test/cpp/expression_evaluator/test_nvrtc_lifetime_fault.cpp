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

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/nvrtc_project_sink.hpp>
#include <expression_evaluator/nvrtc/string_constant_cache.hpp>
#include <utils/stream_gate.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using sirius::test::scoped_cuda_status_fault;
using namespace sirius::expr_test;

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

namespace {

/** Returns an INT32 column holding 0, 1, ... with no nulls. */
std::unique_ptr<cudf::column> make_sequence(cudf::size_type num_rows,
                                            rmm::cuda_stream const& stream,
                                            rmm::device_async_resource_ref mr)
{
  std::vector<std::int32_t> values(static_cast<std::size_t>(num_rows));
  std::iota(values.begin(), values.end(), 0);
  auto column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpyAsync(column->mutable_view().data<std::int32_t>(),
                          values.data(),
                          values.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice,
                          stream.value()) == cudaSuccess);
  stream.synchronize();
  return column;
}

/** Returns `column 0 > threshold` over an INTEGER column. */
std::unique_ptr<ast_node> greater_than(std::int32_t threshold)
{
  return make_cmp(sirius::comparison_type::gt,
                  make_ref_typed(0, sirius::logical_type::make(sirius::type_id::INTEGER)),
                  make_int_const(threshold));
}

/** Opens @p gate after 100 ms: while a sink that waits for its stream is still waiting. */
[[nodiscard]] std::jthread open_later(sirius::test::stream_gate& gate)
{
  return std::jthread{[&gate] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    gate.open();
  }};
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

  // A kernel's first launch loads its code, which would wait for the gated stream below.
  REQUIRE(filter().table->num_rows() == num_rows - 4501);

  sirius::test::stream_gate gate(stream);
  auto const opener = open_later(gate);
  scoped_cuda_status_fault fault{
    scoped_cuda_status_fault::launch_kernel, cudaErrorInvalidResourceHandle, 1, stream.value()};
  bool predicate_completed_first = false;
  try {
    (void)filter();
  } catch (std::runtime_error const& error) {
    predicate_completed_first = gate.passed();
    CHECK_THAT(error.what(),
               Catch::Matchers::ContainsSubstring("sirius_nvrtc_filter_scatter_kernel"));
  }
  CHECK(fault.consumed());
  CHECK(predicate_completed_first);
  stream.synchronize();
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
    return sirius::nvrtc::evaluate_project_sink(expressions, input, stream, mr);
  };

  REQUIRE(project().table->num_rows() == num_rows);
  stream.synchronize();

  sirius::test::stream_gate gate(stream);
  auto const opener = open_later(gate);
  // Keeps the completion event of the launches above in use, so the next evaluation needs a new
  // one.
  auto const queued = project();
  scoped_cuda_status_fault fault{scoped_cuda_status_fault::create_event, cudaErrorMemoryAllocation};
  bool kernel_completed_first = false;
  try {
    (void)project();
  } catch (std::runtime_error const& error) {
    kernel_completed_first = gate.passed();
    CHECK_THAT(error.what(), Catch::Matchers::ContainsSubstring("kernel retire"));
  }
  CHECK(fault.consumed());
  CHECK(kernel_completed_first);
  stream.synchronize();
}
