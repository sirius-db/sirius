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

#include "codegen/util/stream_pool.hpp"
#include "utils/cuda_status_fault.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <array>
#include <chrono>
#include <future>
#include <optional>

namespace {
using fault = sirius::test::scoped_cuda_status_fault;

cudaError_t query_on_another_thread(cudaStream_t stream)
{
  return std::async(std::launch::async, [stream] { return cudaStreamQuery(stream); }).get();
}
}  // namespace

TEST_CASE("a pending synchronize_stream fault reports its stream busy until a wait takes it",
          "[cuda_status_fault]")
{
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  rmm::cuda_stream target;
  rmm::cuda_stream other;
  REQUIRE(cudaStreamQuery(target.value()) == cudaSuccess);
  {
    fault injection{fault::synchronize_stream, cudaErrorInvalidValue, 1, target.value()};
    CHECK(cudaStreamQuery(target.value()) == cudaErrorNotReady);
    CHECK(cudaStreamQuery(other.value()) == cudaSuccess);
    CHECK(query_on_another_thread(target.value()) == cudaSuccess);
    // The skipped wait succeeds and leaves the fault pending.
    CHECK(cudaStreamSynchronize(target.value()) == cudaSuccess);
    CHECK_FALSE(injection.consumed());
    CHECK(cudaStreamQuery(target.value()) == cudaErrorNotReady);
    CHECK(cudaStreamSynchronize(target.value()) == cudaErrorInvalidValue);
    CHECK(injection.consumed());
    CHECK(cudaStreamQuery(target.value()) == cudaSuccess);
  }
  CHECK(cudaStreamQuery(target.value()) == cudaSuccess);
}

TEST_CASE("a synchronize_stream fault for any stream leaves stream queries real",
          "[cuda_status_fault]")
{
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  rmm::cuda_stream stream;
  fault injection{fault::synchronize_stream, cudaErrorInvalidValue};
  CHECK(cudaStreamQuery(stream.value()) == cudaSuccess);
  CHECK(cudaStreamSynchronize(stream.value()) == cudaErrorInvalidValue);
  CHECK(injection.consumed());
}

TEST_CASE("Simpatico's drain makes the wait a pending synchronize_stream fault counts",
          "[cuda_status_fault]")
{
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  rmm::cuda_stream stream;
  std::array const streams{::cuda::stream_ref{stream.value()}};
  fault injection{fault::synchronize_stream, cudaErrorInvalidValue, 0, stream.value()};
  CHECK(simpatico::synchronize_distinct(streams) == cudaErrorInvalidValue);
  CHECK(injection.consumed());
}

TEST_CASE("rearm chains a stream-scoped follow-up fault from on_match", "[cuda_status_fault]")
{
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  rmm::cuda_stream first;
  rmm::cuda_stream second;
  cudaEvent_t event = nullptr;
  REQUIRE(cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess);

  cudaStream_t observed = nullptr;
  bool follow_up_fired  = false;
  std::optional<fault> injection;
  injection.emplace(fault::record_event, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
    observed = injection->matched_stream();
    injection->rearm(fault::synchronize_stream_unjoined,
                     cudaErrorInvalidValue,
                     0,
                     observed,
                     std::chrono::milliseconds{},
                     [&] { follow_up_fired = true; });
  });

  CHECK(cudaEventRecord(event, first.value()) == cudaSuccess);
  CHECK(observed == first.value());
  CHECK_FALSE(injection->consumed());
  // Unmatched stream still synchronizes normally and does not consume the chained fault.
  CHECK(cudaStreamSynchronize(second.value()) == cudaSuccess);
  CHECK_FALSE(follow_up_fired);
  // Real stream queries are left untouched for synchronize_stream_unjoined.
  REQUIRE(cudaEventSynchronize(event) == cudaSuccess);
  CHECK(cudaStreamQuery(first.value()) == cudaSuccess);
  CHECK(cudaStreamSynchronize(first.value()) == cudaErrorInvalidValue);
  CHECK(follow_up_fired);
  CHECK(injection->consumed());
  CHECK(injection->matched_stream() == first.value());

  injection.reset();
  REQUIRE(cudaStreamSynchronize(first.value()) == cudaSuccess);
  REQUIRE(cudaEventDestroy(event) == cudaSuccess);
}

TEST_CASE("select_device fault intercepts cudaSetDevice and supports rearm", "[cuda_status_fault]")
{
  int initial_device = 0;
  REQUIRE(cudaGetDevice(&initial_device) == cudaSuccess);
  bool chained_fired = false;
  std::optional<fault> injection;
  injection.emplace(
    fault::select_device, cudaErrorInvalidDevice, 1, nullptr, std::chrono::milliseconds{}, [&] {
      injection->rearm(
        fault::select_device, cudaErrorInvalidValue, 0, nullptr, std::chrono::milliseconds{}, [&] {
          chained_fired = true;
        });
    });
  CHECK(cudaSetDevice(initial_device) == cudaSuccess);
  CHECK_FALSE(injection->consumed());
  CHECK(cudaSetDevice(initial_device) == cudaErrorInvalidDevice);
  CHECK_FALSE(chained_fired);
  CHECK(cudaSetDevice(initial_device) == cudaErrorInvalidValue);
  CHECK(chained_fired);
  CHECK(injection->consumed());
  CHECK(cudaSetDevice(initial_device) == cudaSuccess);
}
