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
 * @file test_nvrtc_kernel_launches.cpp
 * @brief Verifies that `nvrtc::kernel_launches` keeps a kernel loaded until its launch has
 *        completed on every path out of an evaluation.
 *
 * A kernel is loaded while its `CompiledKernel` has an owner, which a `std::weak_ptr` observes once
 * the caches have given up theirs. A `stream_gate` keeps a launch queued for as long as a test
 * needs. Each test queues one launch behind a gate.
 *
 * The driver holds the unloading of a library back while a gate holds a stream, so nothing may give
 * up the last owner of a kernel in that time: `store_fixture` first leaves the caches and the
 * retire list without a kernel of an earlier test.
 */

#include "codegen/jit/kernel_cache.hpp"
#include "codegen/jit/nvrtc_compiler.hpp"

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression_evaluator/nvrtc/device_runtime/abi_constants.cuh>
#include <expression_evaluator/nvrtc/sink_launch.hpp>
#include <sirius/exception.hpp>
#include <utils/stream_gate.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

using sirius::nvrtc::kernel_launches;
using sirius::test::stream_gate;

namespace {

using kernel_handle = std::shared_ptr<codegen::jit::CompiledKernel const>;

/** A value without a status bit, so that `read_status_words` reads it back and reports nothing. */
constexpr std::uint32_t marker = 0x600DCAF0U;

/** More threads than a block may hold: the driver rejects the launch without queuing it. */
constexpr unsigned oversized_block = 2048;

constexpr char const* store_entry = "sirius_test_store_kernel";
constexpr char const* store_what  = "cuLaunchKernel(sirius_test_store_kernel)";

/**
 * Returns the kernel `(uint32_t* word, uint32_t value)` that stores @p value into @p word. Kernels
 * of different @p variant are separate kernels to every cache.
 */
kernel_handle compile_store_kernel(int variant)
{
  return sirius::nvrtc::compile_sink_kernel(
    store_entry,
    std::format(
      "// variant {}\n"
      "extern \"C\" __global__ void sirius_test_store_kernel(uint32_t* word, uint32_t value)\n"
      "{{\n"
      "  if (blockIdx.x == 0 && threadIdx.x == 0) {{ word[0] = value; }}\n"
      "}}\n",
      variant),
    /*fuse_multiply_add=*/false);
}

/**
 * Leaves the handles outside the caches as the only owners of the kernels compiled so far: empties
 * `KernelCache`, and compiles the other store kernel, which makes the sink table follow. Returns
 * that kernel.
 */
kernel_handle drop_cache_ownership()
{
  codegen::jit::KernelCache::instance().clear();
  return compile_store_kernel(1);
}

/**
 * A stream, a device word, and two store kernels that have been launched once on the stream:
 * `kernel`, which only the fixture and the caches own, and `other`, which the retire list holds as
 * well.
 */
struct store_fixture {
  store_fixture()
  {
    // A kernel's first launch loads its code, which would wait for a gated stream. Retiring a
    // launch makes the retire list give up what it held for earlier tests, all of it once the
    // device is idle.
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    {
      kernel_launches launches{stream};
      launch(launches, other);
      launches.retire_after_completion();
    }
    kernel_launches launches{stream};
    launch(launches, kernel);
    std::array<std::uint32_t, 1> host{};
    (void)launches.read_status_words(host, word_ptr);
  }

  /** Queues @p handle through @p launches with @p block_threads threads to store `value`. */
  void launch(kernel_launches& launches, kernel_handle handle, unsigned block_threads = 32)
  {
    launches.launch(std::move(handle), 1, block_threads, args.data(), store_what);
  }

  /** Waits for the stream and returns the device word. */
  [[nodiscard]] std::uint32_t read_word()
  {
    std::uint32_t host = 0;
    REQUIRE(
      cudaMemcpyAsync(&host, word_ptr, sizeof(host), cudaMemcpyDeviceToHost, stream.value()) ==
      cudaSuccess);
    stream.synchronize();
    return host;
  }

  rmm::cuda_stream stream;
  rmm::device_uvector<std::uint32_t> word{1, stream, cudf::get_current_device_resource_ref()};
  std::uint32_t* word_ptr{word.data()};
  std::uint32_t value{0};
  std::array<void*, 2> args{&word_ptr, &value};
  /** Compiled after the caches were emptied, which unloads the kernels of earlier tests. */
  kernel_handle other{drop_cache_ownership()};
  kernel_handle kernel{compile_store_kernel(0)};
};

/** Waits until @p flag is set, for at most ten seconds, and returns whether it was. */
[[nodiscard]] bool wait_for(std::atomic<bool> const& flag)
{
  auto const give_up_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!flag.load() && std::chrono::steady_clock::now() < give_up_at) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return flag.load();
}

}  // namespace

TEST_CASE("kernel_launches - a launch the driver rejects waits for the launches queued before it",
          "[nvrtc_jit][kernel_launches]")
{
  store_fixture fx;
  fx.value = marker;
  stream_gate gate(fx.stream);
  std::atomic<bool> about_to_fail{false};
  bool rejected       = false;
  bool passed_at_exit = false;
  std::thread worker([&] {
    try {
      kernel_launches launches{fx.stream};
      fx.launch(launches, fx.kernel);
      about_to_fail = true;
      fx.launch(launches, fx.kernel, oversized_block);
    } catch (std::runtime_error const&) {
      rejected = true;
    }
    passed_at_exit = gate.passed();
  });
  bool const reached = wait_for(about_to_fail);
  // Long enough for the exception to leave the scope if nothing held it back.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  gate.open();
  worker.join();

  CHECK(reached);
  CHECK(rejected);
  CHECK(passed_at_exit);
  CHECK(fx.read_word() == marker);
}

TEST_CASE(
  "kernel_launches - an exception leaves the kernel loaded while its launch is queued, "
  "whoever else gives it up",
  "[nvrtc_jit][kernel_launches]")
{
  store_fixture fx;
  std::weak_ptr<codegen::jit::CompiledKernel const> const loaded{fx.kernel};
  stream_gate gate(fx.stream);
  std::atomic<bool> about_to_fail{false};
  std::thread worker([&, kernel = std::move(fx.kernel)]() mutable {
    try {
      kernel_launches launches{fx.stream};
      fx.launch(launches, kernel);
      about_to_fail = true;
      fx.launch(launches, std::move(kernel), oversized_block);
    } catch (std::runtime_error const&) {
    }
  });
  bool const reached = wait_for(about_to_fail);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  (void)drop_cache_ownership();
  bool const loaded_while_queued = !loaded.expired();
  gate.open();
  worker.join();

  CHECK(reached);
  CHECK(loaded_while_queued);
  CHECK(loaded.expired());
}

TEST_CASE(
  "kernel_launches - retire_after_completion returns without waiting and keeps the kernel "
  "loaded until its launch has completed",
  "[nvrtc_jit][kernel_launches]")
{
  store_fixture fx;
  fx.value = marker;
  std::weak_ptr<codegen::jit::CompiledKernel const> const loaded{fx.kernel};
  stream_gate gate(fx.stream);
  {
    kernel_launches launches{fx.stream};
    fx.launch(launches, std::move(fx.kernel));
    launches.retire_after_completion();
  }
  CHECK_FALSE(gate.passed());
  (void)drop_cache_ownership();
  CHECK_FALSE(loaded.expired());

  gate.open();
  CHECK(fx.read_word() == marker);
  // The list gives up the kernels of completed launches when the next evaluation retires its own.
  {
    kernel_launches launches{fx.stream};
    fx.launch(launches, fx.other);
    launches.retire_after_completion();
  }
  CHECK(loaded.expired());
  fx.stream.synchronize();
}

TEST_CASE("kernel_launches - the status readback covers the launches, with or without a SQL error",
          "[nvrtc_jit][kernel_launches]")
{
  auto const status = GENERATE(std::uint32_t{0},
                               sirius::nvrtc::abi::status_overflow_bit,
                               sirius::nvrtc::abi::status_subquery_error_bit);
  CAPTURE(status);
  store_fixture fx;
  fx.value = status;
  std::weak_ptr<codegen::jit::CompiledKernel const> const loaded{fx.kernel};
  {
    kernel_launches launches{fx.stream};
    fx.launch(launches, std::move(fx.kernel));
    std::array<std::uint32_t, 1> host{marker};
    if (status == sirius::nvrtc::abi::status_subquery_error_bit) {
      CHECK_THROWS_AS(launches.read_status_words(host, fx.word_ptr),
                      sirius::invalid_input_exception);
    } else {
      // Overflow Poison is the caller's to raise or to hand on.
      CHECK(launches.read_status_words(host, fx.word_ptr) ==
            (status == sirius::nvrtc::abi::status_overflow_bit));
      CHECK(host[0] == status);
    }
  }
  // Neither kept by the retire list nor leaked: the caches held the last other owners.
  (void)drop_cache_ownership();
  CHECK(loaded.expired());
}

TEST_CASE("kernel_launches - a rejected launch queues nothing and leaves the object usable",
          "[nvrtc_jit][kernel_launches]")
{
  store_fixture fx;
  fx.value = marker;
  {
    stream_gate gate(fx.stream);
    {
      kernel_launches launches{fx.stream};
      CHECK_THROWS_AS(fx.launch(launches, fx.kernel, oversized_block), std::runtime_error);
    }
    // Nothing was queued, so leaving the scope did not wait for the stream.
    CHECK_FALSE(gate.passed());
    gate.open();
    fx.stream.synchronize();
  }

  kernel_launches launches{fx.stream};
  CHECK_THROWS_AS(fx.launch(launches, fx.kernel, oversized_block), std::runtime_error);
  fx.launch(launches, fx.kernel);
  std::array<std::uint32_t, 1> host{};
  (void)launches.read_status_words(host, fx.word_ptr);
  CHECK(host[0] == marker);
}
