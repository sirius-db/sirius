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

#include "codegen/jit/nvrtc_compiler.hpp"

#include <cuda.h>
#include <cuda/stream>

#include <expression_evaluator/nvrtc/device_runtime.hpp>
#include <expression_evaluator/nvrtc/kernel_abi.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

/**
 * @file
 * @brief What every `NVRTC_JIT` sink shares around its generated kernel: the tile shape, the
 *        emitters for the kernel head and the status flags, compiling or fetching the kernel behind
 *        the device runtime preamble, and `kernel_launches`, which launches it, keeps it loaded
 *        until the launch has completed, and reads the status words back.
 *
 * All functions here are stream-ordered on the stream they are given and throw `sirius` exceptions
 * on failure.
 */

namespace sirius::nvrtc {

/**
 * @brief Rows a block processes per launch: @p block_threads threads each handling
 *        @p items_per_thread rows strided by the block width.
 */
struct tile_config {
  int block_threads;
  int items_per_thread;
  [[nodiscard]] constexpr int tile_rows() const noexcept
  {
    return block_threads * items_per_thread;
  }
  [[nodiscard]] constexpr int num_warps() const noexcept { return block_threads / 32; }
};

/**
 * @brief Appends the kernel head `extern "C" __global__ void <entry>(<parameters>)` and the opening
 *        brace with the ABI's per-thread prelude to @p out, after the source of the
 *        @p fragments the kernel's statements call into.
 *
 * The fragments are part of the kernel body, so two kernels that differ only in them are
 * different kernels to every cache.
 */
void emit_kernel_head(std::string& out,
                      std::string_view entry,
                      kernel_abi const& abi,
                      std::span<optional_fragment const> fragments);

/**
 * @brief Appends the end-of-kernel reduction of a per-thread flag: one warp ballot of @p flag_var,
 *        then lane 0 ORs @p status_bit into `<status_array>[0]`.
 */
void emit_status_flag_or(std::string& out,
                         std::string_view flag_var,
                         std::string_view status_array,
                         std::string_view status_bit);

/** @brief The most bytes of NVRTC's diagnostics that `compile_failure_message` quotes. */
inline constexpr std::size_t max_compile_diagnostic_bytes = 2048;

/**
 * @brief Returns the message of the exception that `compile_sink_kernel` throws when NVRTC rejects
 *        a kernel.
 *
 * The message names the kernel and the failure, quotes the first lines of the diagnostics, and
 * says where the kernel source is. It never holds the source itself, which is tens of kilobytes
 * that every log line and client error quoting the exception would repeat.
 *
 * @param entry The kernel's entry symbol.
 * @param error What the compile pipeline reports, for example the failing NVRTC call and its
 *              result.
 * @param diagnostics NVRTC's log. More than `max_compile_diagnostic_bytes` of it is cut after the
 *                    last whole line that fits, and the message states how many bytes it left out.
 * @param dump_path The file that holds the kernel source, or nullopt when the source went to the
 *                  debug log instead.
 */
[[nodiscard]] std::string compile_failure_message(std::string_view entry,
                                                  std::string_view error,
                                                  std::string_view diagnostics,
                                                  std::optional<std::string_view> dump_path);

/**
 * @brief Returns the compiled kernel @p entry whose source is the device runtime preamble followed
 *        by @p kernel_body, compiling it with NVRTC when neither this process nor the disk cache
 *        has it. `SIRIUS_NVRTC_DUMP_DIR` receives the full source of every compile.
 *
 * The in-process lookup is keyed by (entry, body, device architecture, @p fuse_multiply_add), so it
 * is proportional to the generated body rather than the preamble and never hands out a kernel built
 * for another SM or with the other multiply-add choice.
 *
 * The source is compiled without named headers: it cannot `#include` anything, and takes its
 * fixed-width integer types from the device runtime.
 *
 * @param fuse_multiply_add Whether NVRTC may fuse a floating-point multiplication with an addition
 *                          or subtraction of its product (`CompileOptions::fuse_multiply_add`).
 *                          Without it a DOUBLE or FLOAT result is that of the separately rounded
 *                          operations DuckDB and the cuDF strategies run, whatever multiply-add
 *                          chain the expression holds.
 *
 * @throws internal_exception with the `compile_failure_message` when NVRTC rejects the source. The
 *         source is then in the file `SIRIUS_NVRTC_DUMP_DIR` received or, without one, logged once
 *         at debug level. Nothing here retries another way: the caller's query fails or takes CPU
 *         Replay.
 */
[[nodiscard]] std::shared_ptr<codegen::jit::CompiledKernel const> compile_sink_kernel(
  std::string_view entry, std::string const& kernel_body, bool fuse_multiply_add);

/**
 * @brief The kernels one evaluation launches on one stream, kept loaded until they have completed.
 *
 * A sink launches its kernels only through this class, which takes each kernel's handle with the
 * launch and gives it up only once the stream has passed that launch, on every path out of the
 * evaluation: after a wait for the stream (`read_status_words`, or the destructor when an exception
 * leaves the evaluation first), or through the process-wide list that `retire_after_completion`
 * hands the handles to. Dropping the other owners of a kernel, as `KernelCache::clear()` does,
 * therefore never unloads code that is queued or running.
 *
 * Declare the object after the device buffers and the `kernel_arguments` its kernels use, so that
 * the destructor's wait comes before they are destroyed. The stream's device must be current for
 * every member, the destructor included.
 */
class kernel_launches {
 public:
  explicit kernel_launches(::cuda::stream_ref stream) noexcept : _stream(stream) {}

  /**
   * @brief Waits for the stream if a launch may still be running.
   *
   * If that wait fails, nothing shows that the launches have completed, so the kernels are never
   * unloaded.
   */
  ~kernel_launches();

  kernel_launches(kernel_launches const&)            = delete;
  kernel_launches& operator=(kernel_launches const&) = delete;

  /**
   * @brief Queues @p kernel with a 1-D grid and block; @p what names the kernel in error messages.
   *
   * @param kernel The kernel to launch, never null.
   * @param args The argument array `cuLaunchKernel` takes; see `kernel_arguments::data`.
   * @throws std::runtime_error if @p kernel has no function for the current CUDA context or the
   *         driver rejects the launch. This call then queued nothing.
   */
  void launch(std::shared_ptr<codegen::jit::CompiledKernel const> kernel,
              unsigned grid_dim_x,
              unsigned block_dim_x,
              void** args,
              char const* what);

  /**
   * @brief Reads the status words back, raises the error of a scalar subquery, and reports whether
   * Overflow Poison reached the NVRTC Sink.
   *
   * Copies the words at @p device into @p host and waits for the stream, and with it for every
   * launch so far.
   *
   * @return Whether a value carrying Overflow Poison reached the NVRTC Sink (@c status_overflow_bit
   *         of word 0). The sink raises it with `raise_overflow`, or hands the poisoned rows on as
   *         a `poison_mask`.
   * @throws invalid_input_exception when a scalar subquery produced more than one row (@c
   *         status_subquery_error_bit).
   * @throws std::runtime_error carrying the CUDA error string if the copy or the wait fails.
   */
  [[nodiscard]] bool read_status_words(std::span<std::uint32_t> host, std::uint32_t const* device);

  /**
   * @brief Lets the evaluation return without waiting for its launches.
   *
   * Hands the kernels launched so far to a process-wide list that keeps them loaded until the work
   * queued on the stream so far has completed. On an exception this object still holds every
   * kernel, so its destructor waits instead.
   *
   * @throws std::runtime_error carrying the CUDA error string if the completion of that work cannot
   *         be recorded.
   */
  void retire_after_completion();

 private:
  ::cuda::stream_ref _stream;
  std::vector<std::shared_ptr<codegen::jit::CompiledKernel const>> _kernels;
  bool _pending{false};  ///< Whether a launch was queued that no wait or hand-off has covered yet.
};

}  // namespace sirius::nvrtc
