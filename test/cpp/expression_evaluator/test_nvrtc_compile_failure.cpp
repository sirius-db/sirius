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
 * @file test_nvrtc_compile_failure.cpp
 * @brief What an `NVRTC_JIT` kernel that fails to compile reports: an exception that names the
 *        kernel and quotes a bounded part of NVRTC's diagnostics, never the kernel source, and a
 *        count of the failure in `codegen::jit::CompileStats`.
 */

#include "codegen/jit/nvrtc_compiler.hpp"

#include <catch.hpp>
#include <expression_evaluator/nvrtc/device_runtime.hpp>
#include <expression_evaluator/nvrtc/sink_launch.hpp>
#include <sirius/exception.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

using sirius::nvrtc::compile_failure_message;
using sirius::nvrtc::max_compile_diagnostic_bytes;

namespace {

constexpr std::string_view debug_log_hint =
  "Kernel source: logged at debug level; set SIRIUS_NVRTC_DUMP_DIR to write it to a file";

}  // namespace

TEST_CASE("compile_failure_message - names the kernel, the error and where the source is",
          "[nvrtc_jit][compile_failure_message]")
{
  SECTION("with a dump file")
  {
    CHECK(compile_failure_message("sirius_nvrtc_filter_kernel",
                                  "nvrtcCompileProgram failed: NVRTC_ERROR_COMPILATION",
                                  "codegen_jit.cu(1802): error: identifier \"v_9\" is undefined\n",
                                  "/dump/12_sirius_nvrtc_filter_kernel.cu") ==
          "[nvrtc] kernel 'sirius_nvrtc_filter_kernel' failed to compile: nvrtcCompileProgram "
          "failed: NVRTC_ERROR_COMPILATION\n"
          "codegen_jit.cu(1802): error: identifier \"v_9\" is undefined\n"
          "Kernel source: /dump/12_sirius_nvrtc_filter_kernel.cu");
  }

  SECTION("without one it points at the debug log")
  {
    // Diagnostics that do not end a line still leave the source hint on a line of its own.
    CHECK(compile_failure_message("entry", "error", "one diagnostic", std::nullopt) ==
          "[nvrtc] kernel 'entry' failed to compile: error\none diagnostic\n" +
            std::string{debug_log_hint});
  }

  SECTION("without diagnostics")
  {
    CHECK(compile_failure_message("entry", "nvrtc produced empty cubin", "", std::nullopt) ==
          "[nvrtc] kernel 'entry' failed to compile: nvrtc produced empty cubin\n" +
            std::string{debug_log_hint});
  }
}

TEST_CASE("compile_failure_message - quotes at most a bounded part of the diagnostics",
          "[nvrtc_jit][compile_failure_message]")
{
  std::string const line = "codegen_jit.cu(7): error: something is wrong here\n";

  SECTION("diagnostics of exactly the bound are quoted whole")
  {
    std::string diagnostics;
    while (diagnostics.size() + line.size() <= max_compile_diagnostic_bytes) {
      diagnostics += line;
    }
    diagnostics.append(max_compile_diagnostic_bytes - diagnostics.size(), 'x');
    auto const message = compile_failure_message("entry", "error", diagnostics, std::nullopt);
    CHECK(message.find(diagnostics) != std::string::npos);
    CHECK(message.find("more bytes of diagnostics") == std::string::npos);
  }

  SECTION("longer diagnostics are cut after the last whole line that fits")
  {
    std::string diagnostics;
    for (int i = 0; i < 200; ++i) {
      diagnostics += line;
    }
    auto const whole_lines = max_compile_diagnostic_bytes / line.size();
    auto const quoted      = diagnostics.substr(0, whole_lines * line.size());
    auto const message     = compile_failure_message("entry", "error", diagnostics, std::nullopt);
    CHECK(message == "[nvrtc] kernel 'entry' failed to compile: error\n" + quoted + "... (" +
                       std::to_string(diagnostics.size() - quoted.size()) +
                       " more bytes of diagnostics)\n" + std::string{debug_log_hint});
  }

  SECTION("a first line longer than the bound is cut at the bound")
  {
    std::string const diagnostics(3 * max_compile_diagnostic_bytes, 'e');
    auto const message = compile_failure_message("entry", "error", diagnostics, std::nullopt);
    CHECK(message == "[nvrtc] kernel 'entry' failed to compile: error\n" +
                       std::string(max_compile_diagnostic_bytes, 'e') + "\n... (" +
                       std::to_string(2 * max_compile_diagnostic_bytes) +
                       " more bytes of diagnostics)\n" + std::string{debug_log_hint});
  }
}

TEST_CASE("nvrtc_jit - a kernel NVRTC rejects raises a bounded error without the kernel source",
          "[nvrtc_jit][compile_failure]")
{
  constexpr std::string_view entry = "sirius_nvrtc_bad_kernel";
  auto const failed_before         = codegen::jit::compile_stats().failed_compiles;

  std::string message;
  try {
    (void)sirius::nvrtc::compile_sink_kernel(
      entry, "this is not CUDA\n", /*fuse_multiply_add=*/false);
    FAIL("NVRTC compiled a body that is not CUDA");
  } catch (sirius::internal_exception const& error) {
    message = error.what();
  }
  CAPTURE(message);

  CHECK(message.starts_with("[nvrtc] kernel 'sirius_nvrtc_bad_kernel' failed to compile: "));
  // An NVRTC diagnostic line: `<program>(<line>): error: ...`.
  CHECK(message.find("): error: ") != std::string::npos);
  CHECK(message.find("Kernel source: ") != std::string::npos);
  CHECK(message.size() <= max_compile_diagnostic_bytes + 512);
  // Nothing of the device runtime the kernel is compiled behind, which is most of the source.
  // NVRTC's diagnostics do quote the line they complain about.
  CHECK(message.find("struct reg_val") == std::string::npos);
  CHECK(message.size() < sirius::nvrtc::nvrtc_device_runtime_source().size() / 8);

  CHECK(codegen::jit::compile_stats().failed_compiles == failed_before + 1);
}
