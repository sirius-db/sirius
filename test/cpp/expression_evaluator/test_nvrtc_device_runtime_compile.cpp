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
 * @file
 * @brief Compiles the embedded NVRTC device runtime with NVRTC, as the generated kernels are.
 *
 * `device_runtime_check.cu` compiles the same headers with nvcc, which takes other preprocessor
 * branches, other options and every optional fragment at once. NVRTC compiles without a CUDA
 * driver, so this test needs no GPU.
 */

#include <catch.hpp>
#include <expression_evaluator/nvrtc/device_runtime.hpp>
#include <jit/compilation_request.hpp>
#include <nvrtc.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace {

using sirius::nvrtc::optional_fragment;

// The optional fragments device_runtime.cuh includes, listed by the build.
constexpr auto all_optional_fragments = [] {
  using enum optional_fragment;
  return std::array{SIRIUS_NVRTC_OPTIONAL_FRAGMENTS};
}();

// T4, the oldest GPU the tests run on.
constexpr int arch_cc = 75;

// Compiles @p source with the options of a generated kernel; returns NVRTC's log on failure.
std::optional<std::string> compile(std::string const& source, bool fuse_multiply_add)
{
  codegen::jit::detail::CompilationRequest const request(
    source,
    {.arch_cc = arch_cc, .embedded_headers = false, .fuse_multiply_add = fuse_multiply_add});
  nvrtcProgram program = nullptr;
  REQUIRE(nvrtcCreateProgram(&program, source.c_str(), request.program_name, 0, nullptr, nullptr) ==
          NVRTC_SUCCESS);
  auto const result =
    nvrtcCompileProgram(program, static_cast<int>(request.options.size()), request.options.data());
  std::optional<std::string> failure;
  if (result != NVRTC_SUCCESS) {
    std::size_t log_size = 0;
    REQUIRE(nvrtcGetProgramLogSize(program, &log_size) == NVRTC_SUCCESS);
    std::string log(log_size, '\0');
    REQUIRE(nvrtcGetProgramLog(program, log.data()) == NVRTC_SUCCESS);
    failure = std::string(nvrtcGetErrorString(result)) + "\n" + log;
  }
  REQUIRE(nvrtcDestroyProgram(&program) == NVRTC_SUCCESS);
  return failure;
}

// The device runtime, then @p fragments, then a kernel, in the order a sink pastes them.
std::string kernel_source(std::initializer_list<optional_fragment> fragments)
{
  std::string source(sirius::nvrtc::nvrtc_device_runtime_source());
  for (auto const fragment : fragments) {
    auto const text = sirius::nvrtc::nvrtc_optional_fragment_source(fragment);
    REQUIRE_FALSE(text.empty());
    source += text;
  }
  source += "extern \"C\" __global__ void device_runtime_compile_test() {}\n";
  return source;
}

}  // namespace

TEST_CASE("NVRTC compiles the device runtime with the generated kernels' options",
          "[nvrtc_device_runtime]")
{
  auto const fuse_multiply_add = GENERATE(true, false);
  CAPTURE(fuse_multiply_add);
  auto const failure = compile(kernel_source({}), fuse_multiply_add);
  INFO(failure.value_or(""));
  CHECK_FALSE(failure.has_value());
}

TEST_CASE("NVRTC compiles each optional device runtime fragment by itself",
          "[nvrtc_device_runtime]")
{
  auto const fragment = GENERATE(from_range(all_optional_fragments));
  CAPTURE(static_cast<int>(fragment));
  auto const failure = compile(kernel_source({fragment}), true);
  INFO(failure.value_or(""));
  CHECK_FALSE(failure.has_value());
}
