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

#include "catch.hpp"
#include "cuda/gpu_completion.hpp"
#include "log/logging.hpp"
#include "sirius_context.hpp"
#include "utils/cuda_status_fault.hpp"

#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <absl/cleanup/cleanup.h>

#include <array>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
struct output_observation {
  bool destroyed                        = false;
  bool unsafe_completion                = false;
  cudaError_t destruction_stream_status = cudaErrorUnknown;
  cudaStream_t stream{};
  std::string runtime_failure;
};

struct owned_gpu_output {
  std::shared_ptr<output_observation> observation;
  sirius::exec::query_lifecycle_registry& lifecycle;
  rmm::device_buffer buffer;

  owned_gpu_output(cucascade::memory::memory_space& space,
                   std::shared_ptr<output_observation> observation,
                   sirius::exec::query_lifecycle_registry& lifecycle)
    : observation(std::move(observation)),
      lifecycle(lifecycle),
      buffer(4096, space.acquire_stream(), space.get_default_allocator())
  {
    this->observation->stream = buffer.stream().get();
    REQUIRE(cudaMemsetAsync(buffer.data(), 42, buffer.size(), buffer.stream().get()) ==
            cudaSuccess);
  }
  ~owned_gpu_output()
  {
    observation->destruction_stream_status = cudaStreamQuery(buffer.stream().get());
    observation->unsafe_completion         = lifecycle.unsafe_completion();
    observation->runtime_failure           = lifecycle.runtime_failure_message();
    observation->destroyed                 = true;
  }
};

class shutdown_error_sink : public sirius::log::sink {
 public:
  void set_level(sirius::log::level) override {}
  bool should_log(sirius::log::level level) const override
  {
    return level == sirius::log::level::error;
  }
  void log(sirius::log::level, const std::source_location&, std::string_view message) override
  {
    if (message.find("GPU shutdown completion unconfirmed") != std::string_view::npos)
      messages.emplace_back(message);
  }
  bool flush() override { return true; }
  std::vector<std::string> messages;
};
}  // namespace

TEST_CASE("shutdown reports a failed device switch instead of crediting the previous device",
          "[unsafe_completion][isolated_context][cuda_status_fault][multi_gpu]")
{
  // The switch to the second GPU fails, or the final switch back to the caller's GPU fails.
  bool const restore_fails   = GENERATE(false, true);
  auto const previous_pinned = cudf::get_pinned_memory_resource();
  auto previous_sink         = sirius::log::get_sink();
  absl::Cleanup restore_sink = [&] { sirius::log::set_sink(previous_sink); };
  auto sink                  = std::make_shared<shutdown_error_sink>();
  sirius::log::set_sink(sink);

  auto context = std::make_unique<duckdb::SiriusContext>();
  context->initialize(
    sirius::parsed_sirius_config::from_file(std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" /
                                            "cpp" / "integration" / "integration-2gpu.yaml"));
  auto& manager   = context->get_memory_manager();
  auto& lifecycle = context->get_query_lifecycle_registry();
  auto spaces     = manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE(spaces.size() == 2);
  int const first  = spaces.front()->get_device_id();
  int const second = spaces.back()->get_device_id();
  REQUIRE(first != second);
  std::array<std::shared_ptr<output_observation>, 2> outputs;
  for (int index = 0; index < 2; ++index) {
    int const device = spaces[index]->get_device_id();
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    auto* space = manager.get_memory_space(cucascade::memory::Tier::GPU, device);
    REQUIRE(space);
    auto id = sirius::make_query_id(index + 1);
    lifecycle.open_query(id);
    outputs[index] = std::make_shared<output_observation>();
    lifecycle.retain_resources(
      id, std::make_shared<owned_gpu_output>(*space, outputs[index], lifecycle));
    // A failed selection leaves no shutdown wait on the second GPU, so its asynchronous memset
    // could still be pending when the output is destroyed. Join it here: the device sequence
    // below still shows whether a wait was credited to the wrong GPU.
    if (!restore_fails && index == 1) {
      REQUIRE(cudaStreamSynchronize(outputs[index]->stream) == cudaSuccess);
    }
  }

  // The injected restore failure can leave the second GPU current even when we entered
  // on the first. A conditional device guard would skip restoration in that case.
  int caller_device = -1;
  REQUIRE(cudaGetDevice(&caller_device) == cudaSuccess);
  absl::Cleanup restore_device = [caller_device] { (void)cudaSetDevice(caller_device); };
  REQUIRE(cudaSetDevice(first) == cudaSuccess);
  constexpr auto injected = cudaErrorDevicesUnavailable;
  std::optional<sirius::test::scoped_cuda_status_fault> fault;
  std::vector<int> waited_devices;
  sirius::gpu_completion_test_hooks hooks;
  hooks.fail = [&](auto point) {
    CHECK(point == sirius::gpu_completion_point::shutdown);
    int device = -1;
    CHECK(cudaGetDevice(&device) == cudaSuccess);
    waited_devices.push_back(device);
    // Arm after a real wait so the fault reaches the next shutdown switch, not unrelated setup.
    if (waited_devices.size() == (restore_fails ? 2u : 1u))
      fault.emplace(sirius::test::scoped_cuda_status_fault::select_device, injected);
    return false;
  };
  context.reset();
  REQUIRE(fault.has_value());
  CHECK(fault->consumed());
  int const failed_device = restore_fails ? first : second;
  // A failed switch leaves the previous GPU current; no wait there is credited to the target.
  CHECK(waited_devices ==
        (restore_fails ? std::vector<int>{first, second} : std::vector<int>{first, first}));
  for (auto const& output : outputs) {
    CHECK(output->destroyed);
    CHECK(output->unsafe_completion);
    CHECK(output->runtime_failure.starts_with(cudaGetErrorName(injected)));
    CHECK(output->destruction_stream_status == cudaSuccess);
  }
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
  REQUIRE(sink->messages.size() == 1);
  CHECK(sink->messages.front().find(std::format("{} on device {} failed: {}",
                                                restore_fails ? "restore" : "select",
                                                failed_device,
                                                cudaGetErrorName(injected))) != std::string::npos);
#endif
  CHECK(cudf::get_pinned_memory_resource() == previous_pinned);
}
