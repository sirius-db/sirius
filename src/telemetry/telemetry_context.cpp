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

#include "telemetry/telemetry_context.hpp"

#include "log/logging.hpp"
#include "op/sirius_physical_operator.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry/nvtx_injection.hpp"

#include <unistd.h>

#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::telemetry {

namespace {

constexpr char const* ENGINE_BINDING_ENV_NAME     = "SIRIUS_TELEMETRY_ENGINE_BINDING";
constexpr std::string_view LOCAL_ENGINE_BINDING   = "local";
constexpr std::string_view GATEWAY_ENGINE_BINDING = "gateway";
constexpr char const* DEFAULT_WORKER_TAG          = "worker";

}  // namespace

engine_binding engine_binding_from_env()
{
  char const* value = std::getenv(ENGINE_BINDING_ENV_NAME);
  if (value == nullptr || value == LOCAL_ENGINE_BINDING) { return engine_binding::local; }
  if (value == GATEWAY_ENGINE_BINDING) { return engine_binding::gateway; }

  throw invalid_input_exception("{} must be one of: {}, {}; got '{}'",
                                ENGINE_BINDING_ENV_NAME,
                                LOCAL_ENGINE_BINDING,
                                GATEWAY_ENGINE_BINDING,
                                value);
}

quent::Context make_quent_context(const sirius::telemetry_config& config)
{
  detail::configure_nvtx_injection(config.enable_quent && config.enable_nvtx,
                                   config.nvtx_injection_lib);
  if (not config.enable_quent) { return quent::Context::none(); }

  const auto capture =
    config.enable_nvtx ? quent::NvtxCapture::Enabled : quent::NvtxCapture::Disabled;
  return quent::Context::ndjson(config.output_directory, capture);
}

std::shared_ptr<const telemetry_context> telemetry_context::create(
  quent::Context&& context,
  const sirius::telemetry_config& config,
  const cucascade::memory::memory_reservation_manager* manager,
  engine_binding binding)
{
  return std::shared_ptr<telemetry_context>(
    new telemetry_context(std::move(context), config, manager, binding));
}

telemetry_context::telemetry_context(quent::Context&& context,
                                     const telemetry_config& config,
                                     const cucascade::memory::memory_reservation_manager* manager,
                                     engine_binding binding)
  : engine_name_(config.engine_name),
    binding_(binding),
    context_(std::move(context)),
    worker_handle_(context_.worker_observer()->handle()),
    shared_thread_group_handle_(context_.thread_group_observer()->handle())
{
  // Per-GPU device groups plus per-thread-type buckets underneath, so the
  // viewer renders threads as an engine -> gpu-N -> thread-type tree instead
  // of a flat sibling list. Threads with no single GPU go under `shared`.
  auto gpu_device_observer   = context_.gpu_device_observer();
  auto thread_group_observer = context_.thread_group_observer();

  shared_thread_group_handle_.declaration({
    .label         = "shared-thread-group",
    .worker_id     = worker_handle_.id(),
    .gpu_device_id = std::nullopt,
  });

  // Local: this process owns the Engine, declared now. Gateway: wait for bind_engine().
  if (binding_ == engine_binding::local) { std::ignore = engine_id(); }

  std::unordered_map<int, quent::gpu_device::GpuDeviceId> device_id_to_quent_id;
  if (manager) {
    for (const auto* gpu_memory_space :
         manager->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
      int device_id          = gpu_memory_space->get_device_id();
      auto gpu_device_handle = gpu_device_observer->handle();
      gpu_device_handle.declaration({
        .label     = std::format("gpu-{}", device_id),
        .worker_id = worker_handle_.id(),
        .ordinal   = static_cast<uint32_t>(device_id),
      });

      auto manager_thread_group = thread_group_observer->handle();
      manager_thread_group.declaration({
        .label         = std::format("gpu-{}-manager-threads", device_id),
        .worker_id     = worker_handle_.id(),
        .gpu_device_id = gpu_device_handle.id(),
      });

      auto executor_thread_group = thread_group_observer->handle();
      executor_thread_group.declaration({
        .label         = std::format("gpu-{}-executor-threads", device_id),
        .worker_id     = worker_handle_.id(),
        .gpu_device_id = gpu_device_handle.id(),
      });

      device_id_to_quent_id.emplace(device_id, gpu_device_handle.id());
      gpu_group_ids_.emplace(device_id,
                             gpu_device_telemtry_handles{
                               .device           = std::move(gpu_device_handle),
                               .manager_threads  = std::move(manager_thread_group),
                               .executor_threads = std::move(executor_thread_group),
                             });
    }
  }

  memory_context_ =
    std::make_shared<memory_context>(worker_handle_.id(), context_, manager, device_id_to_quent_id);

  SIRIUS_LOG_INFO("Telemetry context initialized (engine={}, {} GPU device group(s))",
                  config.engine_name,
                  gpu_group_ids_.size());
}

const quent::query_group::QueryGroupId telemetry_context::query_group_id_for(
  const std::optional<std::string>& session_label) const
{
  if (!session_label.has_value() || session_label->empty()) { return default_query_group_id(); }
  const std::lock_guard lock(labeled_groups_mutex_);
  auto it = labeled_group_ids_.find(*session_label);
  if (it == labeled_group_ids_.end()) {
    auto session_query_group_handle = context_.query_group_observer()->handle();
    session_query_group_handle.declaration({
      .label     = std::format("{}-{}", engine_name_, *session_label),
      .engine_id = engine_id(),
    });
    it = labeled_group_ids_.emplace(*session_label, session_query_group_handle.id()).first;
  }
  return it->second;
}
const telemetry_context::gpu_device_telemtry_handles&
telemetry_context::gpu_device_telemetry_handles(int device_id) const
{
  if (const auto it = gpu_group_ids_.find(device_id); it != gpu_group_ids_.end()) {
    return it->second;
  }
  SIRIUS_LOG_WARN(
    "Telemetry: no device group declared for GPU {}; falling back to fallback GPU device group",
    device_id);
  return fallback_gpu_device_telemtry_handles();
}

telemetry_context::~telemetry_context() { memory_context_.reset(); }

const telemetry_context::gpu_device_telemtry_handles&
telemetry_context::fallback_gpu_device_telemtry_handles() const
{
  std::call_once(fallback_flag_, [this] {
    auto device = context_.gpu_device_observer()->handle();
    device.declaration({
      .label     = "gpu-fallback",
      .worker_id = worker_handle_.id(),
      // Sentinel: the fallback stands in for any undeclared ordinal.
      .ordinal = std::numeric_limits<uint32_t>::max(),
    });
    auto manager_threads = context_.thread_group_observer()->handle();
    manager_threads.declaration({.label         = "gpu-fallback-manager-threads",
                                 .worker_id     = worker_handle_.id(),
                                 .gpu_device_id = device.id()});
    auto executor_threads = context_.thread_group_observer()->handle();
    executor_threads.declaration({.label         = "gpu-fallback-executor-threads",
                                  .worker_id     = worker_handle_.id(),
                                  .gpu_device_id = device.id()});
    fallback_gpu_device_handles_.emplace(gpu_device_telemtry_handles{
      .device           = std::move(device),
      .manager_threads  = std::move(manager_threads),
      .executor_threads = std::move(executor_threads),
    });
  });
  assert(fallback_gpu_device_handles_.has_value());
  return *fallback_gpu_device_handles_;
}

const quent::engine::EngineId telemetry_context::engine_id() const
{
  std::call_once(engine_flag_, [this] {
    // no engine has been bound yet (no bind_engine call from gateway):
    // declare a local engine
    auto engine_handle = context_.engine_observer()->handle();
    engine_handle.init({.label = engine_name_});
    auto engine_id = engine_handle.id();
    worker_handle_.init({
      .parent_engine_id = engine_id,
      .process_id       = std::format("{}", getpid()),
      .tag              = DEFAULT_WORKER_TAG,
    });

    if (this->binding_ == engine_binding::gateway) {
      SIRIUS_LOG_WARN(
        "This worker was supposed to be bound to a gateway, a but query arrived before that "
        "binding happened. Declaring and using a local engine now (id={:016x}{:016x}). Subsequent "
        "bind calls will be ignored.",
        engine_id.raw().high_bits,
        engine_id.raw().low_bits);
    }

    engine_info_.emplace(std::move(engine_handle));
  });

  assert(engine_info_.has_value());
  if (auto const* id = std::get_if<quent::engine::EngineId>(&(*engine_info_))) { return *id; }
  return std::get<quent::Handle<quent::Engine>>(*engine_info_).id();
}

const quent::query_group::QueryGroupId telemetry_context::default_query_group_id() const
{
  std::call_once(default_query_group_flag_, [this] {
    const quent::engine::EngineId engine_id = this->engine_id();
    auto default_query_group_handle         = context_.query_group_observer()->handle();
    default_query_group_handle.declaration({
      .label     = std::format("default-session-{}", getpid()),
      .engine_id = engine_id,
    });
    default_query_group_handle_.emplace(std::move(default_query_group_handle));
  });

  assert(default_query_group_handle_.has_value());
  return default_query_group_handle_->id();
}

void telemetry_context::bind_engine(quent::engine::EngineId gateway_engine_id,
                                    std::string const& worker_tag) const
{
  // Local binding: this process owns its Engine; a gateway may not take it over.
  if (binding_ == engine_binding::local) {
    throw invalid_input_exception("{} is {}: this process owns its telemetry Engine",
                                  ENGINE_BINDING_ENV_NAME,
                                  LOCAL_ENGINE_BINDING);
  }

  std::call_once(engine_flag_, [gateway_engine_id, &worker_tag, this] {
    worker_handle_.init({
      .parent_engine_id = gateway_engine_id,
      .process_id       = std::format("{}", getpid()),
      .tag              = worker_tag.empty() ? std::string(DEFAULT_WORKER_TAG) : worker_tag,
    });
    engine_info_.emplace(gateway_engine_id);
  });
  if (engine_id() != gateway_engine_id) {
    auto engine_id = this->engine_id().raw();
    SIRIUS_LOG_WARN(
      "An engine(id={:016x}{:016x}) has already been bound to this worker, skipping rebinding.",
      engine_id.high_bits,
      engine_id.low_bits);
  }
}

void emit_plan_telemetry(const quent::Context& context,
                         const std::vector<std::shared_ptr<pipeline::sirius_pipeline>>& pipelines,
                         const quent::Uuid plan_id,
                         const query_telemetry_info telemetry_info)
{
  auto operator_observer                 = context.operator_observer();
  auto port_observer                     = context.port_observer();
  quent::Handle<quent::Plan> plan_handle = context.plan_observer()->handle();

  // Collect edges while iterating
  std::vector<quent::records::Edge> edges;

  for (const auto& pipeline : pipelines) {
    const auto pipeline_uuid         = pipeline->pipeline_uuid();
    const auto operators             = pipeline->get_operators();
    const std::string operator_chain = [&operators]() {
      std::string chain{};
      for (const auto& name : operators | std::views::transform([](const auto& op) {
                                return std::format(
                                  "{}({})", op.get().get_name(), op.get().get_operator_id());
                              })) {
        if (chain.empty()) {
          chain = name;
          continue;
        }
        chain = std::format("{} -> {}", chain, name);
      }
      return chain;
    }();

    quent::DynamicAttributes custom_attributes;
    for (const auto& op : operators) {
      if (auto attributes = op.get().telemetry_attributes()) {
        custom_attributes.add(
          std::format("{}({})", op.get().get_name(), op.get().get_operator_id()),
          std::move(*attributes));
      }
    }

    quent::Handle<quent::Operator> operator_handle =
      operator_observer->handle(quent::operator_::OperatorId{pipeline_uuid});
    operator_handle.declaration({
      .plan_id           = plan_handle.id(),
      .label             = operator_chain,
      .type_name         = std::format("Pipeline Id {}", pipeline->get_pipeline_id()),
      .custom_attributes = std::move(custom_attributes),
    });

    // Receiver ports on pipeline source operators.
    if (auto source = pipeline->get_source()) {
      for (std::string_view port_id : source->get_port_ids()) {
        if (const op::sirius_physical_operator::port* port = source->get_port(port_id)) {
          quent::Handle<quent::Port> port_handle =
            port_observer->handle(quent::port::PortId{port->source_port_uuid});
          port_handle.declaration({
            .operator_id = operator_handle.id(),
            .label       = std::format("{}_receiver", port_id),
          });
        }
      }
    }

    // Sender ports on pipeline sink(last) operators.
    for (const auto& [next_operator, next_operator_port_name, pseudo_sink_port_uuid] :
         pipeline->get_next_ports_after_sink()) {
      // Declare the pseudo-sink port
      quent::Handle<quent::Port> pseudo_sink_port_handle =
        port_observer->handle(quent::port::PortId{pseudo_sink_port_uuid});
      pseudo_sink_port_handle.declaration({
        .operator_id = operator_handle.id(),
        .label       = std::format("{}_sender", next_operator_port_name),
      });

      // Find the target port on the downstream operator
      if (const op::sirius_physical_operator::port* target_port =
            next_operator->get_port(next_operator_port_name)) {
        edges.push_back(quent::records::Edge{
          .source = pseudo_sink_port_handle.id(),
          .target = quent::port::PortId(target_port->source_port_uuid),
        });
      }
    }
  }

  plan_handle.declaration({
    .worker_query_id = telemetry_info.worker_query_id,
    .label           = "pipeline_plan",
    .edges           = std::move(edges),
  });
}

}  // namespace sirius::telemetry
