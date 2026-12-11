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

/// Scheduler annotations for the trace-driven what-if simulator (tools/sim_whatif).
///
/// Every annotation is an NVTX event in the Sirius domain whose message is one of the fixed
/// strings below, with the numeric arguments carried in the NVTX payload and category, so the
/// hot paths format no strings. An nsys export stores the payload in NVTX_EVENTS.uint64Value and
/// the category in NVTX_EVENTS.category:
///
///   message              payload           category        kind
///   sim.ready            task id           pipeline id     mark
///   sim.task <ops>       task id           pipeline id     range
///   sim.stream_acquire   cudaStream_t      task id         mark (low 32 bits of the task id)
///   sim.stream_release   cudaStream_t      task id         mark
///   sim.alloc            bytes             device id       mark (trace_memory_resource.hpp)
///   sim.free             bytes             device id       mark (trace_memory_resource.hpp)
///
/// Without an attached NVTX tool each annotation is a predicted branch. Build with
/// -DSIRIUS_SIM_TRACE=0 to compile them out entirely.

#ifndef SIRIUS_SIM_TRACE
#define SIRIUS_SIM_TRACE 1
#endif

#if SIRIUS_SIM_TRACE

#include "telemetry/nvtx.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace sirius::telemetry::sim {

struct ready_message {
  static constexpr char const* message{"sim.ready"};
};
struct stream_acquire_message {
  static constexpr char const* message{"sim.stream_acquire"};
};
struct stream_release_message {
  static constexpr char const* message{"sim.stream_release"};
};
struct alloc_message {
  static constexpr char const* message{"sim.alloc"};
};
struct free_message {
  static constexpr char const* message{"sim.free"};
};

template <typename Message>
inline void mark(std::uint64_t payload, std::uint32_t category) noexcept
{
  nvtx3::mark_in<nvtx_domain>(
    nvtx3::event_attributes{nvtx3::registered_string_in<nvtx_domain>::get<Message>(),
                            nvtx3::payload{payload},
                            nvtx3::category{category}});
}

/// Accepts a cudaStream_t, anything exposing value() (rmm::cuda_stream_view) or get()
/// (cuda::stream_ref), or an integral stream number.
template <typename Stream>
[[nodiscard]] inline std::uint64_t stream_bits(Stream const& stream) noexcept
{
  if constexpr (std::is_pointer_v<Stream>) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stream));
  } else if constexpr (requires { stream.value(); }) {
    return stream_bits(stream.value());
  } else if constexpr (requires { stream.get(); }) {
    return stream_bits(stream.get());
  } else {
    return static_cast<std::uint64_t>(stream);
  }
}

/// Range covering one task's execution on its worker thread.
class task_exec_scope {
 public:
  task_exec_scope(std::uint64_t task_id, std::uint64_t pipeline_id, std::string_view operators)
    : _label{std::string{"sim.task "}.append(operators)},
      _range{nvtx3::event_attributes{nvtx3::message{_label.c_str()},
                                     nvtx3::payload{task_id},
                                     nvtx3::category{static_cast<std::uint32_t>(pipeline_id)}}}
  {
  }

  task_exec_scope(task_exec_scope const&)            = delete;
  task_exec_scope& operator=(task_exec_scope const&) = delete;

 private:
  std::string _label;
  nvtx_scoped_range _range;
};

/// Emits sim.stream_release when the enclosing scope ends.
class stream_release_on_exit {
 public:
  stream_release_on_exit(std::uint64_t stream, std::uint64_t task_id) noexcept
    : _stream{stream}, _task_id{task_id}
  {
  }
  ~stream_release_on_exit()
  {
    mark<stream_release_message>(_stream, static_cast<std::uint32_t>(_task_id));
  }

  stream_release_on_exit(stream_release_on_exit const&)            = delete;
  stream_release_on_exit& operator=(stream_release_on_exit const&) = delete;

 private:
  std::uint64_t _stream;
  std::uint64_t _task_id;
};

}  // namespace sirius::telemetry::sim

#define SIM_TRACE_CONCAT_INNER(a, b) a##b
#define SIM_TRACE_CONCAT(a, b)       SIM_TRACE_CONCAT_INNER(a, b)

#define SIM_MARK_TASK_READY(task_id, pipeline_id)                          \
  ::sirius::telemetry::sim::mark<::sirius::telemetry::sim::ready_message>( \
    static_cast<std::uint64_t>(task_id), static_cast<std::uint32_t>(pipeline_id))

#define SIM_SCOPE_TASK_EXEC(task_id, pipeline_id, operator_name)                                  \
  ::sirius::telemetry::sim::task_exec_scope SIM_TRACE_CONCAT(sim_task_exec_, __LINE__)            \
  {                                                                                               \
    static_cast<std::uint64_t>(task_id), static_cast<std::uint64_t>(pipeline_id), (operator_name) \
  }

#define SIM_MARK_STREAM_ACQUIRE(stream_id) SIM_MARK_STREAM_ACQUIRE_FOR(stream_id, 0)

#define SIM_MARK_STREAM_ACQUIRE_FOR(stream_id, task_id)                             \
  ::sirius::telemetry::sim::mark<::sirius::telemetry::sim::stream_acquire_message>( \
    ::sirius::telemetry::sim::stream_bits(stream_id), static_cast<std::uint32_t>(task_id))

#define SIM_MARK_STREAM_RELEASE(stream_id) SIM_MARK_STREAM_RELEASE_FOR(stream_id, 0)

#define SIM_MARK_STREAM_RELEASE_FOR(stream_id, task_id)                             \
  ::sirius::telemetry::sim::mark<::sirius::telemetry::sim::stream_release_message>( \
    ::sirius::telemetry::sim::stream_bits(stream_id), static_cast<std::uint32_t>(task_id))

#define SIM_MARK_STREAM_RELEASE_AT_SCOPE_EXIT(stream_id, task_id)                                  \
  ::sirius::telemetry::sim::stream_release_on_exit SIM_TRACE_CONCAT(sim_stream_release_, __LINE__) \
  {                                                                                                \
    ::sirius::telemetry::sim::stream_bits(stream_id), static_cast<std::uint64_t>(task_id)          \
  }

#else

#define SIM_MARK_TASK_READY(task_id, pipeline_id)                 ((void)0)
#define SIM_SCOPE_TASK_EXEC(task_id, pipeline_id, operator_name)  ((void)0)
#define SIM_MARK_STREAM_ACQUIRE(stream_id)                        ((void)0)
#define SIM_MARK_STREAM_ACQUIRE_FOR(stream_id, task_id)           ((void)0)
#define SIM_MARK_STREAM_RELEASE(stream_id)                        ((void)0)
#define SIM_MARK_STREAM_RELEASE_FOR(stream_id, task_id)           ((void)0)
#define SIM_MARK_STREAM_RELEASE_AT_SCOPE_EXIT(stream_id, task_id) ((void)0)

#endif
