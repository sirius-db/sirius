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

#include "codegen/jit/kernel_cache.hpp"
#include "codegen/util/cuda_check.hpp"
#include "log/logging.hpp"
#include "util/host_observation.hpp"

#include <cuda_runtime_api.h>

#include <expression_evaluator/nvrtc/device_runtime.hpp>
#include <expression_evaluator/nvrtc/device_runtime/abi_constants.cuh>
#include <expression_evaluator/nvrtc/sink_launch.hpp>
#include <sirius/exception.hpp>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::nvrtc {

namespace {

int cached_arch_cc_for_current_device()
{
  int device = 0;
  simpatico::throw_if_cuda_error(cudaGetDevice(&device), "cudaGetDevice(arch_cc)");
  static std::mutex mutex;
  static std::unordered_map<int, int> arch_by_device;
  std::lock_guard<std::mutex> const lock(mutex);
  auto const it = arch_by_device.find(device);
  if (it != arch_by_device.end()) { return it->second; }
  int const arch = codegen::jit::arch_cc_for_current_device();
  arch_by_device.emplace(device, arch);
  return arch;
}

/**
 * @brief Debug aid: when `SIRIUS_NVRTC_DUMP_DIR` names a directory, every generated kernel source
 *        is written there as `<seq>_<entry>.cu` so it can be inspected or compiled offline (e.g.
 *        with @c nvcc --resource-usage).
 *
 * @note Resolved once per process; unset disables the dump.
 *
 * @return The path of the file written, or nullopt when the dump is disabled or the write failed.
 */
std::optional<std::string> maybe_dump_kernel_source(std::string_view entry,
                                                    std::string const& source)
{
  static std::string const dir = []() -> std::string {
    char const* env = std::getenv("SIRIUS_NVRTC_DUMP_DIR");
    return (env != nullptr && *env != '\0') ? std::string(env) : std::string{};
  }();
  if (dir.empty()) { return std::nullopt; }
  static std::atomic<unsigned> seq{0};
  auto path = std::format("{}/{}_{}.cu", dir, seq.fetch_add(1), entry);
  std::ofstream out(path, std::ios::binary);
  out << source;
  out.close();
  if (!out) { return std::nullopt; }
  return path;
}

/**
 * @brief Caches compiled sink kernels by entry name, kernel body, and compile options.
 *
 * The first lookup or insertion that sees a newer KernelCache generation clears the table. Requests
 * from older generations cannot read or insert entries.
 */
class compiled_sink_table {
 public:
  std::shared_ptr<codegen::jit::CompiledKernel const> find(
    std::string_view entry,
    std::string const& body,
    codegen::jit::CompileOptions const& options,
    std::uint64_t generation)
  {
    std::lock_guard<std::mutex> const lock(_mutex);
    if (!adopt_generation(generation)) { return nullptr; }
    auto const it = _entries.find(key(entry, body, options));
    return it == _entries.end() ? nullptr : it->second;
  }

  void insert(std::string_view entry,
              std::string const& body,
              codegen::jit::CompileOptions const& options,
              std::uint64_t generation,
              std::shared_ptr<codegen::jit::CompiledKernel const> kernel)
  {
    std::lock_guard<std::mutex> const lock(_mutex);
    if (!adopt_generation(generation)) { return; }
    _entries.emplace(key(entry, body, options), std::move(kernel));
  }

 private:
  bool adopt_generation(std::uint64_t generation)
  {
    if (generation < _generation) { return false; }
    if (generation > _generation) {
      _entries.clear();
      _generation = generation;
    }
    return true;
  }

  /**
   * @brief Creates a key for the compiled sink table based on the entry, body, and compile options.
   *
   * Every compile option takes part, as it does in the request identity of @c KernelCache, so the
   * table never answers with a kernel built another way. The binding names every member of
   * @c CompileOptions, so an option added there does not compile here until it joins the key.
   */
  static std::string key(std::string_view entry,
                         std::string const& body,
                         codegen::jit::CompileOptions const& options)
  {
    auto const& [arch_cc, embedded_headers, fuse_multiply_add] = options;
    std::string k = std::format("{}{:d}{:d}", arch_cc, embedded_headers, fuse_multiply_add);
    k.reserve(k.size() + entry.size() + 2 + body.size());
    k.push_back('\0');
    k.append(entry).push_back('\0');
    return k.append(body);
  }

  std::mutex _mutex;
  std::uint64_t _generation{0};
  std::unordered_map<std::string, std::shared_ptr<codegen::jit::CompiledKernel const>> _entries;
};

compiled_sink_table& sink_table()
{
  static compiled_sink_table table;
  return table;
}

using kernel_handle = std::shared_ptr<codegen::jit::CompiledKernel const>;

/**
 * @brief Keeps kernel handles alive while their launches are in flight.
 *
 * `retain` releases handles whose completion events have fired, then records an event on the
 * supplied stream and holds the caller's handles until it fires. Events are reused only on the
 * device where they were created.
 */
class kernel_retire_list {
 public:
  ~kernel_retire_list()
  {
    for (auto& held : _slots) {
      (void)cudaEventDestroy(held.completed);
    }
  }

  /**
   * @brief Holds @p kernels until the work queued on @p stream so far has completed.
   *
   * Takes the handles out of @p kernels, leaving it empty. Every step that can fail comes before
   * that: on an exception @p kernels is untouched.
   */
  void retain(std::vector<kernel_handle>& kernels, ::cuda::stream_ref stream)
  {
    // An event may only be recorded on streams of the device it was created on, so a slot is
    // reused only on its device; the calling thread's device is the stream's device.
    int device = 0;
    simpatico::throw_if_cuda_error(cudaGetDevice(&device), "cudaGetDevice(kernel retire)");
    // Released after the lock: giving up the last handle of a kernel unloads its library, a call
    // the driver holds back until the work queued on the device's other streams has completed.
    std::vector<kernel_handle> completed;
    std::lock_guard<std::mutex> const lock(_mutex);
    slot* reusable = nullptr;
    for (auto& held : _slots) {
      if (!held.kernels.empty() && cudaEventQuery(held.completed) == cudaSuccess) {
        completed.insert(completed.end(),
                         std::make_move_iterator(held.kernels.begin()),
                         std::make_move_iterator(held.kernels.end()));
        held.kernels.clear();
      }
      if (held.kernels.empty() && held.device == device) { reusable = &held; }
    }
    if (reusable == nullptr) {
      reusable = &_slots.emplace_back(slot{nullptr, device, {}});
      if (auto const rc = cudaEventCreateWithFlags(&reusable->completed, cudaEventDisableTiming);
          rc != cudaSuccess) {
        _slots.pop_back();
        simpatico::throw_if_cuda_error(rc, "cudaEventCreate(kernel retire)");
      }
    }
    simpatico::throw_if_cuda_error(cudaEventRecord(reusable->completed, stream.get()),
                                   "cudaEventRecord(kernel retire)");
    reusable->kernels.swap(kernels);
  }

 private:
  /** @brief An event and the handles held until it fires; free for reuse while it holds none. */
  struct slot {
    cudaEvent_t completed;
    int device;
    std::vector<kernel_handle> kernels;
  };
  std::mutex _mutex;
  std::vector<slot> _slots;
};

kernel_retire_list& retire_list()
{
  static kernel_retire_list list;
  return list;
}

}  // namespace

void emit_kernel_head(std::string& out,
                      std::string_view entry,
                      kernel_abi const& abi,
                      std::span<optional_fragment const> fragments)
{
  for (auto const fragment : fragments) {
    out += nvrtc_optional_fragment_source(fragment);
  }
  out += std::format("extern \"C\" __global__ void {}", entry);
  abi.emit_parameter_list(out);
  out += "{\n";
  abi.emit_kernel_prelude(out);
}

void emit_status_flag_or(std::string& out,
                         std::string_view flag_var,
                         std::string_view status_array,
                         std::string_view status_bit)
{
  out += std::format(
    "  if (__ballot_sync(0xFFFFFFFFu, {0}) != 0u && lane == 0) {{\n"
    "    atomicOr(&{1}[0], {2});\n"
    "  }}\n",
    flag_var,
    status_array,
    status_bit);
}

std::string compile_failure_message(std::string_view entry,
                                    std::string_view error,
                                    std::string_view diagnostics,
                                    std::optional<std::string_view> dump_path)
{
  auto quoted = diagnostics;
  if (quoted.size() > max_compile_diagnostic_bytes) {
    quoted = quoted.substr(0, max_compile_diagnostic_bytes);
    // Keep whole lines; a first line longer than the bound is cut where the bound falls.
    if (auto const line_end = quoted.rfind('\n'); line_end != std::string_view::npos) {
      quoted = quoted.substr(0, line_end + 1);
    }
  }
  auto message = std::format("[nvrtc] kernel '{}' failed to compile: {}\n{}", entry, error, quoted);
  if (!message.ends_with('\n')) { message.push_back('\n'); }
  if (quoted.size() < diagnostics.size()) {
    message +=
      std::format("... ({} more bytes of diagnostics)\n", diagnostics.size() - quoted.size());
  }
  message += "Kernel source: ";
  if (dump_path) {
    message += *dump_path;
  } else {
    message += "logged at debug level; set SIRIUS_NVRTC_DUMP_DIR to write it to a file";
  }
  return message;
}

std::shared_ptr<codegen::jit::CompiledKernel const> compile_sink_kernel(
  std::string_view entry, std::string const& kernel_body, bool fuse_multiply_add)
{
  codegen::jit::CompileOptions const opts{.arch_cc           = cached_arch_cc_for_current_device(),
                                          .embedded_headers  = false,
                                          .fuse_multiply_add = fuse_multiply_add};
  auto const generation = codegen::jit::KernelCache::instance().generation();
  if (auto found = sink_table().find(entry, kernel_body, opts, generation)) { return found; }

  auto const runtime = nvrtc_device_runtime_source();
  std::string source;
  source.reserve(runtime.size() + kernel_body.size());
  source.append(runtime).append(kernel_body);
  auto const dump_path = maybe_dump_kernel_source(entry, source);
  try {
    auto kernel =
      codegen::jit::KernelCache::instance().get_or_compile_plain(source, std::string(entry), opts);
    sink_table().insert(entry, kernel_body, opts, generation, kernel);
    return kernel;
  } catch (codegen::jit::CompileError const& err) {
    if (!dump_path) {
      SIRIUS_LOG_DEBUG(
        "[nvrtc] source of kernel '{}', which failed to compile:\n{}", entry, source);
    }
    throw internal_exception(compile_failure_message(entry, err.what(), err.log, dump_path));
  }
}

kernel_launches::~kernel_launches()
{
  if (!_pending || cudaStreamSynchronize(_stream.get()) == cudaSuccess) { return; }
  sirius::log::log_noexcept([&] {
    SIRIUS_LOG_ERROR(
      "[nvrtc] keeping {} kernels loaded for good: the stream they were launched on could not be "
      "waited for",
      _kernels.size());
  });
  for (auto& kernel : _kernels) {
    // Moved into storage that is never destroyed, so the handle is never released.
    alignas(kernel_handle) std::byte never_destroyed[sizeof(kernel_handle)];
    ::new (static_cast<void*>(never_destroyed)) kernel_handle(std::move(kernel));
  }
}

void kernel_launches::launch(
  kernel_handle kernel, unsigned grid_dim_x, unsigned block_dim_x, void** args, char const* what)
{
  // Owned before the launch is attempted, so no path has a queued kernel without its handle.
  CUfunction const fn = _kernels.emplace_back(std::move(kernel))->func_for_current_device();
  if (fn == nullptr) {
    throw std::runtime_error(
      std::format("{}: the kernel has no function for the current CUDA context", what));
  }
  simpatico::throw_if_cu_error(cuLaunchKernel(fn,
                                              grid_dim_x,
                                              1,
                                              1,
                                              block_dim_x,
                                              1,
                                              1,
                                              0,
                                              reinterpret_cast<CUstream>(_stream.get()),
                                              args,
                                              nullptr),
                               what);
  _pending = true;
}

void kernel_launches::read_status_words(std::span<std::uint32_t> host,
                                        std::uint32_t const* device,
                                        std::span<overflow_site const> overflow_sites)
{
  simpatico::read_device_bytes_completed(host.data(), device, host.size_bytes(), _stream);
  _pending = false;
  if ((host[0] & abi::status_subquery_error_bit) != 0U) {
    throw invalid_input_exception(
      "[expression_evaluator:case]: More than one row returned by a subquery used as an "
      "expression.");
  }
  if ((host[0] & abi::status_overflow_bit) != 0U) {
    // Overflow Poison reached the NVRTC Sink. CPU Replay decides whether DuckDB raises.
    throw invalid_input_exception(overflow_message(overflow_sites));
  }
}

void kernel_launches::retire_after_completion()
{
  if (!_pending) { return; }
  retire_list().retain(_kernels, _stream);
  _pending = false;
}

}  // namespace sirius::nvrtc
