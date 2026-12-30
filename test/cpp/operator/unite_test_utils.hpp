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
 * @file unite_test_utils.hpp
 * @brief Helpers for tests that call `sirius::op::detail::unite` directly: arrays of any shape on
 * the GPUs of an accumulation fixture, the groupings a machine allows, and refusing-scratch /
 * host-crossing helpers.
 *
 * Nothing here uses Catch2, so that `gpu_arrays` can be driven from several threads; a failed CUDA
 * call throws `std::runtime_error`.
 */

#pragma once

#include "dynamic_filter_accumulation_test_utils.hpp"
#include "memory/held_gpu_memory.hpp"
#include "memory/peer_islands.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sirius::test::unite {

/**
 * @brief The island of every fixture GPU, as `accumulated_bloom_builder` finds them.
 */
[[nodiscard]] inline std::vector<std::uint8_t> real_islands(accumulation::fixture const& fixture)
{
  std::vector<cucascade::memory::memory_space const*> spaces;
  for (auto const& space : fixture.spaces) {
    spaces.push_back(&space.get_gpu_space());
  }
  return sirius::memory::peer_islands(spaces);
}

/**
 * @brief Every grouping that only divides the islands of @p real: the groupings `unite` may be
 * given on that machine.
 */
[[nodiscard]] inline std::vector<std::vector<std::uint8_t>> refinements(
  std::span<std::uint8_t const> real)
{
  std::vector<std::vector<std::uint8_t>> result;
  std::vector<std::uint8_t> ids(real.size(), 0);
  // Each grouping once: a member takes an id already used before it, or the next unused one.
  auto const visit = [&](auto&& self, std::size_t position, std::uint8_t used) -> void {
    if (position == real.size()) {
      result.push_back(ids);
      return;
    }
    for (std::uint8_t id = 0; id <= used; ++id) {
      bool legal = true;
      for (std::size_t earlier = 0; earlier < position; ++earlier) {
        legal = legal && (ids[earlier] != id || real[earlier] == real[position]);
      }
      if (!legal) { continue; }
      ids[position] = id;
      self(self, position + 1, static_cast<std::uint8_t>(std::max<int>(used, id + 1)));
    }
  };
  visit(visit, 0, 0);
  return result;
}

/**
 * @brief @p island_ids as one digit per member, for test messages.
 */
[[nodiscard]] inline std::string describe(std::span<std::uint8_t const> island_ids)
{
  std::string text;
  for (auto const id : island_ids) {
    text += std::to_string(id);
  }
  return text;
}

/**
 * @brief Whether a non-degraded call over @p island_ids, @p mask, and @p shapes must cross pinned
 * HOST memory: at least two islands, at least one contributor, and at least one nonzero byte.
 */
[[nodiscard]] inline bool crosses_host(std::span<std::uint8_t const> island_ids,
                                       unsigned mask,
                                       std::span<sirius::op::detail::union_shape const> shapes)
{
  auto const members = island_ids.size();
  if (members < 2 || (mask & ((1U << members) - 1)) == 0) { return false; }
  bool const any_bytes =
    std::ranges::any_of(shapes, [](auto const& shape) { return shape.bytes != 0; });
  if (!any_bytes) { return false; }
  return std::set<std::uint8_t>(island_ids.begin(), island_ids.end()).size() >= 2;
}

/**
 * @brief One array set per fixture GPU with dense random content, and the streams one `unite` call
 * over them needs.
 *
 * Each instance owns its streams, so instances on different threads can call `unite` at the same
 * time over the same fixture.
 */
class gpu_arrays {
 public:
  /**
   * @param fixture Provides the GPUs; must outlive this object
   * @param shapes One per array, the same on every GPU
   * @param seed Seeds the content, which has one bit in eight set
   */
  gpu_arrays(accumulation::fixture const& fixture,
             std::vector<sirius::op::detail::union_shape> shapes,
             std::uint64_t seed)
    : _fixture{fixture}, _shapes{std::move(shapes)}, _members(fixture.spaces.size())
  {
    try {
      std::mt19937_64 random{seed};
      for (std::size_t index = 0; index < _members.size(); ++index) {
        auto& member      = _members[index];
        auto const device = static_cast<int>(index);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
        member.stream = std::make_unique<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking);
        member.root_stream =
          std::make_unique<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking);
        auto const mr = _fixture.gpu(device).get_default_allocator();
        for (auto const& shape : _shapes) {
          std::vector<std::byte> bytes(shape.bytes);
          for (std::size_t at = 0; at + sizeof(std::uint64_t) <= bytes.size();
               at += sizeof(std::uint64_t)) {
            auto const word = random() & random() & random();
            std::memcpy(bytes.data() + at, &word, sizeof(word));
          }
          if (shape.bytes == 0) {
            member.staged.push_back(nullptr);
            member.arrays.push_back(nullptr);
            member.pointers.push_back(nullptr);
          } else {
            member.staged.push_back(
              std::make_unique<rmm::device_buffer>(shape.bytes, *member.stream, mr));
            member.arrays.push_back(
              std::make_unique<rmm::device_buffer>(shape.bytes, *member.stream, mr));
            member.pointers.push_back(static_cast<std::byte*>(member.arrays.back()->data()));
            check(cudaMemcpyAsync(member.staged.back()->data(),
                                  bytes.data(),
                                  shape.bytes,
                                  cudaMemcpyHostToDevice,
                                  member.stream->value()),
                  "stage content");
            // The copy reads `bytes`, which moves below.
            check(cudaStreamSynchronize(member.stream->value()), "stage content");
          }
          member.content.push_back(std::move(bytes));
        }
      }
    } catch (...) {
      release_members();
      throw;
    }
  }

  ~gpu_arrays() noexcept { release_members(); }

  gpu_arrays(gpu_arrays const&)            = delete;
  gpu_arrays& operator=(gpu_arrays const&) = delete;
  gpu_arrays(gpu_arrays&&)                 = delete;
  gpu_arrays& operator=(gpu_arrays&&)      = delete;

  [[nodiscard]] std::span<sirius::op::detail::union_shape const> shapes() const noexcept
  {
    return _shapes;
  }

  /**
   * @brief Overwrites every array with a nonzero pattern, then queues on each member's stream a
   * pause, the zero fill and, for the contributors of @p mask, the copy of the member's content.
   *
   * It returns without waiting, so the arrays hold their intended content only once that queued
   * work ran: a `unite` that reads or overwrites an array too early leaves wrong bytes.
   *
   * @param mask Bit `m` is set iff member `m` contributes
   * @param pause How long each member's stream is held before its zero fill
   */
  void reset(unsigned mask, std::chrono::microseconds pause = {})
  {
    for (std::size_t index = 0; index < _members.size(); ++index) {
      auto& member = _members[index];
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      auto const stream = member.stream->value();
      for (std::size_t array = 0; array < _shapes.size(); ++array) {
        if (member.pointers[array] == nullptr) { continue; }
        check(cudaMemsetAsync(member.pointers[array], 0xA5, _shapes[array].bytes, stream),
              "overwrite array");
      }
      check(cudaStreamSynchronize(stream), "overwrite array");
      if (pause.count() != 0) {
        check(cudaLaunchHostFunc(
                stream,
                [](void* micros) {
                  std::this_thread::sleep_for(
                    std::chrono::microseconds{reinterpret_cast<std::uintptr_t>(micros)});
                },
                reinterpret_cast<void*>(static_cast<std::uintptr_t>(pause.count()))),
              "queue pause");
      }
      for (std::size_t array = 0; array < _shapes.size(); ++array) {
        if (member.pointers[array] == nullptr) { continue; }
        check(cudaMemsetAsync(member.pointers[array], 0, _shapes[array].bytes, stream),
              "queue zero fill");
        if ((mask >> index & 1U) != 0) {
          check(cudaMemcpyAsync(member.pointers[array],
                                member.staged[array]->data(),
                                _shapes[array].bytes,
                                cudaMemcpyDeviceToDevice,
                                stream),
                "queue content");
        }
      }
    }
  }

  /**
   * @brief The bitwise OR of the content of the contributors of @p mask, per array.
   */
  [[nodiscard]] std::vector<std::vector<std::byte>> expected(unsigned mask) const
  {
    std::vector<std::vector<std::byte>> result;
    for (std::size_t array = 0; array < _shapes.size(); ++array) {
      std::vector<std::byte> bytes(_shapes[array].bytes);
      for (std::size_t index = 0; index < _members.size(); ++index) {
        if ((mask >> index & 1U) == 0) { continue; }
        std::ranges::transform(
          bytes, _members[index].content[array], bytes.begin(), std::bit_or<>{});
      }
      result.push_back(std::move(bytes));
    }
    return result;
  }

  /**
   * @brief The pinned host resource a call with root @p root uses.
   */
  [[nodiscard]] cucascade::memory::fixed_size_host_memory_resource* host(std::size_t root) const
  {
    return _fixture.spaces.at(root)
      .get_host_staging_space()
      .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  }

  /**
   * @brief Limits the root stream to 256 bytes so larger scratch allocations fail.
   */
  [[nodiscard]] std::optional<sirius::memory::held_gpu_memory::scope> acquire_refusing_root_scratch(
    std::size_t root) const
  {
    auto const device = static_cast<int>(root);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    return sirius::memory::held_gpu_memory::try_charge_exact(
      _fixture.gpu(device), 256, ::cuda::stream_ref{_members.at(root).root_stream->value()});
  }

  /**
   * @brief Calls `unite` over the arrays with the root's GPU current.
   *
   * @param island_ids One island id per GPU, dividing the real islands
   * @param mask Bit `m` is set iff member `m` contributes
   * @param root The member that runs the call
   * @param host_override Optional host memory resource override (e.g. unmapped host for tests)
   * @return What `unite` returned
   */
  [[nodiscard]] std::optional<sirius::op::detail::union_report> unite(
    std::span<std::uint8_t const> island_ids,
    unsigned mask,
    std::size_t root,
    cucascade::memory::fixed_size_host_memory_resource* host_override = nullptr)
  {
    std::vector<sirius::op::detail::union_member> members;
    for (std::size_t index = 0; index < _members.size(); ++index) {
      members.push_back({&_fixture.gpu(static_cast<int>(index)),
                         ::cuda::stream_ref{_members[index].stream->value()},
                         std::span<std::byte* const>{_members[index].pointers},
                         (mask >> index & 1U) != 0});
    }
    auto const device = static_cast<int>(root);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    return sirius::op::detail::unite({members,
                                      island_ids,
                                      _shapes,
                                      root,
                                      ::cuda::stream_ref{_members[root].root_stream->value()},
                                      _fixture.gpu(device).get_default_allocator(),
                                      host_override != nullptr ? host_override : host(root)});
  }

  /**
   * @brief Compares every array on every GPU with @p want.
   *
   * @return An empty string if all are equal, else where the first difference is
   */
  [[nodiscard]] std::string difference(std::vector<std::vector<std::byte>> const& want) const
  {
    for (std::size_t index = 0; index < _members.size(); ++index) {
      auto const& member = _members[index];
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      for (std::size_t array = 0; array < _shapes.size(); ++array) {
        if (member.pointers[array] == nullptr) { continue; }
        std::vector<std::byte> got(_shapes[array].bytes);
        check(cudaMemcpyAsync(got.data(),
                              member.pointers[array],
                              got.size(),
                              cudaMemcpyDeviceToHost,
                              member.stream->value()),
              "read array");
        check(cudaStreamSynchronize(member.stream->value()), "read array");
        if (got == want[array]) { continue; }
        auto const at =
          static_cast<std::size_t>(std::ranges::mismatch(got, want[array]).in1 - got.begin());
        return "GPU " + std::to_string(index) + " array " + std::to_string(array) + " byte " +
               std::to_string(at) + " of " + std::to_string(got.size()) + " (chunk " +
               std::to_string(at / _shapes[array].chunk_bytes) + ")";
      }
    }
    return {};
  }

  /**
   * @brief Compares every array on every GPU with its initial post-@c reset(@p mask) content.
   *
   * Contributors must still hold their staged content and non-contributors must hold all zeros.
   *
   * @param mask Bit `m` is set iff member `m` contributes
   * @return An empty string if all match, else where the first difference is
   */
  [[nodiscard]] std::string initial_difference(unsigned mask) const
  {
    for (std::size_t index = 0; index < _members.size(); ++index) {
      auto const& member      = _members[index];
      bool const contributing = (mask >> index & 1U) != 0;
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      for (std::size_t array = 0; array < _shapes.size(); ++array) {
        if (member.pointers[array] == nullptr) { continue; }
        std::vector<std::byte> got(_shapes[array].bytes);
        check(cudaMemcpyAsync(got.data(),
                              member.pointers[array],
                              got.size(),
                              cudaMemcpyDeviceToHost,
                              member.stream->value()),
              "read array");
        check(cudaStreamSynchronize(member.stream->value()), "read array");
        std::vector<std::byte> const zeros(contributing ? 0 : _shapes[array].bytes);
        auto const& expected_bytes = contributing ? member.content[array] : zeros;
        if (got == expected_bytes) { continue; }
        auto const at =
          static_cast<std::size_t>(std::ranges::mismatch(got, expected_bytes).in1 - got.begin());
        return "GPU " + std::to_string(index) + " array " + std::to_string(array) + " byte " +
               std::to_string(at) + " of " + std::to_string(got.size()) + " (chunk " +
               std::to_string(at / _shapes[array].chunk_bytes) + ")";
      }
    }
    return {};
  }

  /**
   * @brief Whether no work is pending on any member array stream of this object.
   *
   * Excludes `root_stream`, where `unite()` allows asynchronous scratch deallocations to remain
   * pending after return.
   */
  [[nodiscard]] bool member_streams_idle() const
  {
    bool idle = true;
    for (std::size_t index = 0; index < _members.size(); ++index) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      idle = idle && cudaStreamQuery(_members[index].stream->value()) == cudaSuccess;
      (void)cudaGetLastError();
    }
    return idle;
  }

 private:
  /// One GPU's arrays; destroyed with that GPU current.
  struct member {
    std::vector<std::unique_ptr<rmm::device_buffer>> staged;  ///< The content, on the GPU
    std::vector<std::unique_ptr<rmm::device_buffer>> arrays;  ///< What `unite` works on
    std::vector<std::byte*> pointers;                         ///< `arrays`; null for no bytes
    std::vector<std::vector<std::byte>> content;              ///< The content, on the host
    std::unique_ptr<rmm::cuda_stream> stream;                 ///< Orders the uses of `arrays`
    std::unique_ptr<rmm::cuda_stream> root_stream;  ///< The caller's stream when this GPU is root
  };

  void release_members() noexcept
  {
    int previous      = 0;
    bool const got_id = cudaGetDevice(&previous) == cudaSuccess;
    for (std::size_t index = 0; index < _members.size(); ++index) {
      if (!_members[index].stream && !_members[index].root_stream) { continue; }
      (void)cudaSetDevice(static_cast<int>(index));
      if (_members[index].stream) { (void)cudaStreamSynchronize(_members[index].stream->value()); }
      if (_members[index].root_stream) {
        (void)cudaStreamSynchronize(_members[index].root_stream->value());
      }
      _members[index] = {};
    }
    if (got_id) { (void)cudaSetDevice(previous); }
  }

  static void check(cudaError_t status, char const* what)
  {
    if (status == cudaSuccess) { return; }
    (void)cudaGetLastError();
    throw std::runtime_error{std::string{"gpu_arrays: "} + what +
                             " failed: " + cudaGetErrorString(status)};
  }

  accumulation::fixture const& _fixture;
  std::vector<sirius::op::detail::union_shape> _shapes;
  std::vector<member> _members;
};

/**
 * @brief Plain pageable heap upstream MR whose blocks are NOT registered pinned host memory
 *
 * `cudaPointerGetAttributes` reports unregistered memory, allowing tests to exercise the
 * unmapped-host fallback to `union_plan::split` + calling-thread `or_host_spans` and normal device
 * scratch on tiny payloads.
 */
struct unmapped_host_upstream_mr {
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    auto const aligned = std::max<std::size_t>(alignment, alignof(std::max_align_t));
    auto const rounded = ((bytes + aligned - 1) / aligned) * aligned;
    void* ptr          = std::aligned_alloc(aligned, std::max<std::size_t>(rounded, aligned));
    if (ptr == nullptr) { throw std::bad_alloc{}; }
    return ptr;
  }

  void deallocate_sync(void* ptr, std::size_t, std::size_t = alignof(std::max_align_t)) noexcept
  {
    std::free(ptr);
  }

  void* allocate(::cuda::stream_ref,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    return allocate_sync(bytes, alignment);
  }

  void deallocate(::cuda::stream_ref,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(unmapped_host_upstream_mr const& other) const noexcept { return this == &other; }

  friend void get_property(unmapped_host_upstream_mr const&, ::cuda::mr::device_accessible) noexcept
  {
  }
};

}  // namespace sirius::test::unite
