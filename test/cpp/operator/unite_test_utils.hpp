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
 * the GPUs of an accumulation fixture, the groupings a machine allows, and the workspace a call
 * must report.
 *
 * Nothing here uses Catch2, so that `gpu_arrays` can be driven from several threads; a failed CUDA
 * call throws `std::runtime_error`.
 */

#pragma once

#include "dynamic_filter_accumulation_test_utils.hpp"
#include "memory/host_or.hpp"
#include "memory/peer_islands.hpp"
#include "op/dynamic_filter/detail/union_transfer.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_reservation.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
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
 * @brief What a `unite` call that is refused no workspace must report.
 */
struct expected_workspace {
  std::size_t islands           = 0;
  std::size_t host_inputs       = 0;
  std::size_t window_chunks     = 0;
  std::size_t host_window_bytes = 0;
  std::vector<std::size_t> device_scratch_bytes;  ///< Per member
};

/**
 * @brief Derives the workspace of one call from the rules in `docs/super-sirius/dynamic-filters.md`
 * alone, without `union_plan`, so that it can check both the plan and the executor.
 *
 * With `C` the largest chunk and `W = min(2, chunks)` chunks in flight: an island's leader (the
 * root in its own island, otherwise the first contributing member) holds `W * S * C` bytes of
 * scratch for its `S` other contributing members. Several islands share one pinned window of
 * `W * slots` chunk slots, each rounded up to whole host blocks, where `slots` is 1 for one
 * contributing island and one more than their number otherwise.
 *
 * @param island_ids One island id per member
 * @param mask Bit `m` is set iff member `m` contributes
 * @param root The member that runs the call
 * @param shapes One per array
 * @param host_block Bytes of one pinned host block
 */
[[nodiscard]] inline expected_workspace expect_workspace(
  std::span<std::uint8_t const> island_ids,
  unsigned mask,
  std::size_t root,
  std::span<sirius::op::detail::union_shape const> shapes,
  std::size_t host_block)
{
  auto const members     = island_ids.size();
  auto const contributes = [&](std::size_t member) { return (mask >> member & 1U) != 0; };
  std::size_t chunks     = 0;
  std::size_t chunk      = 0;
  for (auto const& shape : shapes) {
    chunks += (shape.bytes + shape.chunk_bytes - 1) / shape.chunk_bytes;
    if (shape.bytes != 0) { chunk = std::max(chunk, shape.chunk_bytes); }
  }
  std::set<std::uint8_t> const ids(island_ids.begin(), island_ids.end());
  expected_workspace expected;
  expected.islands = ids.size();
  expected.device_scratch_bytes.assign(members, 0);
  if (members < 2 || (mask & ((1U << members) - 1)) == 0 || chunks == 0) { return expected; }
  auto const in_flight = std::min<std::size_t>(2, chunks);
  std::size_t inputs   = 0;
  for (auto const id : ids) {
    std::vector<std::size_t> contributors;
    for (std::size_t member = 0; member < members; ++member) {
      if (island_ids[member] == id && contributes(member)) { contributors.push_back(member); }
    }
    if (contributors.empty()) { continue; }
    ++inputs;
    auto const leader  = island_ids[root] == id ? root : contributors.front();
    auto const sources = contributors.size() - (contributes(leader) ? 1 : 0);
    expected.device_scratch_bytes[leader] =
      sirius::op::detail::tracked_replica_allocation_bytes(in_flight * sources * chunk);
  }
  if (ids.size() >= 2) {
    auto const slots           = inputs >= 2 ? inputs + 1 : 1;
    auto const slot_bytes      = (chunk + host_block - 1) / host_block * host_block;
    expected.host_inputs       = inputs;
    expected.window_chunks     = in_flight;
    expected.host_window_bytes = in_flight * slots * slot_bytes;
  }
  return expected;
}

/**
 * @brief The first way @p report differs from @p expected, or an empty string.
 */
[[nodiscard]] inline std::string workspace_difference(
  sirius::op::detail::union_report const& report, expected_workspace const& expected)
{
  auto const differs = [](char const* field, std::size_t got, std::size_t want) {
    return got == want ? std::string{}
                       : std::string{field} + " is " + std::to_string(got) + ", expected " +
                           std::to_string(want);
  };
  for (auto const& text :
       {differs("islands", report.islands, expected.islands),
        differs("host_inputs", report.host_inputs, expected.host_inputs),
        differs("window_chunks", report.window_chunks, expected.window_chunks),
        differs("host_window_bytes", report.host_window_bytes, expected.host_window_bytes)}) {
    if (!text.empty()) { return text; }
  }
  for (std::size_t member = 0; member < expected.device_scratch_bytes.size(); ++member) {
    auto const text = differs("device scratch bytes",
                              report.device_scratch_bytes.at(member),
                              expected.device_scratch_bytes[member]);
    if (!text.empty()) { return "member " + std::to_string(member) + " " + text; }
  }
  return {};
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
            std::make_unique<rmm::device_buffer>(shape.bytes, member.stream->view(), mr));
          member.arrays.push_back(
            std::make_unique<rmm::device_buffer>(shape.bytes, member.stream->view(), mr));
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
  }

  ~gpu_arrays()
  {
    for (std::size_t index = 0; index < _members.size(); ++index) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      (void)cudaStreamSynchronize(_members[index].stream->value());
      (void)cudaStreamSynchronize(_members[index].root_stream->value());
      // Buffers and streams are released with their GPU current.
      _members[index] = {};
    }
  }

  gpu_arrays(gpu_arrays const&)            = delete;
  gpu_arrays& operator=(gpu_arrays const&) = delete;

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
   * @brief Calls `unite` over the arrays with the root's GPU current.
   *
   * @param island_ids One island id per GPU, dividing the real islands
   * @param mask Bit `m` is set iff member `m` contributes
   * @param root The member that runs the call
   * @param workers Share the host ORs with the calling thread; null runs them on it alone
   * @param root_scratch Allocates the root's merge scratch; the root GPU's default allocator when
   * absent
   * @return What `unite` returned
   */
  [[nodiscard]] std::optional<sirius::op::detail::union_report> unite(
    std::span<std::uint8_t const> island_ids,
    unsigned mask,
    std::size_t root,
    sirius::memory::host_or_workers* workers,
    std::optional<rmm::device_async_resource_ref> root_scratch = std::nullopt)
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
    return sirius::op::detail::unite(
      {members,
       island_ids,
       _shapes,
       root,
       ::cuda::stream_ref{_members[root].root_stream->value()},
       root_scratch ? *root_scratch : _fixture.gpu(device).get_default_allocator(),
       host(root)},
      workers);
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
   * @brief Whether no work is pending on any stream of this object.
   */
  [[nodiscard]] bool streams_idle() const
  {
    bool idle = true;
    for (std::size_t index = 0; index < _members.size(); ++index) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{static_cast<int>(index)}};
      idle = idle && cudaStreamQuery(_members[index].stream->value()) == cudaSuccess &&
             cudaStreamQuery(_members[index].root_stream->value()) == cudaSuccess;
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

}  // namespace sirius::test::unite
