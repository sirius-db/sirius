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

#include "op/dynamic_filter/detail/union_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace sirius::op::detail {

namespace {

constexpr std::size_t chunk_alignment           = 16;
constexpr std::size_t coalesce_min_chunk_bytes  = std::size_t{4} << 20;
constexpr std::size_t coalesce_min_array_bytes  = std::size_t{8} << 20;
constexpr std::size_t coalesce_target_bytes     = std::size_t{8} << 20;
constexpr std::size_t subdivide_min_total_bytes = std::size_t{2} << 20;
constexpr std::size_t subdivide_floor_bytes     = std::size_t{1} << 20;

[[nodiscard]] constexpr std::size_t ceil_div(std::size_t value, std::size_t divisor) noexcept
{
  return value == 0 ? 0 : 1 + (value - 1) / divisor;
}

[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept
{
  auto const remainder = value % alignment;
  if (remainder == 0) { return value; }
  auto const pad = alignment - remainder;
  if (value > std::numeric_limits<std::size_t>::max() - pad) {
    // Saturate to the largest multiple of `alignment` representable in `std::size_t` rather than
    // wrapping around on near-SIZE_MAX inputs.
    return std::numeric_limits<std::size_t>::max() -
           (std::numeric_limits<std::size_t>::max() % alignment);
  }
  return value + pad;
}

}  // namespace

std::vector<std::uint8_t> union_plan::island::sources_for(std::uint8_t member) const
{
  std::vector<std::uint8_t> sources;
  if (contributors.empty()) { return sources; }

  // Order contributors by their position in `members` so the dense case (`contributors.size() ==
  // members.size()`) matches the cyclic `members` ring verbatim.
  std::array<std::uint8_t, std::numeric_limits<std::uint8_t>::max()> ring{};
  std::size_t ring_size              = 0;
  std::size_t member_contrib_rank    = 0;
  std::size_t member_noncontrib_rank = 0;
  std::size_t noncontrib_count       = 0;
  bool found_member                  = false;
  bool member_contributes            = false;
  for (auto const candidate : members) {
    bool const is_contrib = std::ranges::find(contributors, candidate) != contributors.end();
    if (candidate == member) {
      found_member       = true;
      member_contributes = is_contrib;
      if (is_contrib) {
        member_contrib_rank = ring_size;
      } else {
        member_noncontrib_rank = noncontrib_count;
      }
    }
    if (is_contrib) {
      if (ring_size < ring.size()) { ring[ring_size++] = candidate; }
    } else {
      ++noncontrib_count;
    }
  }

  if (!found_member || ring_size != contributors.size()) {
    sources.reserve(contributors.size());
    for (auto const contributor : contributors) {
      if (contributor != member) { sources.push_back(contributor); }
    }
    return sources;
  }

  if (member_contributes) {
    sources.reserve(ring_size - 1);
    for (std::size_t step = 1; step < ring_size; ++step) {
      sources.push_back(ring[(member_contrib_rank + step) % ring_size]);
    }
  } else {
    sources.reserve(ring_size);
    for (std::size_t step = 0; step < ring_size; ++step) {
      sources.push_back(ring[(member_noncontrib_rank + step) % ring_size]);
    }
  }
  return sources;
}

union_plan union_plan::make(std::span<std::uint8_t const> island_ids,
                            std::span<bool const> contributed,
                            std::size_t root)
{
  auto const members = island_ids.size();
  if (members == 0 || members != contributed.size() || root >= members ||
      members > std::numeric_limits<std::uint8_t>::max()) {
    throw std::invalid_argument{"[union_plan::make] inconsistent members"};
  }
  union_plan plan;
  auto const add_island = [&](std::uint8_t id, std::size_t first_owner) {
    island entry{{static_cast<std::uint8_t>(first_owner)}, {}};
    for (std::size_t member = 0; member < members; ++member) {
      if (island_ids[member] != id) { continue; }
      if (member != first_owner) { entry.members.push_back(static_cast<std::uint8_t>(member)); }
      if (contributed[member]) { entry.contributors.push_back(static_cast<std::uint8_t>(member)); }
    }
    plan.islands.push_back(std::move(entry));
  };
  add_island(island_ids[root], root);
  for (std::size_t first = 0; first < members; ++first) {
    auto const id = island_ids[first];
    // An island is added at its first member.
    if (id == island_ids[root] || std::ranges::find(island_ids.first(first), id) !=
                                    island_ids.begin() + static_cast<std::ptrdiff_t>(first)) {
      continue;
    }
    auto first_owner = first;
    for (auto member = first; member < members; ++member) {
      if (island_ids[member] == id && contributed[member]) {
        first_owner = member;
        break;
      }
    }
    add_island(id, first_owner);
  }
  return plan;
}

union_plan union_plan::split(std::size_t index) const
{
  union_plan plan;
  plan.islands.reserve(islands.size() + islands[index].members.size() - 1);
  for (std::size_t position = 0; position < islands.size(); ++position) {
    auto const& entry = islands[position];
    if (position != index) {
      plan.islands.push_back(entry);
      continue;
    }
    for (auto const member : entry.members) {
      bool const is_contributor =
        std::ranges::find(entry.contributors, member) != entry.contributors.end();
      plan.islands.push_back(
        {{member},
         is_contributor ? std::vector<std::uint8_t>{member} : std::vector<std::uint8_t>{}});
    }
  }
  return plan;
}

std::size_t union_plan::inputs() const noexcept
{
  return static_cast<std::size_t>(
    std::ranges::count_if(islands, [](island const& entry) { return entry.contributes(); }));
}

bool union_plan::crosses_host() const noexcept { return islands.size() >= 2 && inputs() >= 1; }

bool union_plan::moves_nothing() const noexcept
{
  return inputs() == 0 || (islands.size() == 1 && islands.front().members.size() == 1);
}

std::optional<std::uint8_t> union_plan::sole_contributor() const noexcept
{
  std::optional<std::uint8_t> sole;
  for (auto const& entry : islands) {
    if (entry.contributors.size() > 1) { return std::nullopt; }
    if (entry.contributors.size() == 1) {
      if (sole) { return std::nullopt; }
      sole = entry.contributors.front();
    }
  }
  return sole;
}

std::size_t union_plan::max_island_members() const noexcept
{
  std::size_t max_members = 0;
  for (auto const& entry : islands) {
    max_members = std::max(max_members, entry.members.size());
  }
  return max_members;
}

union_schedule union_plan::schedule() const noexcept
{
  if (moves_nothing()) { return union_schedule::NO_OP; }
  if (!crosses_host()) { return union_schedule::SINGLE_ISLAND; }
  if (sole_contributor().has_value()) { return union_schedule::SOLE_CONTRIBUTOR_BROADCAST; }
  return union_schedule::MULTI_ISLAND;
}

union_chunk_plan plan_union_chunks(std::span<union_shape const> shapes,
                                   std::size_t max_island_members,
                                   bool crosses_host,
                                   bool allow_coalesce)
{
  union_chunk_plan plan;
  std::vector<std::size_t> effective_chunk_bytes(shapes.size(), 0);
  std::size_t total_chunks = 0;

  for (std::size_t i = 0; i < shapes.size(); ++i) {
    auto const& shape = shapes[i];
    if (shape.chunk_bytes == 0 || shape.chunk_bytes % chunk_alignment != 0 ||
        shape.bytes % chunk_alignment != 0) {
      throw std::invalid_argument{"[plan_union_chunks] invalid union_shape alignment or size"};
    }
    if (shape.bytes > std::numeric_limits<std::size_t>::max() - plan.total_bytes) {
      throw std::overflow_error{"[plan_union_chunks] total byte count overflow"};
    }
    plan.total_bytes += shape.bytes;
    if (shape.bytes == 0) { continue; }

    std::size_t eff_chunk = std::min(shape.bytes, shape.chunk_bytes);
    if (allow_coalesce && shape.chunk_bytes < coalesce_min_chunk_bytes &&
        shape.bytes >= coalesce_min_array_bytes) {
      eff_chunk      = std::min(coalesce_target_bytes, shape.bytes);
      plan.coalesced = true;
    }
    effective_chunk_bytes[i] = eff_chunk;

    auto const count = ceil_div(shape.bytes, eff_chunk);
    if (count > std::numeric_limits<std::size_t>::max() - total_chunks) { throw std::bad_alloc{}; }
    total_chunks += count;
  }

  auto const target_chunks = max_island_members > std::numeric_limits<std::size_t>::max() / 2
                               ? std::numeric_limits<std::size_t>::max()
                               : 2 * max_island_members;
  if (total_chunks < target_chunks && plan.total_bytes >= subdivide_min_total_bytes &&
      (crosses_host || max_island_members >= 2)) {
    auto const desired_chunk = std::max(
      subdivide_floor_bytes, align_up(ceil_div(plan.total_bytes, target_chunks), chunk_alignment));
    std::size_t subdivided_chunks = 0;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      auto const bytes = shapes[i].bytes;
      if (bytes == 0) { continue; }
      auto const candidate = std::min(effective_chunk_bytes[i], desired_chunk);
      auto const old_count = ceil_div(bytes, effective_chunk_bytes[i]);
      auto const new_count = ceil_div(bytes, candidate);
      if (new_count > old_count) {
        effective_chunk_bytes[i] = candidate;
        plan.subdivided          = true;
      }
      auto const final_count = ceil_div(bytes, effective_chunk_bytes[i]);
      if (final_count > std::numeric_limits<std::size_t>::max() - subdivided_chunks) {
        throw std::bad_alloc{};
      }
      subdivided_chunks += final_count;
    }
    total_chunks = subdivided_chunks;
  }

  if (total_chunks > plan.chunks.max_size()) { throw std::bad_alloc{}; }
  plan.chunks.reserve(total_chunks);
  for (std::size_t array = 0; array < shapes.size(); ++array) {
    auto const bytes = shapes[array].bytes;
    if (bytes == 0) { continue; }
    auto const eff_chunk = effective_chunk_bytes[array];
    for (std::size_t offset = 0; offset < bytes;) {
      auto const piece_bytes = std::min(eff_chunk, bytes - offset);
      plan.chunks.push_back(union_chunk{
        .array  = array,
        .offset = offset,
        .bytes  = piece_bytes,
      });
      plan.slot_bytes = std::max(plan.slot_bytes, piece_bytes);
      offset += piece_bytes;
    }
  }
  return plan;
}

}  // namespace sirius::op::detail
