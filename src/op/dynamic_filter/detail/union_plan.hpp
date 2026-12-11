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
 * @file union_plan.hpp
 * @brief Who owns which chunks and exchanges data when `unite` makes equally shaped arrays on
 * several GPUs equal to their bitwise OR.
 *
 * Vocabulary:
 * - A member is one GPU's copy of the arrays, named by its index in the request.
 * - An island is a set of members that can copy directly between each other (see
 *   `sirius::memory::peer_islands`).
 * - Inside an island of `M` members, global chunk `s` is owned by `members[s % M]`: that member
 *   reduces the island's partial copies of chunk `s`, exchanges chunk `s` across islands through
 *   pinned host memory when there are several islands, and serves chunk `s` to the island's other
 *   members.
 * - A member contributes if its arrays may hold set bits; the arrays of the others are all zero.
 *   An island contributes if any member does, and its chunk owners are then inputs of the host
 *   stage.
 *
 * A plan only assigns roles and chunk ownership. It is plain host data without any GPU state, fixed
 * before the first transfer is submitted.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace sirius::op::detail {

/**
 * @brief The roles and chunk ownership of every member in one `unite` call.
 */
struct union_plan {
  /**
   * @brief One island's members and contributors.
   */
  struct island {
    /// Every member of the island: the root first in its island, else the first contributing member
    /// (or the first member when none contributes), followed by the rest in member order
    std::vector<std::uint8_t> members;
    /// Contributing members of this island, in member order
    std::vector<std::uint8_t> contributors;

    [[nodiscard]] bool contributes() const noexcept { return !contributors.empty(); }

    /**
     * @brief The member of this island that owns global chunk @p chunk_index.
     *
     * @pre `!members.empty()` (guaranteed for every island built by `make` or `split`)
     */
    [[nodiscard]] std::uint8_t owner(std::size_t chunk_index) const noexcept
    {
      return members[chunk_index % members.size()];
    }

    /// Number of chunks owned by `members[position]` out of @p total_chunks; 0 if @p position is
    /// not a member position or is at least @p total_chunks.
    [[nodiscard]] std::size_t owned_chunks(std::size_t position,
                                           std::size_t total_chunks) const noexcept
    {
      return position >= members.size() || position >= total_chunks
               ? 0
               : 1 + (total_chunks - 1 - position) / members.size();
    }

    /// Contributing members of this island other than @p member, ordered so that at every transfer
    /// step across the island's chunk owners, contributing owners pull from distinct sources and
    /// total pulls across all owners are balanced within one across contributors (forming a
    /// conflict-free ring when every member contributes).
    [[nodiscard]] std::vector<std::uint8_t> sources_for(std::uint8_t member) const;
  };

  std::vector<island> islands;  ///< The root's island first, the rest by their first member

  /**
   * @brief Assigns the islands and member ordering.
   *
   * The root comes first in its island. Any other island begins with its first contributing member,
   * or with its first member when none contributes, so that a single-chunk array in a contributing
   * island is owned by a GPU that already holds set bits.
   *
   * @throw std::invalid_argument if the spans differ in size, are empty, hold more than 255
   * members, or @p root is not a member
   * @param island_ids One island id per member; members with equal ids form an island
   * @param contributed Whether each member contributes
   * @param root The member whose island comes first and which comes first in that island
   */
  [[nodiscard]] static union_plan make(std::span<std::uint8_t const> island_ids,
                                       std::span<bool const> contributed,
                                       std::size_t root);

  /**
   * @brief This plan with island @p index replaced by one single-member island per member, in
   * `islands[index].members` order, so that none of them merges intra-island. The other islands
   * are unchanged.
   *
   * @pre `index < islands.size()`
   */
  [[nodiscard]] union_plan split(std::size_t index) const;

  /// Number of contributing islands: the inputs of the host stage
  [[nodiscard]] std::size_t inputs() const noexcept;

  /// Whether chunk owners exchange data through the host: several islands and something to move
  [[nodiscard]] bool crosses_host() const noexcept;

  /// Whether no data moves at all: nothing was contributed, or there is one member
  [[nodiscard]] bool moves_nothing() const noexcept;

  /// The unique contributing member across every island, or `std::nullopt` when zero or several
  /// members contribute
  [[nodiscard]] std::optional<std::uint8_t> sole_contributor() const noexcept;
};

}  // namespace sirius::op::detail
