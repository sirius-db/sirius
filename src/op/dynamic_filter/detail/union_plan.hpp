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
 * @brief Plans island membership, chunk ownership, and peer-transfer order for
 *        @c sirius::op::detail::unite.
 *
 * Module interactions:
 * - @c sirius::memory::peer_islands computes the peer-accessible island identifiers passed via
 *   @c union_request::island_ids.
 * - @c sirius::op::detail::unite (declared in @c union_transfer.hpp) calls @c union_plan::make
 *   during workspace preparation to group members into @c union_plan::island entries, determine
 *   chunk ownership (@c union_plan::island::owner, @c union_plan::island::owned_chunks) and
 *   intra-island peer-copy order (@c union_plan::island::sources_for), classify the execution
 *   schedule (@c union_plan::schedule, @c union_plan::moves_nothing, @c union_plan::crosses_host,
 *   @c union_plan::inputs, @c union_plan::sole_contributor, @c union_plan::max_island_members),
 *   and normalize transfer chunks (@c plan_union_chunks).
 * - When a GPU in a multi-member island refuses device scratch during preparation and zero-scratch
 *   GPU kernels cannot be used (either peer arrays are not directly readable from the chunk
 *   owner's GPU or Stage 2 requires GPU-OR on unmapped host memory), @c sirius::op::detail::unite
 *   calls @c union_plan::split to replace that island with single-member islands so those GPUs
 *   exchange chunks through pinned host memory instead of intra-island peer reduction.
 *
 * Vocabulary (following the Sirius glossary):
 * - **Member**: One GPU's copy of the equally shaped byte arrays, identified by its 0-based index
 *   in @c union_request::members.
 * - **Island**: A set of members whose GPU memory pools grant each other direct peer access in both
 *   directions (as computed by @c sirius::memory::peer_islands or any finer grouping), allowing
 *   direct device-to-device copies without passing through host memory.
 * - **Chunk owner**: Inside an island of `M` members, global chunk `s` (numbered across all arrays
 *   in @c union_request::shapes) is owned by `members[s % M]`. That member combines the island's
 *   partial copies of chunk `s` via bitwise OR, exchanges chunk `s` across islands through pinned
 *   host memory when multiple islands participate, and copies the finished chunk `s` to the other
 *   members of its island.
 * - **Contributor**: A member whose input arrays may hold set bits; arrays of non-contributing
 *   members are guaranteed to be all zero. An island contributes if any of its members contributes,
 *   and its chunk owners then supply inputs to the cross-island pinned host memory stage.
 *
 * A @c union_plan only records roles and chunk ownership as plain host data without any GPU state,
 * fixed before the first transfer is submitted.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace sirius::op::detail {

/**
 * @brief Execution schedule family selected from island topology and contributor sparsity
 */
enum class union_schedule : std::uint8_t {
  NO_OP,                       ///< No transfers needed (zero inputs or single member)
  SINGLE_ISLAND,               ///< All members share one peer-accessible island (no host exchange)
  SOLE_CONTRIBUTOR_BROADCAST,  ///< Exactly one contributor across @c K >= 2 islands
  MULTI_ISLAND,  ///< General sequential multi-island exchange across @c K >= 2 islands
};

/**
 * @brief Island groupings, roles, and chunk ownership for every member in one
 *        @c sirius::op::detail::unite call
 */
struct union_plan {
  /**
   * @brief Member ordering, contributor set, and chunk-ownership rules for one peer-accessible
   *        island
   */
  struct island {
    /**
     * @brief Member indices belonging to this island
     *
     * In the root member's island, the root member appears first. In every other island, the
     * lowest-indexed contributing member appears first (or the lowest-indexed member when no member
     * in the island contributes). All remaining members of the island follow in ascending
     * member-index order.
     */
    std::vector<std::uint8_t> members;

    /**
     * @brief Contributing member indices in this island, in ascending member-index order
     */
    std::vector<std::uint8_t> contributors;

    /**
     * @brief Reports whether any member of this island contributes non-zero data
     *
     * @return True if @c contributors is non-empty, false otherwise
     */
    [[nodiscard]] bool contributes() const noexcept { return !contributors.empty(); }

    /**
     * @brief Returns the member of this island that owns global chunk @p chunk_index
     *
     * Ownership cycles across @c members as `members[chunk_index % members.size()]`.
     *
     * @pre `!members.empty()` (guaranteed for every @c island built by @c union_plan::make or
     *      @c union_plan::split)
     *
     * @param[in] chunk_index 0-based global chunk index across all arrays in
     *                        @c union_request::shapes
     * @return Member index owning global chunk @p chunk_index within this island
     */
    [[nodiscard]] std::uint8_t owner(std::size_t chunk_index) const noexcept
    {
      return members[chunk_index % members.size()];
    }

    /**
     * @brief Computes how many chunks out of @p total_chunks are owned by `members[position]`
     *
     * @param[in] position     0-based position within @c members
     * @param[in] total_chunks Total number of global chunks across all arrays in
     *                         @c union_request::shapes
     * @return Number of chunks owned by `members[position]`, or `0` if @p position is not a valid
     *         index into @c members or is at least @p total_chunks
     */
    [[nodiscard]] std::size_t owned_chunks(std::size_t position,
                                           std::size_t total_chunks) const noexcept
    {
      return position >= members.size() || position >= total_chunks
               ? 0
               : 1 + (total_chunks - 1 - position) / members.size();
    }

    /**
     * @brief Returns the contributing peers from which @p member pulls during intra-island
     *        reduce-scatter
     *
     * Lists every entry in @c contributors other than @p member. When @p member belongs to
     * @c members, the returned list follows a rotated ring order derived from @c members so that
     * across all chunk owners in this island:
     * - At every peer-copy step, contributing owners pull from distinct contributors.
     * - Across all owners (contributing and non-contributing), simultaneous pulls per contributor
     *   in each step differ by at most one (forming a conflict-free ring when every member
     *   contributes).
     *
     * If @p member is not in @c members, returns @c contributors excluding @p member in
     * @c contributors order.
     *
     * @param[in] member Member index of the destination chunk owner
     * @return Ordered member indices of contributing peers in this island other than @p member
     */
    [[nodiscard]] std::vector<std::uint8_t> sources_for(std::uint8_t member) const;
  };

  /**
   * @brief Partition of all members into peer-accessible islands
   *
   * The island containing the root member is at index 0. All remaining islands follow in ascending
   * order of their lowest-indexed member.
   */
  std::vector<island> islands;

  /**
   * @brief Builds a @c union_plan assigning islands and per-island member ordering
   *
   * Places the island containing @p root first in @c islands with @p root at index 0 of its
   * @c island::members. Every other island begins with its lowest-indexed contributing member (or
   * its lowest-indexed member when no member in that island contributes), so that a single-chunk
   * array in a contributing island is owned by a GPU that already holds set bits. Remaining
   * islands follow in ascending order of their lowest-indexed member, and remaining members inside
   * each island follow in ascending member-index order.
   *
   * @throw std::invalid_argument if @p island_ids and @p contributed differ in size, are empty,
   *                              hold more than 255 members, or @p root is not less than
   *                              `island_ids.size()`
   *
   * @param[in] island_ids  One island identifier per member (for example, from
   *                        @c sirius::memory::peer_islands); members with equal identifiers form
   *                        one @c island
   * @param[in] contributed Whether each member's arrays may hold set bits
   * @param[in] root        Member index whose island comes first in @c islands and which comes
   *                        first in that island's @c island::members
   * @return Constructed @c union_plan covering every member
   */
  [[nodiscard]] static union_plan make(std::span<std::uint8_t const> island_ids,
                                       std::span<bool const> contributed,
                                       std::size_t root);

  /**
   * @brief Returns a copy of this plan with island @p index split into single-member islands
   *
   * Replaces `islands[index]` with one single-member @c island per entry in
   * `islands[index].members`, preserving that member order and each member's contribution status.
   * All other entries in @c islands remain unchanged. @c sirius::op::detail::unite uses this when
   * a GPU in a multi-member island refuses device scratch and cannot use zero-scratch GPU kernels
   * (for example, when peer arrays are not directly readable or Stage 2 requires GPU-OR on
   * unmapped host memory), so none of that island's members performs intra-island peer reduction
   * and they instead exchange chunks through pinned host memory.
   *
   * @pre `index < islands.size()`
   *
   * @param[in] index 0-based position of the @c island in @c islands to split
   * @return New @c union_plan with `islands[index]` replaced by single-member islands
   */
  [[nodiscard]] union_plan split(std::size_t index) const;

  /**
   * @brief Counts how many islands contribute non-zero data
   *
   * Each contributing island supplies one input slot to the cross-island pinned host memory stage
   * of @c sirius::op::detail::unite.
   *
   * @return Number of entries in @c islands for which @c island::contributes returns @c true
   */
  [[nodiscard]] std::size_t inputs() const noexcept;

  /**
   * @brief Reports whether chunk owners must exchange data through pinned host memory
   *
   * @return True if @c islands contains at least two islands and @c inputs is at least one, false
   *         otherwise
   */
  [[nodiscard]] bool crosses_host() const noexcept;

  /**
   * @brief Reports whether @c sirius::op::detail::unite has no data to transfer
   *
   * @return True if no member contributes (`inputs() == 0`) or there is a single member in a single
   *         island, false otherwise
   */
  [[nodiscard]] bool moves_nothing() const noexcept;

  /**
   * @brief Returns the unique contributing member across all islands, if exactly one exists
   *
   * When a single member contributes globally, its arrays already hold the final bitwise-OR union,
   * allowing @c sirius::op::detail::unite to skip copying completed chunks back to that member.
   *
   * @return Member index of the sole contributor across @c islands, or @c std::nullopt when zero or
   *         multiple members contribute
   */
  [[nodiscard]] std::optional<std::uint8_t> sole_contributor() const noexcept;

  /**
   * @brief Returns the largest member count among all entries in @c islands
   *
   * @return Maximum `entry.members.size()` across @c islands, or `0` if @c islands is empty
   */
  [[nodiscard]] std::size_t max_island_members() const noexcept;

  /**
   * @brief Classifies this plan into its @c union_schedule execution family
   *
   * @return Closed-set @c union_schedule matching this plan's island topology and contributor mask
   */
  [[nodiscard]] union_schedule schedule() const noexcept;
};

/**
 * @brief Byte size and transfer chunk size of one input array, identical across every
 *        @c union_member
 */
struct union_shape {
  std::size_t bytes;        ///< Total array size in bytes; must be a multiple of 16 (may be 0)
  std::size_t chunk_bytes;  ///< Caller target chunk size in bytes; non-zero multiple of 16.
                            ///< @c plan_union_chunks may coalesce tiny chunks upward or subdivide
                            ///< oversized chunks downward, falling back to this size if coalesced
                            ///< staging memory is refused.

  constexpr bool operator==(union_shape const&) const = default;
};

/**
 * @brief One contiguous, 16-byte-aligned chunk of one input array
 */
struct union_chunk {
  std::size_t array;   ///< 0-based index into @c union_request::shapes
  std::size_t offset;  ///< Byte offset within @c array (multiple of 16)
  std::size_t bytes;   ///< Non-zero chunk size in bytes (multiple of 16)

  constexpr bool operator==(union_chunk const&) const = default;
};

/**
 * @brief Normalized chunk schedule and staging slot sizing produced by @c plan_union_chunks
 */
struct union_chunk_plan {
  std::vector<union_chunk> chunks;  ///< Contiguous per-array transfer chunks
  std::size_t slot_bytes  = 0;      ///< Maximum @c union_chunk::bytes across @c chunks (0 if empty)
  std::size_t total_bytes = 0;      ///< Sum of @c union_shape::bytes across all input shapes
  bool coalesced          = false;  ///< True if any tiny-chunk large array was coalesced
  bool subdivided         = false;  ///< True if any array was subdivided to improve striping

  bool operator==(union_chunk_plan const&) const = default;
};

/**
 * @brief Plans normalized internal transfer chunks for @c sirius::op::detail::unite
 *
 * Applies two automatic, deterministic chunk-size normalizations while preserving exact 16-byte
 * alignment and contiguous per-array coverage:
 * 1. **Coalescing:** When @p allow_coalesce is @c true and a non-empty shape has
 *    `shape.chunk_bytes < 4 MiB` and `shape.bytes >= 8 MiB`, lifts its effective chunk size to
 *    `min(8 MiB, shape.bytes)` and sets @c union_chunk_plan::coalesced to @c true. Callers can
 *    re-run with `allow_coalesce = false` if staging memory refuses the larger coalesced slot.
 * 2. **Subdivision:** If the resulting chunk count is less than `2 * max_island_members`,
 *    `total_bytes >= 2 MiB`, and `(crosses_host || max_island_members >= 2)`, subdivides non-empty
 *    shapes internally toward `2 * max_island_members` chunks down to a `1 MiB` floor (rounded up
 *    to 16 bytes, never exceeding a non-coalesced shape's `chunk_bytes`) and sets
 *    @c union_chunk_plan::subdivided to @c true whenever chunk count increases.
 *
 * @throw std::invalid_argument if any shape has `chunk_bytes == 0` or a byte/chunk size that is
 *                              not a multiple of 16
 * @throw std::overflow_error if the sum of @c union_shape::bytes overflows @c std::size_t
 * @throw std::bad_alloc if the total chunk count overflows @c std::size_t or chunk storage cannot
 *                       be allocated
 *
 * @param[in] shapes             Array sizes and caller chunk-size hints
 * @param[in] max_island_members Largest member count across all islands in the active @c union_plan
 * @param[in] crosses_host       Whether transfers cross pinned host memory
 * @param[in] allow_coalesce     Whether tiny caller chunks on large arrays may be coalesced
 * @return Normalized @c union_chunk_plan covering every non-empty array contiguously
 */
[[nodiscard]] union_chunk_plan plan_union_chunks(std::span<union_shape const> shapes,
                                                 std::size_t max_island_members,
                                                 bool crosses_host,
                                                 bool allow_coalesce = true);

}  // namespace sirius::op::detail
