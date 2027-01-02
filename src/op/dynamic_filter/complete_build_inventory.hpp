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
 * @file complete_build_inventory.hpp
 * @brief Immutable certified build-input inventory, thread-safe arrival ledger, certification
 *        outcome, and accumulated Bloom geometry for multi-partition dynamic filters.
 *
 * Module interactions:
 * - @c sirius::op::hash_join_partition_observer and @c sirius::op::sirius_physical_build_filter
 *   each own a @c build_arrival_ledger that inspects arriving @c cucascade::data_batch instances
 *   through @c build_input_certification.hpp before any Pipeline Task claims from the input Data
 *   Repository.
 * - @c build_arrival_ledger::certify validates recorded arrivals against the final Data Repository
 *   batch count and produces a @c build_input_certification carrying either a
 *   @c build_input_decline_reason or an owned @c complete_build_inventory.
 * - @c dynamic_filter_publication_session::try_begin_accumulation takes ownership of
 *   @c complete_build_inventory and sizes per-GPU Bloom filter storage via
 *   @c detail::accumulated_bloom_geometry::try_create.
 * - @c build_input_certification.hpp maps @c build_input_decline_reason values to
 *   @c dynamic_filter_stats counters without coupling this header to @c dynamic_filter_stats.hpp.
 */

#pragma once

#include <cudf/types.hpp>

#include <cuda/cmath>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade {
class data_batch;
}  // namespace cucascade

namespace sirius::op {

/**
 * @brief Reason why an eligible build input could not certify a @c complete_build_inventory.
 *
 * Mapped to @c dynamic_filter_stats counters and diagnostic text by
 * @c certification_decline_info in @c build_input_certification.hpp.
 */
enum class build_input_decline_reason : std::uint8_t {
  INPUT_SHAPE,           ///< Invalid data port count, non-default port, non-unit Data Repository
                         ///< partition count, non-FULL and non-PIPELINE barrier, or missing source
                         ///< @c sirius_pipeline
  PIPELINE_BARRIER,      ///< Input port uses @c MemoryBarrierType::PIPELINE (including direct
                         ///< `ORDER BY` input)
  PORT_DIRECTIVE,        ///< Operator carries a late-materialization port directive
  UNREADABLE_ARRIVAL,    ///< Arrival could not be read immediately, had no usable plain GPU table
                         ///< representation (including ordinary host or disk arrivals), carried
                         ///< invalid metadata, or failed metadata capture
  COMPRESSED_ARRIVAL,    ///< Arrival carried a recognized Simpatico compressed representation
  INCOMPLETE_INVENTORY,  ///< Empty ledger, Data Repository count mismatch, duplicate original
                         ///< batch IDs, invalid null counts, or row-total overflow
};

/**
 * @brief Owned, immutable account of the original Data Batches received through one complete build
 *        input.
 *
 * Entries are sorted by unique original Data Batch identifier and own each batch's row count and
 * top-level column facts independently of @c cucascade::data_batch, device view, pin, and Data
 * Repository lifetimes. Neither construction nor inspection launches GPU work. Summary queries
 * (@c consistent_type_at and @c total_null_count_at) derive directly from the owned per-batch
 * facts.
 */
class complete_build_inventory final {
 public:
  /**
   * @brief Owned metadata for one top-level column of a recorded Data Batch.
   */
  struct column_fact {
    cudf::data_type type{cudf::type_id::EMPTY};  ///< Physical carrier type observed at arrival
    std::optional<std::uint64_t> null_count;  ///< Known null count in `[0, batch_entry::rows]`, or
                                              ///< @c std::nullopt when unknown at arrival

    /**
     * @brief Compares two @c column_fact values member-by-member.
     *
     * @param[in] other Column fact to compare against
     * @return @c true iff both type and optional null count match
     */
    [[nodiscard]] bool operator==(column_fact const& other) const = default;
  };

  /**
   * @brief Owned metadata for one original Data Batch in a @c complete_build_inventory.
   */
  struct batch_entry {
    std::uint64_t batch_id{0};         ///< Original @c cucascade::data_batch identifier
    std::uint64_t rows{0};             ///< Exact row count of this Data Batch
    std::vector<column_fact> columns;  ///< Top-level column facts in ordinal order

    /**
     * @brief Returns the @c column_fact at top-level ordinal @p ordinal, or @c nullptr if absent.
     *
     * @param[in] ordinal 0-based top-level column ordinal
     * @return Pointer to the @c column_fact at @p ordinal, or @c nullptr when @p ordinal is out of
     *         range
     */
    [[nodiscard]] column_fact const* column_at(std::size_t ordinal) const noexcept
    {
      return ordinal < columns.size() ? &columns[ordinal] : nullptr;
    }

    /**
     * @brief Compares two @c batch_entry values member-by-member.
     *
     * @param[in] other Batch entry to compare against
     * @return @c true iff batch ID, row count, and all column facts match
     */
    [[nodiscard]] bool operator==(batch_entry const& other) const = default;
  };

  /**
   * @brief Sorts @p batches by original Data Batch ID and constructs an inventory when every
   *        invariant holds.
   *
   * Rejects empty input, duplicate batch IDs, row counts that do not fit in @c std::size_t, a
   * total row count that overflows @c std::size_t, and any known @c column_fact::null_count
   * exceeding its @c batch_entry::rows. Performs no heap allocation.
   *
   * @param[in] batches Recorded @c batch_entry values in any arrival order
   * @return Owned @c complete_build_inventory on success, or @c std::nullopt if any invariant fails
   */
  [[nodiscard]] static std::optional<complete_build_inventory> try_create(
    std::vector<batch_entry> batches) noexcept;

  complete_build_inventory(complete_build_inventory const&)                = delete;
  complete_build_inventory& operator=(complete_build_inventory const&)     = delete;
  complete_build_inventory(complete_build_inventory&&) noexcept            = default;
  complete_build_inventory& operator=(complete_build_inventory&&) noexcept = default;

  /**
   * @brief Returns all certified @c batch_entry records in ascending @c batch_entry::batch_id
   *        order.
   *
   * @return Non-owning view over the owned @c batch_entry records
   */
  [[nodiscard]] std::span<batch_entry const> batches() const noexcept { return _batches; }

  /**
   * @brief Returns the exact sum of @c batch_entry::rows across all certified batches.
   *
   * @return Total row count across the certified build input
   */
  [[nodiscard]] std::size_t total_rows() const noexcept { return _total_rows; }

  /**
   * @brief Returns the stable index of @p batch_id in @c batches(), or @c std::nullopt when absent.
   *
   * @param[in] batch_id Original @c cucascade::data_batch identifier to look up
   * @return 0-based index into @c batches(), or @c std::nullopt if no entry has @p batch_id
   */
  [[nodiscard]] std::optional<std::size_t> index_of(std::uint64_t batch_id) const noexcept;

  /**
   * @brief Returns the @c batch_entry for @p batch_id, or @c nullptr when absent.
   *
   * @param[in] batch_id Original @c cucascade::data_batch identifier to look up
   * @return Pointer to the matching @c batch_entry, or @c nullptr if absent
   */
  [[nodiscard]] batch_entry const* find(std::uint64_t batch_id) const noexcept;

  /**
   * @brief Returns the common @c cudf::data_type at top-level column @p ordinal across all batches.
   *
   * @param[in] ordinal 0-based top-level column ordinal
   * @return Common @c cudf::data_type when every certified batch contains @p ordinal with the same
   *         carrier type, or @c std::nullopt when missing or inconsistent
   */
  [[nodiscard]] std::optional<cudf::data_type> consistent_type_at(
    std::size_t ordinal) const noexcept;

  /**
   * @brief Returns the exact sum of known null counts at top-level column @p ordinal across all
   *        batches.
   *
   * @param[in] ordinal 0-based top-level column ordinal
   * @return Total null count when every certified batch contains @p ordinal with a known valid null
   *         count, or @c std::nullopt if any batch lacks @p ordinal or has an unknown null count
   */
  [[nodiscard]] std::optional<std::uint64_t> total_null_count_at(
    std::size_t ordinal) const noexcept;

 private:
  complete_build_inventory(std::vector<batch_entry> batches, std::size_t total_rows) noexcept;

  std::vector<batch_entry> _batches;
  std::size_t _total_rows{0};
};

/**
 * @brief Explicit outcome of build-input certification returned by @c build_arrival_ledger::certify
 *        and @c certify_build_input.
 *
 * Represents one of four mutually exclusive states:
 * - pending (@c is_pending): the source @c sirius_pipeline is still running; the ledger remains
 *   open and no Data Batch is claimed.
 * - already certified (@c is_already_certified): an earlier call already certified the
 *   @c build_arrival_ledger; no decline is attributed.
 * - declined (@c is_declined): certification failed with a specific @c build_input_decline_reason.
 * - certified (@c is_certified): holds the owned @c complete_build_inventory.
 */
class build_input_certification final {
 public:
  /**
   * @brief Constructs a pending certification outcome.
   *
   * @return Pending @c build_input_certification
   */
  [[nodiscard]] static build_input_certification pending() noexcept
  {
    return build_input_certification{pending_tag{}};
  }

  /**
   * @brief Constructs an already-certified outcome for a repeat @c build_arrival_ledger::certify
   *        call.
   *
   * @return Already-certified @c build_input_certification
   */
  [[nodiscard]] static build_input_certification already_certified() noexcept
  {
    return build_input_certification{already_certified_tag{}};
  }

  /**
   * @brief Constructs a declined certification outcome carrying @p reason.
   *
   * @param[in] reason Specific reason certification was declined
   * @return Declined @c build_input_certification
   */
  [[nodiscard]] static build_input_certification declined(
    build_input_decline_reason reason) noexcept
  {
    return build_input_certification{reason};
  }

  /**
   * @brief Constructs a certified outcome owning @p inventory.
   *
   * @param[in] inventory Certified @c complete_build_inventory to transfer into this outcome
   * @return Certified @c build_input_certification
   */
  [[nodiscard]] static build_input_certification certified(
    complete_build_inventory inventory) noexcept
  {
    return build_input_certification{std::move(inventory)};
  }

  build_input_certification(build_input_certification const&)                = delete;
  build_input_certification& operator=(build_input_certification const&)     = delete;
  build_input_certification(build_input_certification&&) noexcept            = default;
  build_input_certification& operator=(build_input_certification&&) noexcept = default;

  /**
   * @brief Reports whether certification is deferred while the source @c sirius_pipeline runs.
   *
   * @return @c true if pending, @c false otherwise
   */
  [[nodiscard]] bool is_pending() const noexcept
  {
    return std::holds_alternative<pending_tag>(_value);
  }

  /**
   * @brief Reports whether an earlier call already certified the @c build_arrival_ledger.
   *
   * @return @c true if already certified, @c false otherwise
   */
  [[nodiscard]] bool is_already_certified() const noexcept
  {
    return std::holds_alternative<already_certified_tag>(_value);
  }

  /**
   * @brief Reports whether certification was declined with a @c build_input_decline_reason.
   *
   * @return @c true if declined, @c false otherwise
   */
  [[nodiscard]] bool is_declined() const noexcept
  {
    return std::holds_alternative<build_input_decline_reason>(_value);
  }

  /**
   * @brief Reports whether certification succeeded and owns a @c complete_build_inventory.
   *
   * @return @c true if certified, @c false otherwise
   */
  [[nodiscard]] bool is_certified() const noexcept
  {
    return std::holds_alternative<complete_build_inventory>(_value);
  }

  /**
   * @brief Returns the @c build_input_decline_reason carried by a declined outcome.
   *
   * @pre @c is_declined() is @c true.
   *
   * @return Specific @c build_input_decline_reason for this refusal
   * @throw std::bad_variant_access if @c is_declined() is @c false
   */
  [[nodiscard]] build_input_decline_reason decline_reason() const
  {
    return std::get<build_input_decline_reason>(_value);
  }

  /**
   * @brief Returns a const reference to the owned @c complete_build_inventory.
   *
   * @pre @c is_certified() is @c true.
   *
   * @return Reference to the certified @c complete_build_inventory
   * @throw std::bad_variant_access if @c is_certified() is @c false
   */
  [[nodiscard]] complete_build_inventory const& inventory() const
  {
    return std::get<complete_build_inventory>(_value);
  }

  /**
   * @brief Consumes this outcome and moves out its owned @c complete_build_inventory.
   *
   * @pre @c is_certified() is @c true.
   *
   * @return Owned @c complete_build_inventory moved out of this outcome
   * @throw std::bad_variant_access if @c is_certified() is @c false
   */
  [[nodiscard]] complete_build_inventory take_inventory() &&
  {
    return std::move(std::get<complete_build_inventory>(_value));
  }

 private:
  struct pending_tag {};
  struct already_certified_tag {};

  explicit build_input_certification(pending_tag tag) noexcept : _value(tag) {}
  explicit build_input_certification(already_certified_tag tag) noexcept : _value(tag) {}
  explicit build_input_certification(build_input_decline_reason reason) noexcept : _value(reason) {}
  explicit build_input_certification(complete_build_inventory inventory) noexcept
    : _value(std::move(inventory))
  {
  }

  std::variant<pending_tag,
               already_certified_tag,
               build_input_decline_reason,
               complete_build_inventory>
    _value;
};

/**
 * @brief Thread-safe arrival ledger for one build publication boundary's @c MemoryBarrierType::FULL
 *        input.
 *
 * @c hash_join_partition_observer (on @c sirius_physical_partition) and
 * @c sirius_physical_build_filter record each arrival from @c on_input_batch_pushed before the
 * Data Batch becomes claimable from the input Data Repository, and certify the ledger once the
 * source @c sirius_pipeline has finished. @c record inspects each @c cucascade::data_batch through
 * a nonblocking read lock that ends before returning and never launches GPU work, restores a
 * Downgrade, or decompresses data. The first arrival failure transitions to @c status::CLOSED,
 * releases retained entries without allocating, and preserves its @c build_input_decline_reason
 * through closure and @c certify.
 *
 * After @c certify succeeds, subsequent @c certify calls return
 * @c build_input_certification::already_certified(), and @c record ignores only a late Data Batch
 * proven immediately to be a readable zero-row plain GPU table; any other late arrival throws
 * @c std::logic_error. Declined or abandoned ledgers ignore later @c record calls.
 */
class build_arrival_ledger final {
 public:
  /**
   * @brief Data Repository facts checked against recorded entries by @c certify.
   */
  struct certification {
    std::size_t repository_batches{0};  ///< Data Batches currently queued in the input Data
                                        ///< Repository
  };

  /**
   * @brief Records one arriving @c cucascade::data_batch without waiting for its data lock or
   *        accessing device memory.
   *
   * @param[in] batch Arriving Data Batch to inspect nonblockingly
   * @throw std::logic_error if the ledger was already certified and @p batch is not immediately
   *                         proven to be a readable zero-row plain GPU table
   */
  void record(cucascade::data_batch& batch);

  /**
   * @brief Certifies the recorded batches as the complete build input, at most once.
   *
   * Transitions @c status::RECORDING to @c status::CERTIFIED on success, or to @c status::CLOSED
   * on failure. A repeat call on a @c status::CERTIFIED ledger returns
   * @c build_input_certification::already_certified() without attributing a decline.
   *
   * @pre No further Data Batch can arrive: the input port uses @c MemoryBarrierType::FULL and its
   *      source @c sirius_pipeline has finished.
   *
   * @param[in] facts Data Repository batch count sampled after source @c sirius_pipeline completion
   * @return @c build_input_certification holding either the certified @c complete_build_inventory,
   *         @c build_input_certification::already_certified(), or the preserved
   *         @c build_input_decline_reason
   */
  [[nodiscard]] build_input_certification certify(certification facts) noexcept;

  /**
   * @brief Stops recording and releases retained entries without allocating.
   *
   * Transitions to @c status::CLOSED, preserves any earlier @c build_input_decline_reason, and
   * causes subsequent @c record calls to be ignored. Safe to call repeatedly.
   */
  void abandon() noexcept;

 private:
  /**
   * @brief State machine:
   * - @c RECORDING: The ledger is actively recording incoming batches.
   *   -> @c CLOSED: The ledger has been closed, either by an arrival failure, abandoning, or a
   *      failed certification.
   *   -> @c CERTIFIED: The ledger has been certified with a complete inventory.
   */
  enum class status : std::uint8_t { RECORDING, CLOSED, CERTIFIED };

  /**
   * @brief Transitions to @c status::CLOSED, preserves the first @c build_input_decline_reason,
   *        and frees retained entries without allocating.
   *
   * @pre The caller holds @c _mutex.
   *
   * @param[in] reason Decline reason to record if no earlier reason was already stored
   */
  void close_with(build_input_decline_reason reason) noexcept;

  std::mutex _mutex;
  std::vector<complete_build_inventory::batch_entry> _entries;
  std::optional<build_input_decline_reason> _decline_reason;
  status _status{status::RECORDING};
};

namespace detail {

/**
 * @brief The Bloom geometry shared by every key and every GPU of one accumulation.
 *
 * Every per-GPU partial array and every published replica has `raw_bytes` of storage. Publication
 * moves each array in chunks of `chunk_bytes`; the last chunk of an array may be shorter.
 */
struct accumulated_bloom_geometry {
  static constexpr std::size_t k_min_transfer_chunk_bytes = std::size_t{2} << 20;
  static constexpr std::size_t k_max_transfer_chunk_bytes = std::size_t{8} << 20;

  /**
   * @brief Bloom filter blocks per key.
   */
  std::size_t blocks;
  /**
   * @brief Bytes of one key's filter array, a whole number of blocks.
   */
  std::size_t raw_bytes;
  /**
   * @brief `raw_bytes` rounded up to the allocation alignment and summed over the active keys: the
   * footprint on one GPU.
   */
  std::size_t arrays_bytes;
  /**
   * @brief Transfer chunk: a multiple of the allocation alignment and at most `raw_bytes` rounded
   * up to that alignment.
   */
  std::size_t chunk_bytes;

  /**
   * @brief Number of chunks per key array.
   */
  [[nodiscard]] std::size_t chunks_per_key() const noexcept
  {
    return ::cuda::ceil_div(raw_bytes, chunk_bytes);
  }

  /**
   * @brief Sizes one Bloom array for @p total_rows keys.
   *
   * @return nullopt when there are no active keys, the arithmetic overflows, or `arrays_bytes`
   * exceeds @p cap
   */
  [[nodiscard]] static std::optional<accumulated_bloom_geometry> try_create(
    std::size_t total_rows, std::size_t active_keys, std::uint64_t cap) noexcept;
};

}  // namespace detail
}  // namespace sirius::op
