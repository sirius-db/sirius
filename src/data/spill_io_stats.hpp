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

#include <cucascade/memory/common.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>

namespace sirius::spill {

/// Why the encoder declined a batch that qualified for spill compression.
enum class encode_outcome : std::uint8_t {
  no_headroom,   ///< the encoder's GPU headroom, or its pinned staging, could not be reserved
  tracker_busy,  ///< the headroom was reserved, but the tracker already held a reservation
  small_saving,  ///< the compressed form saved too little, no column compresses, or one cannot be
                 ///< recorded
};

/// A copy of the counters of io_stats.
struct io_totals {
  [[nodiscard]] bool operator==(io_totals const&) const = default;

  // Batches moved down a tier. "stored" is what the target tier holds (the file size for the
  // disk tier), "source" what the batch occupied in the tier it left. For the host tier "stored"
  // is the data size of the representation: the host pool holds more, as it rounds every batch
  // up to whole blocks. "micros" is the wall time of the conversions, with an attempt at
  // compression that was given up. Every batch is counted, where the downgrade executor's
  // request lines count a queued task once per target tier, however many of its batches moved.
  std::uint64_t to_host_batches{0};
  std::uint64_t to_host_source_bytes{0};
  std::uint64_t to_host_stored_bytes{0};
  std::uint64_t to_host_micros{0};
  std::uint64_t to_disk_batches{0};
  std::uint64_t to_disk_source_bytes{0};
  std::uint64_t to_disk_stored_bytes{0};
  std::uint64_t to_disk_micros{0};
  // GPU batches stored compressed: their device size and their compressed size.
  std::uint64_t compressed_batches{0};
  std::uint64_t compressed_input_bytes{0};
  std::uint64_t compressed_output_bytes{0};
  std::uint64_t compress_micros{0};  ///< their part of to_host_micros and to_disk_micros
  // A compression attempt can end in a decline, an encode failure, or a failed store of
  // the compressed batch. Each fallback counts the source bytes before the uncompressed
  // write starts. If that write fails, a retry can count the same bytes again.
  std::uint64_t declined_no_headroom{0};
  std::uint64_t declined_tracker_busy{0};
  std::uint64_t declined_small_saving{0};
  std::uint64_t encode_failed{0};
  std::uint64_t compressed_store_failed{0};
  std::uint64_t uncompressed_fallback_bytes{0};
  std::uint64_t fallback_micros{0};  ///< wall time of the attempts that were given up
  // Reserved attempts include declines and failures. Sum each attempt's reservation and
  // peak demand (live bytes plus the next request, even if rejected). Count attempts whose
  // demand exceeded their reservation. A zero spill_encode_reserve_fraction disables reservations.
  std::uint64_t encodes{0};
  std::uint64_t encode_reserved_bytes{0};
  std::uint64_t encode_peak_demand_bytes{0};
  std::uint64_t encodes_over_reservation{0};
  // Batches the exchange received into host memory because no GPU reservation was free. No
  // downgrade stored them, and they are read from host like the batches a downgrade stored.
  std::uint64_t exchange_to_host_batches{0};
  std::uint64_t exchange_to_host_stored_bytes{0};
  // Whole batches converted back to the GPU tier: the bytes read from the tier they were in
  // and the device bytes they decoded to. Every host or disk batch that lock_and_prepare_batch
  // or an all-gather brings to the GPU is counted, whatever put it there.
  std::uint64_t from_host_batches{0};
  std::uint64_t from_host_stored_bytes{0};
  std::uint64_t from_host_device_bytes{0};
  std::uint64_t from_host_micros{0};
  std::uint64_t from_disk_batches{0};
  std::uint64_t from_disk_stored_bytes{0};
  std::uint64_t from_disk_device_bytes{0};
  std::uint64_t from_disk_micros{0};
  // The part of the two above that was stored compressed and decoded on the way.
  std::uint64_t from_host_compressed_batches{0};
  std::uint64_t from_host_compressed_stored_bytes{0};
  std::uint64_t from_host_compressed_micros{0};
  std::uint64_t from_disk_compressed_batches{0};
  std::uint64_t from_disk_compressed_stored_bytes{0};
  std::uint64_t from_disk_compressed_micros{0};
  // Compressed payloads a row-range reader copied whole to the device.
  std::uint64_t payload_host_loads{0};
  std::uint64_t payload_host_bytes{0};
  std::uint64_t payload_disk_loads{0};
  std::uint64_t payload_disk_bytes{0};
};

/**
 * @brief Process-wide counters of what spilling stores and reads back.
 *
 * The downgrade executor's request lines count the bytes a downgrade frees in the tier it
 * relieves, which for a compressed batch is not what reaches the host pool or the disk, and
 * nothing else counts a batch that is converted back to the GPU. These counters record both
 * sides in stored bytes. SiriusContext takes them at the end of every execution window (a query,
 * a pin_table, a streaming fragment), even when cleanup fails. This resets the counters.
 * With INFO enabled, a nonempty interval emits one [spill_io] line.
 *
 * The counters belong to the process, not to a query: a line holds what moved since the window
 * end before it. With one query at a time that is the query's own traffic; with queries running
 * at the same time it is whatever any of them moved. Database instances in one process share
 * the counters too: each SiriusContext takes them at its own window ends and prints the line
 * under its own instance= key, so a line of one instance holds the traffic of the others.
 *
 * Counted are the conversions of convertible_data_batch::convert, which the downgrade
 * executor runs, the conversion to the GPU in lock_and_prepare_batch, the batches the exchange
 * lands in host memory, the copies to the GPU an all-gather makes of the tables it holds off
 * the GPU, and the compressed payloads a row-range reader copies whole to the device. Not
 * counted are the conversions to the GPU that a scan makes of its own input and that the memory
 * prefetcher makes ahead of a scan: a batch they bring back is missing on the read side. Row
 * ranges the windowed merge reads in place are not counted here either: the merge reports them
 * in its own statistics (refill_bytes_*).
 *
 * The read side is not limited to what the write side stored. from_host_* holds the batches
 * of to_host_* and exchange_to_host_* that were read back, and also host batches that nothing
 * counted when they were made (the conversion to a HOST space in lock_and_prepare_batch, a
 * vector search result, a scan's batch held in host memory).
 *
 * Thread-safe; every counter is a relaxed atomic, so a snapshot taken while batches move is
 * not a consistent cut.
 */
class io_stats {
 public:
  [[nodiscard]] static io_stats& get() noexcept;

  /// A batch moved to @p target (HOST or DISK) in @p micros: it occupied @p source_bytes where
  /// it was and occupies @p stored_bytes there. @p compressed_from_gpu marks a GPU batch stored
  /// compressed, whose @p micros are the encode and the store.
  void record_store(cucascade::memory::Tier target,
                    std::size_t source_bytes,
                    std::size_t stored_bytes,
                    bool compressed_from_gpu,
                    std::uint64_t micros = 0) noexcept;

  /// Count @p bytes before trying the uncompressed write. The encoder declined the batch
  /// for @p reason after @p micros.
  void record_uncompressed_fallback(encode_outcome reason,
                                    std::size_t bytes,
                                    std::uint64_t micros = 0) noexcept;

  /// The same after an attempt that failed. The failure is counted where it happens, by
  /// record_encode_failure or record_compressed_store_failure, since the caller of a conversion
  /// cannot tell the two apart.
  void record_uncompressed_fallback(std::size_t bytes, std::uint64_t micros = 0) noexcept;

  /// The encoder threw (out of device memory, in practice).
  void record_encode_failure() noexcept;

  /// A batch was encoded and its compressed form could not be stored.
  void record_compressed_store_failure() noexcept;

  /// Record one reserved encode's peak GPU memory demand, including rejected requests.
  void record_encode(std::size_t reserved_bytes, std::size_t peak_demand_bytes) noexcept;

  /// The exchange received a batch into host memory, where it occupies @p stored_bytes.
  void record_exchange_landing(std::size_t stored_bytes) noexcept;

  /// A whole batch held in @p source (HOST or DISK) as @p stored_bytes was converted to a GPU
  /// table of @p device_bytes, in @p micros. @p compressed marks a batch that was decoded.
  void record_reload(cucascade::memory::Tier source,
                     std::size_t stored_bytes,
                     std::size_t device_bytes,
                     std::uint64_t micros = 0,
                     bool compressed      = false) noexcept;

  /// A row-range reader copied a compressed payload of @p bytes from @p source to the device.
  void record_payload_load(cucascade::memory::Tier source, std::size_t bytes) noexcept;

  [[nodiscard]] io_totals snapshot() const noexcept;

  /// The counters as they were, set back to zero.
  io_totals take() noexcept;

 private:
  io_stats() = default;

  struct counters {
    std::atomic<std::uint64_t> to_host_batches{0};
    std::atomic<std::uint64_t> to_host_source_bytes{0};
    std::atomic<std::uint64_t> to_host_stored_bytes{0};
    std::atomic<std::uint64_t> to_host_micros{0};
    std::atomic<std::uint64_t> to_disk_batches{0};
    std::atomic<std::uint64_t> to_disk_source_bytes{0};
    std::atomic<std::uint64_t> to_disk_stored_bytes{0};
    std::atomic<std::uint64_t> to_disk_micros{0};
    std::atomic<std::uint64_t> compressed_batches{0};
    std::atomic<std::uint64_t> compressed_input_bytes{0};
    std::atomic<std::uint64_t> compressed_output_bytes{0};
    std::atomic<std::uint64_t> compress_micros{0};
    std::atomic<std::uint64_t> declined_no_headroom{0};
    std::atomic<std::uint64_t> declined_tracker_busy{0};
    std::atomic<std::uint64_t> declined_small_saving{0};
    std::atomic<std::uint64_t> encode_failed{0};
    std::atomic<std::uint64_t> compressed_store_failed{0};
    std::atomic<std::uint64_t> uncompressed_fallback_bytes{0};
    std::atomic<std::uint64_t> fallback_micros{0};
    std::atomic<std::uint64_t> encodes{0};
    std::atomic<std::uint64_t> encode_reserved_bytes{0};
    std::atomic<std::uint64_t> encode_peak_demand_bytes{0};
    std::atomic<std::uint64_t> encodes_over_reservation{0};
    std::atomic<std::uint64_t> exchange_to_host_batches{0};
    std::atomic<std::uint64_t> exchange_to_host_stored_bytes{0};
    std::atomic<std::uint64_t> from_host_batches{0};
    std::atomic<std::uint64_t> from_host_stored_bytes{0};
    std::atomic<std::uint64_t> from_host_device_bytes{0};
    std::atomic<std::uint64_t> from_host_micros{0};
    std::atomic<std::uint64_t> from_disk_batches{0};
    std::atomic<std::uint64_t> from_disk_stored_bytes{0};
    std::atomic<std::uint64_t> from_disk_device_bytes{0};
    std::atomic<std::uint64_t> from_disk_micros{0};
    std::atomic<std::uint64_t> from_host_compressed_batches{0};
    std::atomic<std::uint64_t> from_host_compressed_stored_bytes{0};
    std::atomic<std::uint64_t> from_host_compressed_micros{0};
    std::atomic<std::uint64_t> from_disk_compressed_batches{0};
    std::atomic<std::uint64_t> from_disk_compressed_stored_bytes{0};
    std::atomic<std::uint64_t> from_disk_compressed_micros{0};
    std::atomic<std::uint64_t> payload_host_loads{0};
    std::atomic<std::uint64_t> payload_host_bytes{0};
    std::atomic<std::uint64_t> payload_disk_loads{0};
    std::atomic<std::uint64_t> payload_disk_bytes{0};
  };

  template <bool Reset>
  io_totals read() noexcept;

  counters _c;
};

/// Microseconds from @p start to now, for the timed records of io_stats.
[[nodiscard]] inline std::uint64_t micros_since(
  std::chrono::steady_clock::time_point start) noexcept
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
      .count());
}

}  // namespace sirius::spill

/// Let the logger check the sink level before formatting the counters as key=value pairs.
template <>
struct std::formatter<sirius::spill::io_totals> {
  constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }
  std::format_context::iterator format(sirius::spill::io_totals const& totals,
                                       std::format_context& ctx) const;
};
