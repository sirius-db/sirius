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

#include "op/scan/iceberg_delete_set.hpp"
#include "scan_manager/preparation_ledger.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>

namespace cucascade::io {
class ioctx;
struct object_store_config;
}  // namespace cucascade::io
namespace cucascade::memory {
class memory_space;
}  // namespace cucascade::memory

namespace sirius::op::scan::lake {

class request;
class route_table;
struct scan_observer;

/// The bounds of the preparation of one build's position deletes. The defaults are provisional
/// and are used when a fragment sets none.
struct position_limits {
  /// Rows of all distinct sidecars of one build, from their verified footers.
  std::uint64_t decode_rows                   = 100'000'000;
  std::uint64_t retained_positions_per_target = 50'000'000;
  /// Per build.
  std::uint64_t retained_positions_total  = 100'000'000;
  std::uint64_t retained_bytes_per_target = std::uint64_t{512} << 20;
  std::uint64_t retained_bytes_total      = std::uint64_t{1} << 30;
  /// One sidecar's footer read.
  std::uint64_t footer_bytes = std::uint64_t{16} << 20;
  /// Reader backing across the build, including the host allocator's block rounding.
  std::uint64_t host_work_bytes = std::uint64_t{1} << 30;
  /// Admitted device bytes for decode work: a decoded chunk with its comparisons, and the
  /// positions the attempt keeps on the device until it sorts them.
  std::uint64_t device_work_bytes = std::uint64_t{1} << 30;
};

/// Observes the preparation of one attempt. It never decides an outcome.
struct preparation_observer {
  /// Distinct sidecars: opened; footer verified.
  std::atomic<std::uint64_t> sidecars_opened{0}, sidecars_validated{0};
  /// Backend read attempts for footer bodies and payloads, excluding magic and trailer.
  std::atomic<std::uint64_t> footer_reads{0}, payload_reads{0};
  /// Every reader start or open attempt, repeats and failed ones included.
  std::atomic<std::uint64_t> reader_starts{0};
  /// Payload decodes started; chunks completed.
  std::atomic<std::uint64_t> decode_starts{0}, chunks_decoded{0};
  /// Committed installations; the first claim of a split by a scan that depends on one.
  std::atomic<std::uint64_t> installs{0}, first_claims{0};
  /// What the attempt holds now: the host bytes its ledger has from the provider, and the
  /// device bytes of its reservation.
  std::atomic<std::uint64_t> live_host_bytes{0}, live_device_bytes{0};
  /// Retained position bytes (before block rounding) and measured device allocation peaks.
  std::atomic<std::uint64_t> peak_host_bytes{0}, peak_device_bytes{0};
  /// Reader workspace is temporary, separate from the retained position bytes above.
  std::atomic<std::uint64_t> live_work_bytes{0}, peak_work_bytes{0};
  /// The last-use fence, released once.
  std::atomic<std::uint64_t> fences_released{0};
  /// Callers of the preparation that found another one running: counted when such a caller
  /// begins to wait for it.
  std::atomic<std::uint64_t> waiters{0};
  /// A rendezvous after a decoded chunk; may block.
  std::function<void(std::uint64_t chunk_index)> after_chunk;
  /// On the preparing thread, immediately before the checked publication wait.
  std::function<void()> before_final_wait;
};

/// What the preparation of a fragment is given beside its declarations.
struct preparation_options {
  position_limits limits;
  std::shared_ptr<preparation_observer> observer;  ///< May be null.
  /// The caller's stop for the preparation. The default never stops.
  std::stop_token stop;
  /// Where the preparation reserves the host bytes it keeps. Null: the host's own provider.
  std::shared_ptr<scan_manager::reservation_provider> provider;
  /// For tests: the read of this chunk fails as an I/O error.
  std::optional<std::uint64_t> fail_read_at;
};

/**
 * @brief The visibility of the files of the declared scans of one build
 *
 * A build that lists a position delete declares its scans with one of these. It is empty until
 * the preparation of the build has verified every sidecar; then the sets of all its scans are
 * installed together, one per path a scan reads, the empty ones included. A scan takes its sets
 * when it first hands out work, and finds none when the preparation has not installed them.
 */
class position_visibility {
 public:
  using scan_sets = std::unordered_map<std::int64_t, std::shared_ptr<iceberg_delete_sets const>>;

  /// The sets of the scan that was declared under @p scan_id: null until they are installed,
  /// and for a scan the build does not have.
  [[nodiscard]] std::shared_ptr<iceberg_delete_sets const> sets_of(std::int64_t scan_id) const;
  /// Installs the sets of every scan of the build. Once: a second call changes nothing.
  void install(scan_sets sets);
  [[nodiscard]] bool installed() const;
  /// Tells the observer of the build's preparation that a scan claimed its first split.
  void note_first_claim() const noexcept;
  void observe(std::shared_ptr<preparation_observer> observer);

 private:
  mutable std::mutex _mutex;
  bool _installed = false;
  scan_sets _sets;
  std::shared_ptr<preparation_observer> _observer;
};

/// The last-use fence of an attempt: what the attempt reserved is given back only after every
/// use that was taken of it has been returned.
class preparation_fence {
 public:
  preparation_fence();
  /// A use of the attempt's resources. The fence waits for the returned object to be dropped.
  [[nodiscard]] std::shared_ptr<void> hold();
  /// Returns when no use is outstanding.
  void wait() const;

 private:
  struct state;
  std::shared_ptr<state> _state;
};

/// What the preparation takes from the engine it runs in.
struct preparation_environment {
  /// The I/O context of a declared location: with a route's configuration, a context of that
  /// store; without one, the local backend of the pathname. Null when no backend serves it.
  std::function<std::shared_ptr<cucascade::io::ioctx>(
    cucascade::io::object_store_config const* route, std::string_view local_path)>
    io_context;
  /// Backs the reader workspace even when a test overrides the retained-position provider.
  scan_manager::reservation_provider* provider = nullptr;
  /// The host space for reader work and retained positions.
  std::optional<scan_manager::memory_space_id> host_space;
  /// The device space for path matching, sorting and deduplication.
  cucascade::memory::memory_space* device_space = nullptr;
};

/// One declared scan of a build, as its preparation reads it.
struct prepared_scan {
  std::int64_t scan_id = -1;  ///< The id it was declared under on its connection.
  std::shared_ptr<request const> value;
  std::shared_ptr<scan_observer> observer;  ///< May be null.
};

/// The path a scan reads a declared file by: the pathname of a local file, and the location of
/// a remote one with its scheme in lower case. The lowering of a scan and the preparation of
/// its deletes name a file by it.
[[nodiscard]] std::string read_path_of(route_table const& routes, std::string const& location);

/**
 * @brief Prepares the position deletes of the declared scans of one build
 *
 * Reads every distinct sidecar the scans list, once: opens it through its route and checks its
 * size and version, its leading and trailing magic, its footer within the bound, and its two
 * fields by their reserved ids and exact types, under names no other top-level field has. The
 * footer body is read only if it fits beside the serialized footers already kept. When
 * all footers are verified, their row counts and sizes are checked against the limits; nothing
 * is decoded before that. The reader stages one row group at a time for device selection.
 * A row applies to a file only when that file lists the sidecar
 * and the row's path equals the file's delete key byte for byte; every other row is ignored.
 * The positions of a file are sorted, deduplicated and copied into host memory that the
 * attempt's ledger charged.
 *
 * After the last stop check, publication waits for all uses of @p fence, a successful stream
 * join and release of the device reservation. All scans are installed together, empty sets
 * included. Failure publishes nothing. Cleanup keeps the original cause; it cannot recycle
 * transfer storage or a stream if completion is still unknown.
 *
 * It holds no lock of a connection and no transaction. Two files of a scan that lists a
 * delete are not read by one path: a declaration refuses such a request.
 *
 * @throws lake_scan_error in phase preparation. Nothing is installed then.
 */
void prepare_positions(std::span<prepared_scan const> scans,
                       std::shared_ptr<route_table const> const& routes,
                       preparation_options const& options,
                       preparation_fence const& fence,
                       preparation_environment const& environment,
                       position_visibility& visibility);

}  // namespace sirius::op::scan::lake
