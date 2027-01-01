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

#include "data/spill_io_stats.hpp"
#include "query_id.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

#include <cuda/stream>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/representation_converter.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/**
 * Spill compression: a GPU batch the downgrade executor moves to the host or disk
 * tier is stored Simpatico-compressed instead of raw, and decoded on its way back
 * to the GPU.
 *
 * Every column gets a plan chosen from its type and a prefix sample
 * (default_spill_plan). Under per-thread allocation tracking, a batch that owns its table and
 * whose spill was granted it (scoped_spill_release) frees each column as soon as it is
 * encoded, so it stays compressed whatever its ratio, and a column whose encode fails or gets
 * no GPU headroom is stored as is, in its own buffers. Any other batch keeps the compressed form
 * only
 * when it saves enough (spill_max_compressed_fraction); otherwise, and on any failure, it
 * spills uncompressed exactly as it would with the feature off. See
 * convertible_data_batch::convert for the hook.
 */
namespace sirius {
struct compression_config;
}  // namespace sirius

namespace sirius::compression {

struct spill_compression_settings {
  /// Master switch (compression.enable_spill_compression).
  bool enabled{false};
  /// Batches smaller than this spill uncompressed: the encode's fixed costs are not
  /// worth paying for them (compression.spill_min_batch_bytes).
  std::size_t min_batch_bytes{64ULL * 1024 * 1024};
  /// Keep the compressed form only when header + payload is at most this fraction of
  /// the batch's device size, for a batch whose columns are not released as they encode
  /// (compression.spill_max_compressed_fraction).
  double max_compressed_fraction{0.75};
  /// The GPU headroom an encode reserves, as a fraction of the bytes it encodes. A batch whose
  /// columns are released as they encode reserves it for each column as the column starts,
  /// and encodes only if its largest column's could be reserved; any other batch reserves it
  /// for the whole batch. Not grantable means the batch spills uncompressed. 0 skips the check
  /// (compression.spill_encode_reserve_fraction).
  double encode_reserve_fraction{1.5};
  /// Encode the strings of a batch with a known source (spill_source) with an OnPair
  /// dictionary trained per column in the background; until one is ready, and for
  /// one-byte and low-cardinality strings, the column takes its default plan
  /// (compression.spill_onpair_strings).
  bool onpair_strings{true};
};

/// The query-graph edge a spilled batch came from: the repository holding it, within
/// its query. Keys the per-column state the spill path keeps across batches.
struct spill_source {
  query_id_t query{};
  void const* repository{nullptr};
};

/// The source of the batch the calling thread is spilling, if any.
[[nodiscard]] std::optional<spill_source> current_spill_source() noexcept;

/// Makes @p source the calling thread's current_spill_source() for its lifetime. The
/// converter signature has no room for it, and a convert runs on the calling thread.
class scoped_spill_source {
 public:
  explicit scoped_spill_source(std::optional<spill_source> source) noexcept;
  ~scoped_spill_source();
  scoped_spill_source(scoped_spill_source const&)            = delete;
  scoped_spill_source& operator=(scoped_spill_source const&) = delete;

 private:
  std::optional<spill_source> _previous;
};

/// Drop the per-column state kept for the batches @p query spilled, and their OnPair
/// dictionaries, including any still training.
void erase_spill_query_state(query_id_t query);

namespace detail {
/// Block until no OnPair dictionary is training.
void wait_for_spill_onpair_training();
/// OnPair dictionaries trained for spilled columns and still held.
[[nodiscard]] std::size_t spill_onpair_dictionaries();
}  // namespace detail

/// Install the process-wide settings. The converters run on downgrade threads with no
/// client context, so they read these rather than a session setting.
void set_spill_compression_settings(spill_compression_settings const& settings);

[[nodiscard]] spill_compression_settings get_spill_compression_settings();

/// Install the settings @p config describes (the compression section of the Sirius
/// configuration).
void apply_spill_compression_config(compression_config const& config);

/// Whether a GPU batch of @p bytes should be offered to the spill compressor.
[[nodiscard]] bool spill_compression_applies(std::size_t bytes);

/// Pinned bytes a released batch whose columns hold @p column_bytes on the device claims to
/// stage them in, before it is released.
[[nodiscard]] std::size_t spill_staging_bytes(std::vector<std::size_t> const& column_bytes);
[[nodiscard]] std::size_t spill_staging_bytes(cudf::table_view const& view,
                                              std::vector<std::size_t> const& column_bytes);

/**
 * @brief Automatic per-column plan for spilling, chosen from type and sample.
 *
 * Fixed-width columns (including decimals and chrono types) up to 8 GiB are bitpacked;
 * larger ones exceed bitpack's encode scratch and are stored as is. Integer-valued
 * columns up to 64 bits (integers, decimals, chrono types) instead use delta -> bitpack
 * or delta -> rle -> bitpack when a size estimate on a prefix sample says that saves at
 * least 10%. A string
 * column of at least 4096 rows is dictionary-encoded, with bitpacked indices, when a
 * sample of it has few distinct values and its values average more than one byte;
 * otherwise it is split into ans-coded chars and delta-bitpacked offsets. Shorter string columns
 * and every other type are stored as is.
 */
[[nodiscard]] std::string default_spill_plan(cudf::column_view const& column,
                                             ::cuda::stream_ref stream);

/**
 * @brief Automatic per-column plan for pinning, which favors plans a filtered scan can decode
 * in place.
 *
 * Like default_spill_plan, except that an integer-valued column takes delta -> rle -> bitpack
 * only when rle saves at least a quarter of the column's uncompressed size beyond bitpack or
 * delta -> bitpack, and a string column that is not dictionary-encoded keeps its chars as is
 * beside delta-bitpacked offsets.
 */
[[nodiscard]] std::string default_pin_plan(cudf::column_view const& column,
                                           ::cuda::stream_ref stream);

/// Thrown by a spill converter that chose not to compress (too small a saving, no
/// encode headroom). The caller spills the batch uncompressed instead.
class spill_compression_declined : public std::runtime_error {
 public:
  /// Every decline states its @p outcome: the spill counters count it under that reason.
  spill_compression_declined(std::string const& what, spill::encode_outcome outcome)
    : std::runtime_error(what), _outcome(outcome)
  {
  }

  /// Why the batch was not compressed, for the spill counters.
  [[nodiscard]] spill::encode_outcome outcome() const noexcept { return _outcome; }

 private:
  spill::encode_outcome _outcome;
};

/// Thrown by a spill converter that failed after it took the batch's table to free each
/// column as soon as it encoded. The table it rebuilt, if it could, is in the
/// scoped_spill_release's restored(); without one the batch's data is lost.
class spill_source_released : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/**
 * @brief Lets the spill of one GPU representation free its columns as they encode.
 *
 * The registered converters leave their source intact, as read-only batches and clone_to rely
 * on. The holder of a batch's exclusive access grants this for the representation the batch
 * holds, for the duration of run() on the calling thread. The grant holds that access until
 * run() returns, so no reader can take the batch while a spill may free its table, and installs
 * the conversion's result in the batch itself through set_data(): convert_to would show its
 * probes the batch emptied by a failed spill. Under the grant a spill takes the representation's
 * table, after which released() is true and the representation holds nothing. A failure after that
 * throws, with a table rebuilt from what it encoded and what it had not yet freed in restored()
 * when it could build one, which the caller installs in place of the representation.
 */
class scoped_spill_release {
 public:
  /// Calls @p fn with a grant for the representation @p batch holds. The grant takes @p batch's
  /// exclusive access for the call and returns it to @p batch when @p fn returns or throws, so
  /// @p fn cannot give the access up while the grant lives.
  template <typename Fn>
  static decltype(auto) run(cucascade::mutable_data_batch& batch, Fn&& fn)
  {
    scoped_spill_release grant(std::move(batch));
    struct give_back {
      cucascade::mutable_data_batch& batch;
      scoped_spill_release& grant;
      ~give_back() { batch = std::move(grant._batch); }
    } const returns_access{batch, grant};
    return std::forward<Fn>(fn)(grant);
  }

  ~scoped_spill_release();
  scoped_spill_release(scoped_spill_release const&)            = delete;
  scoped_spill_release& operator=(scoped_spill_release const&) = delete;

  /// The calling thread's grant, or null.
  [[nodiscard]] static scoped_spill_release* current() noexcept;

  [[nodiscard]] bool grants(cucascade::idata_representation const& source) const noexcept
  {
    return &source == _source;
  }

  [[nodiscard]] std::uint64_t batch_id() const { return _batch.get_batch_id(); }

  /// Installs @p data in the batch, in place of the granted representation.
  void set_data(std::unique_ptr<cucascade::idata_representation> data)
  {
    _batch.set_data(std::move(data));
  }

  /// Whether a spill took the representation's table.
  [[nodiscard]] bool released() const noexcept { return _released; }
  void set_released() noexcept { _released = true; }

  /// The table a failed spill rebuilt, or null.
  [[nodiscard]] std::unique_ptr<cudf::table> restored() noexcept { return std::move(_restored); }
  void set_restored(std::unique_ptr<cudf::table> table) noexcept { _restored = std::move(table); }

 private:
  explicit scoped_spill_release(cucascade::mutable_data_batch&& batch) noexcept;

  cucascade::mutable_data_batch _batch;
  cucascade::idata_representation const* _source;
  bool _released{false};
  std::unique_ptr<cudf::table> _restored;
  scoped_spill_release* _previous;
};

/**
 * @brief What a batch holds once a spill freed its columns and could not rebuild them: no
 *        data, and an error for whatever converts it. A reader expecting a GPU table fails
 *        its cast, so the batch's query fails instead of reading an empty table.
 */
class lost_spill_representation : public cucascade::idata_representation {
 public:
  lost_spill_representation(cucascade::memory::memory_space& space,
                            std::string what = "the spill failed")
    : cucascade::idata_representation(space), _what(std::move(what))
  {
  }

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref) const override
  {
    throw std::runtime_error("the batch was lost in a failed spill: " + _what);
  }

  [[nodiscard]] std::string const& what() const noexcept { return _what; }
  void set_what(std::string what) noexcept { _what = std::move(what); }

 private:
  std::string _what;
};

}  // namespace sirius::compression

namespace sirius {

/**
 * @brief Register the spill converters: gpu_table to compressed_host and to
 * compressed_disk, and compressed_host to compressed_disk.
 *
 * The decode side (compressed_host and compressed_disk to gpu_table) is registered
 * by register_compression_converters().
 */
void register_spill_compression_converters(cucascade::representation_converter_registry& registry);

}  // namespace sirius
