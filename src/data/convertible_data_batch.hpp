/*
 * Copyright 2025, Sirius Contributors.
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

#include "compression/compressed_disk_representation.hpp"
#include "compression/compressed_representation.hpp"
#include "compression/spill_compression.hpp"
#include "data/convertible_data.hpp"
#include "data/sirius_converter_registry.hpp"
#include "data/spill_io_stats.hpp"
#include "log/logging.hpp"
#include "telemetry/data_batch_events.hpp"

#include <cuda/stream>

#include <absl/cleanup/cleanup.h>
#include <cucascade/cuda/event.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sirius {

/**
 * @brief Concrete convertible_data wrapping a cucascade::data_batch.
 *
 * Implements the RAII mutable lock / convert / auto-release pattern for a single
 * data_batch. Acquires mutable_data_batch via to_mutable() (blocking) or
 * try_to_mutable() (non-blocking), calls convert_to on the accessor, and relies on
 * the mutable_data_batch destructor to restore the batch to idle on all exit paths
 * (success, failure, exception). No manual state save/restore is needed.
 */
class convertible_data_batch : public convertible_data {
 public:
  /**
   * @brief Construct from a shared_ptr to a cucascade data_batch.
   * @param batch        The data batch to wrap (shared ownership retained).
   * @param source_space When non-null, convert() only moves the batch while it is still in this
   *                     space -- the space it was picked to relieve. The batch may have moved
   *                     since (e.g. spilled and upgraded on another GPU), and converting it with
   *                     the caller's stream, which belongs to the original device, would then
   *                     fail inside cuCascade ("stream belongs to CUDA device N but this
   *                     representation's memory lives on device M"). Leave null to allow
   *                     conversion from any space.
   * @param spill_source The query-graph edge the batch is held for, which spill compression
   *                     keys per-column state by; unknown when empty.
   */
  explicit convertible_data_batch(
    std::shared_ptr<cucascade::data_batch> batch,
    cucascade::memory::memory_space const* source_space   = nullptr,
    std::optional<compression::spill_source> spill_source = std::nullopt)
    : _batch(std::move(batch)), _source_space(source_space), _spill_source(spill_source)
  {
  }

  /**
   * @brief Whether a batch currently in @p cur_space is one this conversion should move.
   *
   * False once a source-bound batch has left its source space, or when it already sits in a
   * target space. convertible_gpu_pipeline_task applies the same rule under a shared lock before
   * convert() re-checks it under the exclusive one.
   */
  static bool should_convert(
    cucascade::memory::memory_space const* cur_space,
    cucascade::memory::memory_space const* source_space,
    const std::vector<const cucascade::memory::memory_space*>& target_spaces)
  {
    if (source_space != nullptr && cur_space != source_space) { return false; }
    return std::find(target_spaces.begin(), target_spaces.end(), cur_space) == target_spaces.end();
  }

  /**
   * @brief Convert this batch to reside in one of the target memory spaces.
   *
   * Acquires an exclusive (mutable) lock on the batch -- blocking if blocking=true,
   * non-blocking if blocking=false. Iterates target_spaces in order, requesting a
   * reservation in each via the reservation manager. On the first successful reservation
   * the batch is converted via convert_to on the mutable accessor. The mutable_data_batch
   * RAII destructor automatically restores the batch to idle on all exit paths.
   *
   * @param target_spaces  Candidate memory spaces to convert into (tried in order).
   * @param stream         CUDA stream for asynchronous memory operations.
   * @param res_mgr        Reservation manager for acquiring memory in the target space.
   * @param blocking       When true, uses to_mutable() (blocks until exclusive lock acquired).
   *                       When false, uses try_to_mutable() (returns nullopt immediately if
   *                       the lock is unavailable).
   * @return A vector of bytes converted per target space index on success, or nullopt if
   *         no conversion occurred.
   */
  std::optional<std::vector<std::size_t>> convert(
    const std::vector<const cucascade::memory::memory_space*>& target_spaces,
    ::cuda::stream_ref stream,
    sirius::memory::sirius_memory_reservation_manager& res_mgr,
    bool blocking) override
  {
    std::optional<cucascade::mutable_data_batch> mut_opt;
    if (blocking) {
      mut_opt.emplace(_batch->to_mutable());
    } else {
      mut_opt = _batch->try_to_mutable();
      if (!mut_opt) { return std::nullopt; }
    }
    auto& mut = *mut_opt;

    auto cur_space = mut.get_memory_space();
    if (!should_convert(cur_space, _source_space, target_spaces)) { return std::nullopt; }

    // A batch going to the GPU needs room for its decoded form, which for a compressed
    // batch is larger than what it occupies now.
    auto const data_size = [&] {
      auto const* data = mut.get_data();
      auto const going_to_gpu =
        !target_spaces.empty() && target_spaces.front()->get_tier() == cucascade::memory::Tier::GPU;
      return going_to_gpu ? data->get_uncompressed_data_size_in_bytes() : data->get_size_in_bytes();
    }();

    for (std::size_t idx = 0; idx < target_spaces.size(); ++idx) {
      const auto* space = target_spaces[idx];
      auto* mem_space   = res_mgr.get_memory_space(space->get_tier(), space->get_id().device_id);
      if (!mem_space) { continue; }

      // Non-blocking reservation
      auto reservation = mem_space->make_reservation_or_null(data_size);
      if (!reservation) { continue; }

      if (cudaEvent_t const writer_event = mut.get_data()->get_writer_event();
          writer_event != nullptr) {
        cucascade::cuda::cuda_event_view{writer_event}.wait(stream);
      } else if (cur_space != nullptr && cur_space->get_tier() == cucascade::memory::Tier::GPU) {
        throw std::logic_error("GPU batch must have a writer event before conversion");
      }

      // When downgrading off the GPU, rebind the source buffers' deallocation stream to this
      // downgrade stream so that when the conversion below frees the GPU representation, the
      // free lands on the active (downgrade) stream rather than the stream the data was
      // originally produced on. We hold the exclusive (mutable) lock here, and convert_to()
      // synchronizes `stream` after the D2H copy and before destroying the source
      // representation, so the free is correctly ordered. No-op for non-GPU-table sources.
      if (cur_space != nullptr && cur_space->get_tier() == cucascade::memory::Tier::GPU) {
        rebind_or_mark_lost(mut, stream);
      }

      auto& converter_registry = sirius::converter_registry::get();

      // What the batch holds where it is, for the spill counters.
      auto const source_tier  = mut.get_data()->get_current_tier();
      auto const source_bytes = mut.get_data()->get_size_in_bytes();
      auto const from_gpu_table =
        dynamic_cast<cucascade::gpu_table_representation const*>(mut.get_data()) != nullptr;
      auto const from_compressed = is_simpatico_compressed_representation(mut.get_data());
      auto const started         = std::chrono::steady_clock::now();

      switch (space->get_tier()) {
        case cucascade::memory::Tier::GPU:
          mut.convert_to<cucascade::gpu_table_representation>(
            converter_registry, *reservation, stream);
          spill::io_stats::get().record_reload(source_tier,
                                               source_bytes,
                                               mut.get_data()->get_size_in_bytes(),
                                               spill::micros_since(started),
                                               from_compressed);
          break;
        case cucascade::memory::Tier::HOST:
          if (try_spill_compressed<compressed_host_representation>(mut, *reservation, stream)) {
            break;
          }
          // A compressed batch has no raw host form to fall back to.
          if (is_simpatico_compressed_representation(mut.get_data())) { continue; }
          mut.convert_to<cucascade::host_data_representation>(
            converter_registry, *reservation, stream);
          break;
        case cucascade::memory::Tier::DISK:
          if (dynamic_cast<compressed_host_representation const*>(mut.get_data()) != nullptr) {
            // Already compressed: write it out as is.
            mut.convert_to<compressed_disk_representation>(
              converter_registry, *reservation, stream);
            break;
          }
          if (try_spill_compressed<compressed_disk_representation>(mut, *reservation, stream)) {
            break;
          }
          if (is_simpatico_compressed_representation(mut.get_data())) { continue; }
          mut.convert_to<cucascade::disk_data_representation>(
            converter_registry, *reservation, stream);
          break;
        default: continue;
      }

      if (space->get_tier() != cucascade::memory::Tier::GPU) {
        spill::io_stats::get().record_store(
          space->get_tier(),
          source_bytes,
          mut.get_data()->get_size_in_bytes(),
          from_gpu_table && is_simpatico_compressed_representation(mut.get_data()),
          spill::micros_since(started));
      }

      // RAII: mutable_data_batch destructor releases the mutable lock and transitions back to idle
      // automatically.
      std::vector<std::size_t> bytes_per_target(target_spaces.size(), 0);
      bytes_per_target[idx] = data_size;
      return bytes_per_target;
    }
    return std::nullopt;
  }

  /**
   * @brief Get the size in bytes of this batch in the specified memory space.
   *
   * Never waits on the batch lock: a batch another thread holds exclusively counts as 0, since
   * a non-blocking convert() could not move it either and the caller sizing candidates must not
   * stall behind the holder. So 0 means the batch is elsewhere or could not be inspected.
   *
   * @param space The memory space to query.
   * @return The batch size in bytes if it resides in the given space and could be inspected,
   *         0 otherwise.
   */
  std::size_t bytes_in_space(cucascade::memory::memory_space* space) const override
  {
    auto ro = _batch->try_to_read_only();
    if (!ro) { return 0; }
    if (ro->get_memory_space() == space) { return ro->get_data()->get_size_in_bytes(); }
    return 0;
  }

 private:
  /**
   * @brief Rebind the buffers of the batch @p mut holds to @p stream.
   *
   * @throws std::exception when the rebind fails. Rebinding takes a table's columns out before it
   *         builds their new table, so a failure part way through loses them: the batch then
   *         holds a compression::lost_spill_representation rather than a table missing columns.
   */
  static void rebind_or_mark_lost(cucascade::mutable_data_batch& mut, ::cuda::stream_ref stream)
  {
    auto* const table = dynamic_cast<cucascade::gpu_table_representation*>(mut.get_data());
    if (table == nullptr) {
      mut.rebind_stream(stream);
      return;
    }
    auto const columns = table->get_table_view().num_columns();
    // Allocated up front: once the rebind has taken the columns, failing to allocate it would
    // leave the batch holding a table without them.
    auto lost = std::make_unique<compression::lost_spill_representation>(table->get_memory_space());
    try {
      mut.rebind_stream(stream);
    } catch (std::exception const& e) {
      if (table->get_table_view().num_columns() != columns) {
        auto& installed = *lost;
        mut.set_data(std::move(lost));
        SIRIUS_LOG_ERROR("[spill] batch lost rebinding it to the spill stream: {}", e.what());
        try {
          installed.set_what(e.what());
        } catch (std::bad_alloc const&) {
        }
      }
      throw;
    }
  }

  /**
   * @brief Spill a GPU batch in its Simpatico-compressed form, when spill compression
   *        applies to it.
   *
   * @return true when the batch now holds a @p Compressed representation; false when
   *         it was not a candidate, the encode declined, or the encode or the store of the
   *         compressed form failed, in which case the batch holds its table, as before or
   *         rebuilt by a spill that had freed it, and the caller spills it uncompressed.
   * @throws std::exception when a spill that had freed the batch's columns failed and could not
   *         rebuild them; the batch then holds a compression::lost_spill_representation.
   */
  template <typename Compressed>
  bool try_spill_compressed(cucascade::mutable_data_batch& mut,
                            cucascade::memory::reservation& reservation,
                            ::cuda::stream_ref stream) const
  {
    auto* data = mut.get_data();
    if (dynamic_cast<cucascade::gpu_table_representation*>(data) == nullptr ||
        !compression::spill_compression_applies(data->get_size_in_bytes())) {
      return false;
    }
    auto const bytes   = data->get_size_in_bytes();
    auto const started = std::chrono::steady_clock::now();
    auto& space        = data->get_memory_space();
    // Made before the spill may free the batch's columns: every way out after that installs a
    // readable representation, this one when nothing else got installed.
    auto lost = std::make_unique<compression::lost_spill_representation>(space);
    telemetry::batch_in_transit(mut.get_batch_id(), *data, reservation.get_memory_space());
    // Holding the batch exclusively, the spill may free its columns as they encode. So the
    // result is installed here: until then the batch may hold nothing that convert_to's
    // completion probe could read.
    return compression::scoped_spill_release::run(mut, [&](auto& release) -> bool {
      absl::Cleanup const keep_readable = [&] {
        if (release.released() && lost) { release.set_data(std::move(lost)); }
      };
      try {
        compression::scoped_spill_source const source(_spill_source);
        auto converted =
          sirius::converter_registry::get().convert<Compressed>(*data, reservation, stream);
        stream.sync();
        release.set_data(std::move(converted));
        lost.reset();
        return true;
      } catch (std::exception const& e) {
        if (!release.released()) {
          SIRIUS_LOG_DEBUG("[spill_compression] spilling uncompressed: {}", e.what());
          telemetry::batch_stationary(release.batch_id(), *data);
          record_uncompressed_fallback(e, bytes, started);
          return false;
        }
        if (auto table = release.restored()) {
          SIRIUS_LOG_WARN("[spill_compression] {}; spilling the restored batch uncompressed",
                          e.what());
          release.set_data(
            std::make_unique<cucascade::gpu_table_representation>(std::move(table), space, stream));
          lost.reset();
          record_uncompressed_fallback(e, bytes, started);
          return false;
        }
        SIRIUS_LOG_ERROR("[spill_compression] batch lost: {}", e.what());
        lost->set_what(e.what());
        throw;
      }
    });
  }

  /// Counts a batch spilled uncompressed after its compressed spill gave up with @p e. A decline
  /// is counted with its reason; the converter counted a failure where it happened.
  static void record_uncompressed_fallback(std::exception const& e,
                                           std::size_t bytes,
                                           std::chrono::steady_clock::time_point started)
  {
    if (auto const* declined = dynamic_cast<compression::spill_compression_declined const*>(&e)) {
      spill::io_stats::get().record_uncompressed_fallback(
        declined->outcome(), bytes, spill::micros_since(started));
    } else {
      spill::io_stats::get().record_uncompressed_fallback(bytes, spill::micros_since(started));
    }
  }

  std::shared_ptr<cucascade::data_batch> _batch;
  /// Non-owning; null converts the batch from any space.
  cucascade::memory::memory_space const* _source_space{nullptr};
  std::optional<compression::spill_source> _spill_source;
};

/**
 * @brief Concrete convertible_data_provider wrapping a cucascade::shared_data_repository.
 *
 * Iterates partitions and batches within a shared_data_repository, filtering by idle
 * state and matching memory_space. The default iteration order is last-to-first
 * (back-to-front) for both partitions and batches, matching the downgrade eviction
 * pattern of preferring the most recently added data.
 * Only batches in batch_state::idle are considered.
 */
class convertible_data_batch_provider : public convertible_data_provider {
 public:
  /**
   * @brief Construct from a raw pointer to a shared_data_repository.
   * @param repo  The repository to iterate (non-owning; caller ensures lifetime).
   * @param query The query @p repo belongs to, when known; its batches then carry their
   *              spill_source.
   */
  explicit convertible_data_batch_provider(cucascade::shared_data_repository* repo,
                                           std::optional<query_id_t> query = std::nullopt)
    : _repo(repo), _query(query)
  {
  }

  /**
   * @brief Get the next convertible batch matching the given memory space.
   *
   * Iterates partitions and batches. When front_to_back is false (the typical
   * downgrade use case), iterates from last partition to first, and within each
   * partition from last batch to first. Returns the first batch that is idle and
   * resides in the requested memory space.
   *
   * @param space           The memory space to filter by.
   * @param front_to_back   Iteration direction.
   * @return A convertible_data_batch wrapping the matching batch, or nullptr.
   */
  std::unique_ptr<convertible_data> get_next_convertible(cucascade::memory::memory_space* space,
                                                         bool front_to_back) override
  {
    auto num_parts = _repo->num_partitions();
    if (num_parts == 0) { return nullptr; }

    if (front_to_back) {
      for (std::size_t p = 0; p < num_parts; ++p) {
        auto batch_ids = _repo->get_batch_ids(p);
        for (std::size_t i = 0; i < batch_ids.size(); ++i) {
          auto result = try_get_batch(batch_ids[i], p, space);
          if (result) { return result; }
        }
      }
    } else {
      for (std::size_t p = num_parts; p > 0; --p) {
        auto batch_ids = _repo->get_batch_ids(p - 1);
        for (std::size_t i = batch_ids.size(); i > 0; --i) {
          auto result = try_get_batch(batch_ids[i - 1], p - 1, space);
          if (result) { return result; }
        }
      }
    }

    return nullptr;
  }

  /**
   * @brief Get all convertible batches matching the given memory space.
   *
   * Same iteration order as get_next_convertible but collects all matching batches.
   *
   * @param space             The memory space to filter by.
   * @param front_to_back     Iteration direction.
   * @param ignore_subscribed When true (default), skip batches that have been subscribed to by a
   * task
   * @return A vector of convertible_data_batch instances (may be empty).
   */
  std::vector<std::unique_ptr<convertible_data>> get_all_convertible(
    cucascade::memory::memory_space* space,
    bool front_to_back,
    bool ignore_subscribed = true) override
  {
    std::vector<std::unique_ptr<convertible_data>> results;
    auto num_parts = _repo->num_partitions();
    if (num_parts == 0) { return results; }

    if (front_to_back) {
      for (std::size_t p = 0; p < num_parts; ++p) {
        auto batch_ids = _repo->get_batch_ids(p);
        for (std::size_t i = 0; i < batch_ids.size(); ++i) {
          auto result = try_get_batch(batch_ids[i], p, space, ignore_subscribed);
          if (result) { results.push_back(std::move(result)); }
        }
      }
    } else {
      for (std::size_t p = num_parts; p > 0; --p) {
        auto batch_ids = _repo->get_batch_ids(p - 1);
        for (std::size_t i = batch_ids.size(); i > 0; --i) {
          auto result = try_get_batch(batch_ids[i - 1], p - 1, space, ignore_subscribed);
          if (result) { results.push_back(std::move(result)); }
        }
      }
    }

    return results;
  }

  /**
   * @brief Get the total byte size of all batches in the given memory space.
   *
   * Iterates all partitions front-to-back, summing bytes for batches residing
   * in the specified space. Accesses batch data via to_read_only() as required
   * by the new cucascade API.
   *
   * @param space The memory space to query.
   * @return Total size in bytes.
   */
  std::size_t get_bytes_in_space(cucascade::memory::memory_space* space) const
  {
    std::size_t total = 0;
    auto num_parts    = _repo->num_partitions();

    for (std::size_t p = 0; p < num_parts; ++p) {
      auto batch_ids = _repo->get_batch_ids(p);
      for (auto batch_id : batch_ids) {
        auto batch = _repo->get_data_batch_by_id(batch_id, p);
        if (!batch) { continue; }
        auto ro = batch->to_read_only();
        if (ro.get_memory_space() == space) { total += ro.get_data()->get_size_in_bytes(); }
      }
    }

    return total;
  }

 private:
  /**
   * @brief Try to get a matching batch by id, checking idle state and memory space.
   *
   * Only considers batches in batch_state::idle. Accesses the memory space via
   * to_read_only() as required by the new cucascade API (get_memory_space() is
   * private on idle data_batch).
   *
   * @param batch_id          The batch ID to retrieve.
   * @param partition_idx     The partition containing the batch.
   * @param space             The target memory space to match.
   * @param ignore_subscribed When true (default), skip batches that have been subscribed to by a
   * task.
   * @return A convertible_data_batch if the batch matches, nullptr otherwise.
   */
  std::unique_ptr<convertible_data> try_get_batch(uint64_t batch_id,
                                                  std::size_t partition_idx,
                                                  cucascade::memory::memory_space* space,
                                                  bool ignore_subscribed = true) const
  {
    auto batch = _repo->get_data_batch_by_id(batch_id, partition_idx);
    if (!batch) { return nullptr; }

    // A subscribed batch is being held by a task (queued or preparing); skip it so we don't
    // downgrade data a task is about to use.
    if (ignore_subscribed && batch->get_subscriber_count() > 0) { return nullptr; }

    if (batch->get_state() != cucascade::batch_state::idle) { return nullptr; }

    auto ro = batch->try_to_read_only();
    if (!ro) { return nullptr; }
    if (ro->get_memory_space() == space) {
      std::optional<compression::spill_source> source;
      if (_query) { source = compression::spill_source{*_query, _repo}; }
      return std::make_unique<convertible_data_batch>(std::move(batch), space, source);
    }

    return nullptr;
  }

  cucascade::shared_data_repository* _repo;
  std::optional<query_id_t> _query;
};

}  // namespace sirius
