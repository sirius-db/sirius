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

#include "vss/sirius_physical_vector_join_stream.hpp"

#include "creator/task_creator.hpp"
#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cagra_index.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "cuda/vss/knn_merge.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "pipeline/batch_lock_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_rates.hpp"
#include "vss/distance_metric.hpp"
#include "vss/join_result_shaping.hpp"
#include "vss/pinned_column.hpp"
#include "vss/size_limits.hpp"
#include "vss/spilled_read.hpp"
#include "vss/staging_shortfall.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <nvtx3/nvtx3.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// A task's place under vector_join_admission: released, it makes room and asks the task creator
/// for this join's next tasks, as a streaming source does when data arrives (schedule() only
/// enqueues, so any thread may call it).
struct admission_ticket {
  explicit admission_ticket(std::shared_ptr<vector_join_admission> admission)
    : _admission(std::move(admission))
  {
  }
  admission_ticket(admission_ticket const&)            = delete;
  admission_ticket& operator=(admission_ticket const&) = delete;
  ~admission_ticket()
  {
    {
      std::lock_guard<std::mutex> lock(_admission->mutex);
      --_admission->in_flight;
    }
    try {
      if (auto p = _admission->pipeline.lock()) {
        auto* creator = p->get_task_creator();
        auto head     = p->get_source();
        if (creator != nullptr && head) { creator->schedule(head.get()); }
      }
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN("[sirius_physical_vector_join_stream] re-arming after a task: {}", e.what());
    }
  }

 private:
  std::shared_ptr<vector_join_admission> _admission;
};

/// A host-tier pin chunk as the uncompressed host table the corpus stream slices and sizes. A
/// compressed pin chunk has no per-column size to stage by, so it is refused with what to change.
cucascade::host_data_representation const& uncompressed_host_chunk(
  cucascade::idata_representation const& chunk)
{
  auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&chunk);
  if (host == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] the corpus is pinned with host compression, which "
      "the vector join cannot stream; pin it with compression => false");
  }
  return *host;
}

/// GPU-tier pin: every chunk is already device-resident, so staging hands back a view.
class gpu_pinned_chunk_source : public vector_chunk_source {
 public:
  gpu_pinned_chunk_source(const scan_manager::pinned_entry& pin,
                          const std::string& column,
                          cucascade::memory::memory_space& space)
    : _views(vss::pinned_column_chunk_views(pin, column, space))
  {
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _views.size(); }
  [[nodiscard]] bool is_streaming() const override { return false; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    return static_cast<std::size_t>(_views.at(i).size());
  }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t /*i*/) const override { return 0; }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& /*space*/,
                            ::cuda::stream_ref /*stream*/) override
  {
    return staged_vector_chunk{_views.at(i), nullptr, nullptr};
  }

 private:
  std::vector<cudf::column_view> _views;
};

/// HOST-tier pin: each chunk is copied device-side on demand through the same converter
/// the scan path uses, and freed when the caller drops the returned owner. Peak device
/// memory is therefore set by the chunks in flight, not by the corpus size.
class host_pinned_chunk_source : public vector_chunk_source {
 public:
  host_pinned_chunk_source(const scan_manager::pinned_entry& pin,
                           const std::string& column,
                           const telemetry::batch_telemetry_info& telemetry_info)
    : _pin(pin), _telemetry_info(telemetry_info)
  {
    auto const& names = _pin.cache_info.column_names();
    auto const it     = std::find(names.begin(), names.end(), column);
    if (it == names.end()) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] host-tier pin is missing "
        "column '" +
        column + "'");
    }
    _column_index = static_cast<std::size_t>(std::distance(names.begin(), it));
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _pin.host_chunks.size(); }
  [[nodiscard]] bool is_streaming() const override { return true; }

  // Row and byte counts without staging, so the memory estimate can size a task before any
  // copy happens, and a probe block can be cut to exact rows.
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    auto const& chunk = _pin.host_chunks.at(i);
    return chunk ? uncompressed_host_chunk(*chunk).column_size(_column_index) : 0;
  }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    auto const& chunk = _pin.host_chunks.at(i);
    if (!chunk) { return 0; }
    return static_cast<std::size_t>(
      uncompressed_host_chunk(*chunk).get_host_table()->columns.at(_column_index).num_rows);
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    return copy_in(i, space, stream, /*own_reservation=*/true);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    return copy_in(i, space, stream, /*own_reservation=*/false);
  }

 private:
  staged_vector_chunk copy_in(std::size_t i,
                              cucascade::memory::memory_space& space,
                              ::cuda::stream_ref stream,
                              bool own_reservation)
  {
    auto const& chunk = _pin.host_chunks.at(i);
    if (!chunk) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] host chunk " +
                               std::to_string(i) + " is null");
    }
    // Slice to the vector column alone: the rest of the pinned table is dead weight on
    // the wire and this copy is the operator's bandwidth budget.
    std::array<std::size_t, 1> const cols{_column_index};
    auto data_rep    = uncompressed_host_chunk(*chunk).slice(cols);
    auto const bytes = data_rep->get_size_in_bytes();

    // A chunk staged for the corpus fold gets a reservation of its own: it is copied on the
    // staging stream, which no task reservation covers. A null one is retried once a downgrade
    // has freed memory, unless the chunk could never fit.
    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation) {
      reservation = space.make_reservation_or_null(bytes);
      if (!reservation) {
        vss::throw_staging_shortfall(
          space, bytes, "[sirius_physical_vector_join_stream] host chunk " + std::to_string(i));
      }
    }

    auto const batch_id = sirius::get_next_batch_id();
    auto batch          = cucascade::data_batch::make(
      batch_id,
      std::move(data_rep),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));

    {
      auto mut = batch->to_mutable();
      if (reservation) {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), *reservation, stream);
      } else {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), &space, stream);
      }
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*batch);
    return staged_vector_chunk{table.column(0), std::move(batch), std::move(reservation)};
  }

  const scan_manager::pinned_entry& _pin;
  telemetry::batch_telemetry_info _telemetry_info;
  std::size_t _column_index{0};
};

/// A column of a batch the engine took to disk, read straight from the batch's file into one
/// device buffer: a flat fixed-width column (cluster labels), or a LIST of one (the vector
/// column) as its offsets and values. The batch stays on disk. Restoring it instead moves it back
/// into the host pool, where with a corpus larger than that pool every probe task's pass cycles
/// the whole corpus disk -> host -> disk, and the restore fails once the pool is committed.
/// Nullopt for any other shape, or nulls, which the full restore handles.
struct spilled_column_layout {
  cucascade::memory::column_metadata const* offsets{nullptr};  // null for a flat column
  cucascade::memory::column_metadata const* values{nullptr};
  std::size_t values_at{0};  // where the values start in the buffer
  std::size_t bytes{0};
};

std::optional<spilled_column_layout> spilled_layout(cucascade::read_only_data_batch const& ro,
                                                    std::size_t column)
{
  auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(ro.get_data());
  if (disk == nullptr) { return std::nullopt; }
  auto const& meta = disk->get_disk_table().columns.at(column);
  auto const flat  = [](cucascade::memory::column_metadata const& m) {
    auto const type = cudf::data_type{static_cast<cudf::type_id>(m.type_id)};
    return m.children.empty() && cudf::is_fixed_width(type) && !cudf::is_fixed_point(type) &&
           (!m.has_null_mask || m.null_count == 0) && (m.has_data || m.num_rows == 0);
  };
  if (meta.has_null_mask && meta.null_count != 0) { return std::nullopt; }
  if (flat(meta)) { return spilled_column_layout{nullptr, &meta, 0, meta.data_size}; }
  if (static_cast<cudf::type_id>(meta.type_id) != cudf::type_id::LIST ||
      meta.children.size() != 2 || !flat(meta.children[0]) || !flat(meta.children[1]) ||
      static_cast<cudf::type_id>(meta.children[0].type_id) != cudf::type_id::INT32) {
    return std::nullopt;
  }
  auto const values_at = rmm::align_up(meta.children[0].data_size, std::size_t{256});
  return spilled_column_layout{
    &meta.children[0], &meta.children[1], values_at, values_at + meta.children[1].data_size};
}

/// Reads @p layout's buffers from the file of the spilled batch @p ro (held read-locked, which
/// keeps the file in place) into @p buffer and returns the column's view over it.
cudf::column_view read_spilled_column(cucascade::read_only_data_batch const& ro,
                                      std::size_t column,
                                      spilled_column_layout const& layout,
                                      rmm::device_buffer& buffer,
                                      ::cuda::stream_ref stream)
{
  auto const& path = dynamic_cast<cucascade::disk_data_representation const&>(*ro.get_data())
                       .get_disk_table()
                       .file_path;
  int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cannot open spilled batch " +
                             path);
  }
  struct close_on_exit {
    int fd;
    ~close_on_exit() { ::close(fd); }
  } closer{fd};
  auto copy = [&](cucascade::memory::column_metadata const& m, std::size_t at) {
    vss::copy_file_to_device(
      fd, m.data_offset, m.data_size, static_cast<std::byte*>(buffer.data()) + at, stream, path);
  };
  auto const& values = *layout.values;
  if (layout.offsets != nullptr) { copy(*layout.offsets, 0); }
  copy(values, layout.values_at);
  cudf::column_view const values_view{
    cudf::data_type{static_cast<cudf::type_id>(values.type_id)},
    values.num_rows,
    static_cast<std::byte const*>(buffer.data()) + layout.values_at,
    nullptr,
    0};
  if (layout.offsets == nullptr) { return values_view; }
  auto const& meta = dynamic_cast<cucascade::disk_data_representation const&>(*ro.get_data())
                       .get_disk_table()
                       .columns.at(column);
  cudf::column_view const offsets_view{
    cudf::data_type{cudf::type_id::INT32}, layout.offsets->num_rows, buffer.data(), nullptr, 0};
  return cudf::column_view{cudf::data_type{cudf::type_id::LIST},
                           meta.num_rows,
                           nullptr,
                           nullptr,
                           0,
                           0,
                           {offsets_view, values_view}};
}

/// Build phase: the corpus is whatever the child scan deposited in the build port, walked in
/// the shared snapshot's order. A batch still device-resident is borrowed in place under a
/// read lock; one the downgrade executor has spilled is copied back device-side for the fold
/// step and released after it, exactly as a HOST-tier pin chunk is. So the same source serves
/// a corpus that fits and one that does not, and which case applies is decided per chunk at
/// staging time rather than per query at planning time.
class materialized_chunk_source : public vector_chunk_source {
 public:
  materialized_chunk_source(vss::materialized_side_buffer& buffer,
                            std::size_t column_index,
                            std::int64_t dim,
                            const telemetry::batch_telemetry_info& telemetry_info,
                            duckdb::SiriusContext* ctx)
    : _repo(buffer.repo()),
      _ctx(ctx),
      _batch_ids(buffer.batch_ids()),
      _telemetry_info(telemetry_info),
      _column_index(column_index),
      _dim(dim)
  {
    if (_ctx != nullptr) {
      auto spaces =
        _ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
      if (!spaces.empty()) { _host_space = spaces.front(); }
    }
    if (_repo == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build side has no snapshot; the build pipeline "
        "has not finished");
    }
    // Sizes up front: the task estimate and the neighbour-id base both need per-chunk rows
    // before anything is staged.
    _rows.reserve(_batch_ids.size());
    _bytes.reserve(_batch_ids.size());
    for (auto const id : _batch_ids) {
      auto batch = fetch(id);
      auto ro    = batch->to_read_only();
      if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
        auto const table = sirius::get_cudf_table_view(ro);
        auto const col   = table.column(static_cast<cudf::size_type>(_column_index));
        _rows.push_back(static_cast<std::size_t>(col.size()));
        _bytes.push_back(row_bytes() * _rows.back());
      } else if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
        // From the file's column metadata, which stays in memory: restoring every spilled batch
        // just to count it would bring a corpus larger than the host pool back at once.
        auto const* data = ro.get_data();
        if (data == nullptr) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] build-side batch has no data representation");
        }
        auto const& col =
          data->cast<cucascade::disk_data_representation>().get_disk_table().columns.at(
            _column_index);
        _bytes.push_back(column_bytes(col));
        _rows.push_back(static_cast<std::size_t>(col.num_rows));
      } else {
        // Rows from the column's own count: its bytes include the list offsets, and a probe
        // block is cut to exact rows.
        auto const& host = host_repr(ro);
        _bytes.push_back(host.column_size(_column_index));
        _rows.push_back(
          static_cast<std::size_t>(host.get_host_table()->columns.at(_column_index).num_rows));
      }
    }
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _batch_ids.size(); }
  /// Reported as streaming: any chunk may have been spilled by the time it is staged, so a
  /// task must be sized as though it will have to copy one back.
  [[nodiscard]] bool is_streaming() const override { return true; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override { return _rows.at(i); }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override { return _bytes.at(i); }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    return resident(i, space, stream, /*own_reservation=*/true);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    return resident(i, space, stream, /*own_reservation=*/false);
  }

 private:
  staged_vector_chunk resident(std::size_t i,
                               cucascade::memory::memory_space& space,
                               ::cuda::stream_ref stream,
                               bool own_reservation)
  {
    auto batch = fetch(_batch_ids.at(i));
    auto ro    = batch->to_read_only();
    if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
      auto const table = sirius::get_cudf_table_view(ro);
      auto const view  = table.column(static_cast<cudf::size_type>(_column_index));
      // Borrowed, not owned: the reader holds the batch alive as well as locked, and `owner`
      // stays null so the fold does not try to rebind a stream on memory it did not allocate.
      return staged_vector_chunk{view, nullptr, nullptr, std::move(ro)};
    }

    // Spilled: copy just the vector column back, the rest of the batch is dead weight on the
    // wire. As on the HOST-tier pin path, a chunk staged for the corpus fold reserves its own
    // copy (spilling first if it must), while the task's probe chunk draws on the task's budget.
    // The slice references the batch's host allocation, so the borrow is held across the copy.
    // A batch the engine took all the way to disk is read from its file, the column alone, and
    // stays there; a shape that read does not take comes back to host through the engine.
    if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
      if (auto const layout = spilled_layout(ro, _column_index)) {
        std::shared_ptr<cucascade::memory::reservation> reservation;
        if (own_reservation) {
          reservation = reserve_or_spill(space, layout->bytes);
          if (!reservation) {
            vss::throw_staging_shortfall(
              space,
              layout->bytes,
              "[sirius_physical_vector_join_stream] batch " + std::to_string(i));
          }
        }
        auto buffer = std::make_unique<rmm::device_buffer>(
          layout->bytes,
          stream,
          reservation ? reservation->get_memory_resource() : space.get_default_allocator());
        auto const view = read_spilled_column(ro, _column_index, *layout, *buffer, stream);
        staged_vector_chunk out{view, nullptr, std::move(reservation)};
        out.buffer = std::move(buffer);
        return out;
      }
      ro = host_resident(batch, std::move(ro));
    }
    std::array<std::size_t, 1> const cols{_column_index};
    auto data_rep    = host_repr(ro).slice(cols);
    auto const bytes = data_rep->get_size_in_bytes();

    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation) {
      reservation = reserve_or_spill(space, bytes);
      if (!reservation) {
        vss::throw_staging_shortfall(
          space, bytes, "[sirius_physical_vector_join_stream] batch " + std::to_string(i));
      }
    }

    auto const batch_id = sirius::get_next_batch_id();
    auto staged         = cucascade::data_batch::make(
      batch_id,
      std::move(data_rep),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));
    {
      auto mut = staged->to_mutable();
      if (reservation) {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), *reservation, stream);
      } else {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), &space, stream);
      }
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*staged);
    return staged_vector_chunk{
      table.column(0), std::move(staged), std::move(reservation), std::move(ro)};
  }

 private:
  [[nodiscard]] std::size_t row_bytes() const
  {
    return static_cast<std::size_t>(_dim) * sizeof(float);
  }

  // The device can be full of build-side batches this fold has already read, and nothing but
  // the downgrade executor will move them: a task's own reservation request does not, and a
  // blocking wait for memory that no one is freeing never returns. So ask it directly, the way
  // the pipeline executor does for a short task reservation, until the copy-back fits or
  // there is nothing left it may spill.
  std::unique_ptr<cucascade::memory::reservation> reserve_or_spill(
    cucascade::memory::memory_space& space, std::size_t bytes) const
  {
    auto res = space.make_reservation_or_null(bytes);
    if (res || _ctx == nullptr) { return res; }
    std::unique_ptr<cucascade::memory::reservation> got;
    std::mutex m;
    _ctx->get_downgrade_executor(space.get_id())
      .request_downgrade([&]() {
        std::lock_guard<std::mutex> const lock(m);
        if (!got) {
          auto r = space.make_reservation_or_null(bytes);
          if (r && r->size() >= bytes) { got = std::move(r); }
        }
        return got != nullptr;
      })
      .get();
    return got;
  }

  [[nodiscard]] std::shared_ptr<cucascade::data_batch> fetch(std::uint64_t id) const
  {
    auto batch = _repo->get_data_batch_by_id(id, /*partition_idx=*/0);
    if (!batch) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch " + std::to_string(id) +
        " is no longer in the repository; the corpus must outlive every probe chunk");
    }
    return batch;
  }

  /// Brings a disk-resident build batch back to the host tier through the engine (in place) and
  /// returns a fresh read lock on it; @p ro is the lock the caller held and is released first.
  cucascade::read_only_data_batch host_resident(const std::shared_ptr<cucascade::data_batch>& batch,
                                                cucascade::read_only_data_batch ro) const
  {
    if (_host_space == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch is on disk and no HOST memory "
        "space is available to restore it");
    }
    std::ignore = cucascade::data_batch::to_idle(std::move(ro));
    auto prepared =
      pipeline::lock_and_prepare_batch(batch, _host_space, ::cuda::stream_ref{cudaStreamPerThread});
    if (!prepared) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] could not restore a disk-resident build batch");
    }
    return std::visit([](auto& r) { return std::move(r.ro_lock); }, *prepared);
  }

  /// A spilled column's bytes: its own buffers and its children's (a list's offsets and values).
  static std::size_t column_bytes(cucascade::memory::column_metadata const& col)
  {
    std::size_t bytes = (col.has_data ? col.data_size : 0) + col.null_mask_size;
    for (auto const& child : col.children) {
      bytes += column_bytes(child);
    }
    return bytes;
  }

  static const cucascade::host_data_representation& host_repr(
    const cucascade::read_only_data_batch& ro)
  {
    const auto* data = ro.get_data();
    if (data == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch has no data representation");
    }
    return data->cast<cucascade::host_data_representation>();
  }

  cucascade::shared_data_repository* _repo;
  duckdb::SiriusContext* _ctx{nullptr};
  const cucascade::memory::memory_space* _host_space{nullptr};
  std::vector<std::uint64_t> _batch_ids;
  std::vector<std::size_t> _rows;
  std::vector<std::size_t> _bytes;
  telemetry::batch_telemetry_info _telemetry_info;
  std::size_t _column_index{0};
  std::int64_t _dim{0};
};

/// A pushed-down predicate's constant, as the cuDF scalar its column compares against.
std::unique_ptr<cudf::scalar> predicate_scalar(duckdb::Value const& v,
                                               cudf::data_type type,
                                               ::cuda::stream_ref stream)
{
  switch (type.id()) {
    case cudf::type_id::BOOL8:
      return std::make_unique<cudf::numeric_scalar<bool>>(v.GetValue<bool>(), true, stream);
    case cudf::type_id::INT8:
      return std::make_unique<cudf::numeric_scalar<std::int8_t>>(
        v.GetValue<std::int8_t>(), true, stream);
    case cudf::type_id::INT16:
      return std::make_unique<cudf::numeric_scalar<std::int16_t>>(
        v.GetValue<std::int16_t>(), true, stream);
    case cudf::type_id::INT32:
      return std::make_unique<cudf::numeric_scalar<std::int32_t>>(
        v.GetValue<std::int32_t>(), true, stream);
    case cudf::type_id::INT64:
      return std::make_unique<cudf::numeric_scalar<std::int64_t>>(
        v.GetValue<std::int64_t>(), true, stream);
    case cudf::type_id::UINT8:
      return std::make_unique<cudf::numeric_scalar<std::uint8_t>>(
        v.GetValue<std::uint8_t>(), true, stream);
    case cudf::type_id::UINT16:
      return std::make_unique<cudf::numeric_scalar<std::uint16_t>>(
        v.GetValue<std::uint16_t>(), true, stream);
    case cudf::type_id::UINT32:
      return std::make_unique<cudf::numeric_scalar<std::uint32_t>>(
        v.GetValue<std::uint32_t>(), true, stream);
    case cudf::type_id::UINT64:
      return std::make_unique<cudf::numeric_scalar<std::uint64_t>>(
        v.GetValue<std::uint64_t>(), true, stream);
    case cudf::type_id::FLOAT32:
      return std::make_unique<cudf::numeric_scalar<float>>(v.GetValue<float>(), true, stream);
    case cudf::type_id::FLOAT64:
      return std::make_unique<cudf::numeric_scalar<double>>(v.GetValue<double>(), true, stream);
    case cudf::type_id::STRING:
      return std::make_unique<cudf::string_scalar>(v.ToString(), true, stream);
    default:
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] a pushed-down corpus predicate compares a column "
        "of an unsupported device type");
  }
}

cudf::binary_operator predicate_operator(vss::corpus_predicate::op op)
{
  using cmp = vss::corpus_predicate::op;
  switch (op) {
    case cmp::eq: return cudf::binary_operator::EQUAL;
    case cmp::ne: return cudf::binary_operator::NOT_EQUAL;
    case cmp::lt: return cudf::binary_operator::LESS;
    case cmp::le: return cudf::binary_operator::LESS_EQUAL;
    case cmp::gt: return cudf::binary_operator::GREATER;
    case cmp::ge: return cudf::binary_operator::GREATER_EQUAL;
  }
  return cudf::binary_operator::EQUAL;
}

/// The rows of corpus chunk @p j that every pushed-down predicate keeps, compacted into one
/// row-major matrix, with each kept row's corpus row id alongside. A null compares false, as it
/// does in the WHERE clause the predicate came from.
struct filtered_chunk {
  rmm::device_uvector<float> vectors;
  std::unique_ptr<cudf::column> row_ids;  ///< INT64 corpus row of each kept row
  std::int64_t rows{0};
};

filtered_chunk filter_corpus_chunk(const scan_manager::pinned_entry& pin,
                                   std::vector<vss::corpus_predicate> const& preds,
                                   std::size_t j,
                                   vss::dataset_matrix_view vectors,
                                   std::int64_t row_base,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   telemetry::batch_telemetry_info const& telemetry_info)
{
  std::vector<vss::staged_pinned_chunk> columns;
  std::unique_ptr<cudf::column> mask;
  for (auto const& p : preds) {
    columns.push_back(
      vss::stage_pinned_column_chunk(pin, p.column, j, space, stream, telemetry_info));
    auto const& col   = columns.back().view;
    auto const scalar = predicate_scalar(p.value, col.type(), stream);
    auto keep         = cudf::binary_operation(
      col, *scalar, predicate_operator(p.cmp), cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
    mask = mask ? cudf::binary_operation(mask->view(),
                                         keep->view(),
                                         cudf::binary_operator::LOGICAL_AND,
                                         cudf::data_type{cudf::type_id::BOOL8},
                                         stream,
                                         mr)
                : std::move(keep);
  }
  // Compacting a LIST column through cuDF rebuilds its offsets and gathers its child element
  // by element, which cost more than the searched rows it saved. The mask is applied to row
  // indices instead, and the kept rows are copied whole.
  auto const n = static_cast<cudf::size_type>(vectors.extent(0));
  cudf::numeric_scalar<std::int64_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int64_t> const base(row_base, true, stream);
  cudf::numeric_scalar<std::int64_t> const step(1, true, stream);
  auto const local  = cudf::sequence(n, zero, step, stream, mr);
  auto const global = cudf::sequence(n, base, step, stream, mr);
  auto kept         = cudf::apply_boolean_mask(
    cudf::table_view{{local->view(), global->view()}}, mask->view(), stream, mr);
  auto const rows = static_cast<std::int64_t>(kept->num_rows());
  auto const dim  = vectors.extent(1);
  filtered_chunk out{
    rmm::device_uvector<float>(static_cast<std::size_t>(rows * dim), stream, mr), nullptr, rows};
  vss::gather_rows(vectors.data_handle(),
                   dim,
                   kept->get_column(0).view().data<std::int64_t>(),
                   rows,
                   out.vectors.data(),
                   stream);
  out.row_ids = std::move(kept->release()[1]);
  // The staged predicate columns are released on return; the mask read them.
  stream.sync();
  return out;
}

/// One chunk of an `earlier_by` column as INT64 into @p out. Integer columns without nulls only: a
/// null key compares false against every other, which the best-match fold has no encoding for.
void copy_earlier_keys(cudf::column_view const& keys,
                       std::int64_t* out,
                       std::string const& name,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr)
{
  if (!cudf::is_integral_not_bool(keys.type())) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' must be an integer column");
  }
  if (keys.has_nulls()) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' holds NULLs, which a best-match join cannot order");
  }
  if (keys.size() == 0) { return; }
  std::unique_ptr<cudf::column> widened;
  auto view = keys;
  if (keys.type().id() != cudf::type_id::INT64) {
    widened = cudf::cast(keys, cudf::data_type{cudf::type_id::INT64}, stream, mr);
    view    = widened->view();
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(out,
                                view.data<std::int64_t>(),
                                static_cast<std::size_t>(view.size()) * sizeof(std::int64_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  // The caller drops the staged chunk, and this drops the widened copy, once it returns.
  stream.sync();
}

/// Whether the GEMM-ranked kernels replace cuVS where they can; SIRIUS_VSS_GEMM_TOPK=0 is the
/// A/B switch back to cuVS for both the top-k and the threshold searches.
bool gemm_search_enabled()
{
  static bool const enabled = [] {
    auto const* v = std::getenv("SIRIUS_VSS_GEMM_TOPK");
    return v == nullptr || std::string_view{v} != "0";
  }();
  return enabled;
}

/// Whether a clustered top-k join over a scanned corpus (no cluster lists) codes each staged chunk
/// to FLOAT16 and runs the bounded search over it. SIRIUS_VSS_SCAN_BOUNDED=0 keeps the FP32 ranked
/// search for every slice.
bool scan_bounded_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_SCAN_BOUNDED");
  return v == nullptr || std::string_view{v} != "0";
}

/// Probe rows below which the exhaustive fold keeps cuVS (the per-slice searches of the clustered
/// path always use the GEMM form: cuVS there also syncs the device per call). The GEMM search
/// rewrites the corpus chunk into its prepared layout on every call, which a GEMM over hundreds of
/// queries amortizes and a handful does not: on Vec-H (1024-d, 2.4M rows) one-query searches ran
/// 10-30 ms slower through it, and on SIFT1M it wins from ~1k probes.
constexpr std::int64_t kGemmMinProbeRows = 512;

vss::threshold_join_result threshold_search(raft::device_resources const& res,
                                            vss::dataset_matrix_view dataset,
                                            vss::dataset_matrix_view queries,
                                            float eps,
                                            cuvs::distance::DistanceType metric,
                                            rmm::device_async_resource_ref mr,
                                            std::int64_t min_gemm_rows = 0,
                                            bool count_only            = false)
{
  return gemm_search_enabled() && vss::gemm_search_supports(metric) &&
             queries.extent(0) >= min_gemm_rows
           ? vss::gemm_threshold(res, dataset, queries, eps, metric, mr, count_only)
           : vss::brute_force_threshold(res, dataset, queries, eps, metric, mr);
}

/// Ask the downgrade executor to spill until @p bytes of the device are free. A streamed corpus
/// fills the pool with build-side batches this fold has already read; if the next chunk's
/// scratch then does not fit, the allocation fails, and the task is restarted from its first
/// chunk -- repeatedly, since the next attempt meets the same full pool. Spilling first costs a
/// copy of batches no one will read again.
void ensure_device_headroom(duckdb::SiriusContext* ctx,
                            cucascade::memory::memory_space& space,
                            std::size_t bytes)
{
  if (ctx == nullptr || space.get_available_memory() >= bytes) { return; }
  ctx->get_downgrade_executor(space.get_id())
    .request_downgrade([&space, bytes]() { return space.get_available_memory() >= bytes; })
    .get();
}

/// Read locks on borrowed build-side batches, each held only until the searches that read it
/// have finished on the compute stream. A borrow costs no device memory, but a locked batch
/// cannot be spilled, so holding every borrow to the end of the task pinned the whole corpus on
/// the device: past the pool size the first spilled chunk found no room to be copied back.
/// Keeping the last few in flight is what lets a corpus larger than the pool stream at all.
class borrow_window {
 public:
  explicit borrow_window(::cuda::stream_ref stream) : _stream(stream) {}
  borrow_window(const borrow_window&)            = delete;
  borrow_window& operator=(const borrow_window&) = delete;
  ~borrow_window()
  {
    while (!_held.empty()) {
      release_front();
    }
  }

  void hold(cucascade::read_only_data_batch reader)
  {
    cudaEvent_t done = nullptr;
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    CUDF_CUDA_TRY(cudaEventRecord(done, _stream.get()));
    _held.push_back(held{done, std::move(reader)});
    while (_held.size() > kInFlight) {
      release_front();
    }
  }

 private:
  // The chunk being searched and the one before it: deeper than that only delays the spill.
  static constexpr std::size_t kInFlight = 2;
  struct held {
    cudaEvent_t done;
    cucascade::read_only_data_batch reader;
  };

  void release_front()
  {
    auto& front = _held.front();
    cudaEventSynchronize(front.done);
    cudaEventDestroy(front.done);
    _held.pop_front();
  }

  ::cuda::stream_ref _stream;
  std::deque<held> _held;
};

/// Cluster lists: a chunk is a fixed span of layout rows. On the GPU tier it is a view into the
/// lists themselves; on the HOST tier its pinned blocks are copied into one device buffer drawn
/// from the task's budget, the same bargain the host pin makes.
class cluster_lists_chunk_source : public vector_chunk_source {
 public:
  explicit cluster_lists_chunk_source(const vss::cluster_lists& lists) : _lists(lists) {}

  [[nodiscard]] std::size_t num_chunks() const override
  {
    return static_cast<std::size_t>(_lists.num_chunks());
  }
  /// A HOST-tier chunk is copied in and a UINT8 one is widened into a buffer: either way the
  /// fold must size its budget for a staged FP32 chunk.
  [[nodiscard]] bool is_streaming() const override
  {
    return _lists.tier == cucascade::memory::Tier::HOST ||
           _lists.encoding != vss::list_encoding::float32;
  }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    return static_cast<std::size_t>(_lists.rows_in_chunk(static_cast<std::int64_t>(i)));
  }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    if (!is_streaming()) { return 0; }
    auto const staged_u8 =
      _lists.tier == cucascade::memory::Tier::HOST && _lists.encoding != vss::list_encoding::float32
        ? chunk_rows(i) * _lists.row_bytes()
        : 0;
    return chunk_rows(i) * float_row_bytes() + staged_u8;
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    auto const rows    = static_cast<std::int64_t>(chunk_rows(i));
    auto const first   = static_cast<std::int64_t>(i) * _lists.chunk_rows;
    bool const narrow  = _lists.encoding != vss::list_encoding::float32;
    bool const on_host = _lists.tier == cucascade::memory::Tier::HOST;
    if (!is_streaming()) {
      auto const* data =
        static_cast<const float*>(_lists.device_vectors->data()) + first * _lists.dim;
      return staged_vector_chunk{list_view(data, rows), nullptr, nullptr};
    }

    auto const bytes = chunk_bytes(i);
    std::shared_ptr<cucascade::memory::reservation> reservation{
      space.make_reservation_or_null(bytes)};
    if (!reservation) {
      vss::throw_staging_shortfall(
        space, bytes, "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(i));
    }
    auto const mr = reservation->get_memory_resource();
    auto buffer   = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(rows) * float_row_bytes(), stream, mr);

    // The chunk in its stored encoding, device-side: in place for the GPU tier, copied in block by
    // block for the HOST tier -- a chunk starts on a block boundary, so it is whole blocks plus a
    // short last one.
    std::byte const* stored = nullptr;
    std::optional<rmm::device_buffer> copied;
    // The read lock keeps the engine from spilling the chunk while the copy below is in flight;
    // it is released after the synchronize at the end.
    std::optional<cucascade::read_only_data_batch> lock;
    if (on_host) {
      if (narrow) {
        copied.emplace(static_cast<std::size_t>(rows) * _lists.row_bytes(), stream, mr);
      }
      auto* out = static_cast<std::byte*>(narrow ? copied->data() : buffer->data());
      lock.emplace(vss::lock_host_list_chunk(_lists, i, stream));
      vss::copy_host_list_rows(_lists, *lock, 0, rows, out, stream);
      if (narrow) { stored = static_cast<std::byte const*>(copied->data()); }
    } else {
      stored = static_cast<std::byte const*>(_lists.device_vectors->data()) +
               static_cast<std::size_t>(first) * _lists.row_bytes();
    }
    if (narrow) {
      if (_lists.encoding == vss::list_encoding::float16) {
        vss::widen_float16(reinterpret_cast<std::uint16_t const*>(stored),
                           rows * _lists.dim,
                           static_cast<float*>(buffer->data()),
                           stream);
      } else {
        vss::widen_shifted_int8(reinterpret_cast<std::int8_t const*>(stored),
                                rows * _lists.dim,
                                static_cast<float*>(buffer->data()),
                                stream);
      }
    }
    // Synchronous like the pin converter: the caller overlaps "host waits on this copy" with
    // the compute it already issued, and the view must be complete before it is searched. It is
    // also what lets the byte staging buffer go at the end of this call.
    stream.sync();
    auto view = list_view(static_cast<const float*>(buffer->data()), rows);
    staged_vector_chunk staged{view, nullptr, std::move(reservation)};
    staged.buffer = std::move(buffer);
    return staged;
  }

 private:
  [[nodiscard]] std::size_t float_row_bytes() const
  {
    return static_cast<std::size_t>(_lists.dim) * sizeof(float);
  }

  [[nodiscard]] cudf::column_view list_view(const float* data, std::int64_t rows) const
  {
    auto const n = static_cast<cudf::size_type>(rows);
    cudf::column_view const offsets{
      cudf::data_type{cudf::type_id::INT32}, n + 1, _lists.list_offsets->data(), nullptr, 0};
    cudf::column_view const child{cudf::data_type{cudf::type_id::FLOAT32},
                                  static_cast<cudf::size_type>(rows * _lists.dim),
                                  data,
                                  nullptr,
                                  0};
    return cudf::column_view{
      cudf::data_type{cudf::type_id::LIST}, n, nullptr, nullptr, 0, 0, {offsets, child}};
  }

  const vss::cluster_lists& _lists;
};

/// A corpus chunk for the fold: staged on @p stage_on under a reservation of its own, so its copy
/// overlaps the compute on @p stream. That reservation is outside the one the task was admitted
/// with, so it fails once another task's admission has taken the device's free memory; the
/// chunk then comes from the task's own reservation, on @p stream, which the task's estimate
/// already counts its staged chunks in. Failing instead retried the task with a doubled
/// reservation, which left even less room for staging, until the retry asked for the whole device
/// and waited for it forever (Deep10M self-join on a 2.5 GB device, two tasks admitted at once).
staged_vector_chunk stage_for_fold(vector_chunk_source& source,
                                   std::size_t j,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stage_on,
                                   ::cuda::stream_ref stream)
{
  try {
    return source.stage(j, space, stage_on);
  } catch (rmm::out_of_memory const&) {
    return source.stage_for_task(j, space, stream);
  }
}

}  // namespace

std::unique_ptr<vector_chunk_source> make_materialized_chunk_source(
  sirius::vss::materialized_side_buffer& buffer,
  std::size_t column_index,
  std::int64_t dim,
  const telemetry::batch_telemetry_info& telemetry_info,
  duckdb::SiriusContext* ctx)
{
  return std::make_unique<materialized_chunk_source>(
    buffer, column_index, dim, telemetry_info, ctx);
}

std::unique_ptr<vector_chunk_source> make_gpu_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  cucascade::memory::memory_space& space)
{
  return std::make_unique<gpu_pinned_chunk_source>(pin, column, space);
}

std::unique_ptr<vector_chunk_source> make_cluster_lists_chunk_source(
  const vss::cluster_lists& lists)
{
  return std::make_unique<cluster_lists_chunk_source>(lists);
}

std::unique_ptr<vector_chunk_source> make_host_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  return std::make_unique<host_pinned_chunk_source>(pin, column, telemetry_info);
}

sirius_physical_vector_join_stream::sirius_physical_vector_join_stream(
  duckdb::vector<sirius::logical_type> types,
  duckdb::idx_t estimated_cardinality,
  sirius::vss::vector_join_request request,
  sirius::scan_manager::sirius_scan_manager* scan_manager,
  std::shared_ptr<sirius::vss::materialized_side_buffer> build_side,
  std::shared_ptr<sirius::vss::materialized_side_buffer> probe_side,
  const cudf::column* centroids,
  duckdb::SiriusContext* sirius_ctx)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::VECTOR_JOIN_STREAM, std::move(types), estimated_cardinality),
    _build_side(std::move(build_side)),
    _probe_side(std::move(probe_side)),
    _request(std::move(request)),
    _scan_manager(scan_manager),
    _centroids(centroids),
    _sirius_ctx(sirius_ctx)
{
}

void sirius_physical_vector_join_stream::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  if (children.empty()) {
    sirius_physical_operator::build_pipelines(current, meta_pipeline);
    return;
  }

  // Mirrors sirius_physical_nested_loop_join::build_pipelines, with one child: the corpus.
  // The child is the wrap chain's CONCAT, whose own child is the PARTITION that materializes
  // the scan into this operator's build port.
  pipeline::sirius_meta_pipeline* host_meta;
  pipeline::sirius_pipeline* host_current;
  if (is_sink()) {
    auto& sink_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
    host_meta       = &sink_meta;
    host_current    = sink_meta.get_base_pipeline().get();
  } else {
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    host_meta    = &meta_pipeline;
    host_current = &current;
  }

  // One child meta pipeline per fed side; each child is the wrap chain's CONCAT, whose own
  // child is the PARTITION that materializes that side's scan into this operator's port.
  for (auto& child_slot : children) {
    auto& child = *child_slot;
    D_ASSERT(child.is_sink());
    D_ASSERT(!child.children.empty());
    auto& child_meta = host_meta->create_child_meta_pipeline(*host_current, child);
    child_meta.build(*child.children[0]);
  }
}

bool sirius_physical_vector_join_stream::build_side_ready_locked()
{
  // A side is not complete -- and so its row order is not yet fixed -- until the pipeline
  // feeding it has finished. Snapshotting before that would silently join against a prefix.
  auto ready = [&](const char* port_id) {
    auto* port = get_port(port_id);
    if (port == nullptr || port->repo == nullptr) { return false; }
    return !port->src_pipeline || port->src_pipeline->is_pipeline_finished();
  };
  if (_build_side && !ready("build")) { return false; }
  if (_probe_side && !_request.probe_shares_build && !ready("default")) { return false; }
  return true;
}

//===----------------------------------------------------------------------===//
// Initialization
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_initialized_locked()
{
  if (_initialized || _init_error) { return; }
  // The callers are the scheduler's hooks, which run where an exception ends the process (a
  // task's destructor re-evaluates the pipeline through them). A failure is kept instead, and the
  // one task scheduled for it throws it, which fails the query the way any task's error does.
  try {
    initialize_locked();
  } catch (...) {
    _init_error = std::current_exception();
  }
}

void sirius_physical_vector_join_stream::initialize_locked()
{
  if (!build_side_ready_locked()) { return; }
  if (_scan_manager == nullptr) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] no scan manager set");
  }

  auto const& left  = _request.left;
  auto const& right = _request.right;

  auto left_pin = _probe_side ? nullptr
                              : _scan_manager->find_pinned_entry_for_duckdb_table(
                                  left.catalog, left.schema, left.table);
  // The corpus comes from the build port on the build path, so only the probe side has to be
  // pinned there.
  auto right_pin = _build_side ? nullptr
                               : _scan_manager->find_pinned_entry_for_duckdb_table(
                                   right.catalog, right.schema, right.table);
  if ((!_probe_side && left_pin == nullptr) || (!_build_side && right_pin == nullptr)) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] left or right table is no longer pinned");
  }
  _right_pin = right_pin;
  _left_pin  = left_pin;

  // Approximate without a clustering: the corpus is searched through its CAGRA index, whose
  // neighbour ids are rows of the pin it was built over.
  if (_request.search_mode == vss::vector_join_search_mode::approx && _centroids == nullptr) {
    if (_sirius_ctx != nullptr && right_pin != nullptr) {
      _cagra = _sirius_ctx->get_cuvs_index_cache().find_by_column(
        right.catalog,
        right.schema,
        right.table,
        right.column,
        vss::ann_distance_type_from_metric(_request.metric),
        vss::index_kind::cagra);
    }
    if (_cagra == nullptr ||
        _cagra->meta.num_rows != static_cast<std::int64_t>(right_pin->num_rows)) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] no CAGRA index over the current pin of '" +
        right.table + "." + right.column +
        "'; run sirius_create_ann_index(..., index_type => 'cagra') after pinning");
    }
  }

  // Both sides go behind the same seam. The probe side used to be required GPU-resident on
  // the argument that it is the small one; that is false for any join where both sides are
  // large (rec-sys candidate generation is the motivating case). One task already handles one
  // probe chunk, so streaming the probe is the same change staging the corpus was: stage the
  // chunk this task owns, search the whole corpus against it, release.
  if (_probe_side) {
    // A self-join's probe is the corpus side's own batches, in the snapshot both read.
    auto* port = get_port(_request.probe_shares_build ? "build" : "default");
    _probe_side->ensure_snapshot(*port->repo);
    _probe = make_materialized_chunk_source(
      *_probe_side, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
    if (_request.probe_shares_build && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] self-join: the probe reads the corpus scan's %zu batches\n",
                   _probe->num_chunks());
    }
  } else if (left_pin->tier == cucascade::memory::Tier::HOST) {
    _probe = make_host_pinned_chunk_source(*left_pin, left.column, batch_telemetry());
  } else {
    _probe =
      make_gpu_pinned_chunk_source(*left_pin, left.column, vss::pinned_entry_gpu_space(*left_pin));
  }

  if (_build_side) {
    // Column 0 of every build batch is the vector column: the plan generator projects the
    // corpus scan that way precisely so the fold needs no name lookup here.
    auto* port = get_port("build");
    _build_side->ensure_snapshot(*port->repo);
    _corpus = make_materialized_chunk_source(
      *_build_side, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
  } else if (_centroids != nullptr && _request.build_cluster_column.empty()) {
    // Lists mode: the corpus is the cluster-ordered copy, and the pin stays behind only as the
    // row space that copy's neighbour ids are reported in.
    _lists =
      _sirius_ctx != nullptr ? vss::find_cluster_lists(*_sirius_ctx, _request.clustering) : nullptr;
    if (_lists == nullptr || _lists->pin != right_pin.get() || _lists->column != right.column ||
        _lists->n_rows != static_cast<std::int64_t>(right_pin->num_rows)) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] clustering '" +
                               _request.clustering + "' has no lists over the current pin of '" +
                               right.table + "." + right.column +
                               "'; run sirius_kmeans_build_lists after pinning");
    }
    _corpus = make_cluster_lists_chunk_source(*_lists);
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
    // Host-tier chunks are engine batches; registering them in the query's repository manager
    // is what makes them visible to the downgrade executor, which only sweeps repositories.
    if (_lists->tier == cucascade::memory::Tier::HOST && _lists_repo == nullptr &&
        _sirius_ctx != nullptr && get_pipeline() != nullptr) {
      auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id());
      if (manager) {
        auto repo = std::make_unique<cucascade::shared_data_repository>();
        for (auto const& batch : _lists->chunk_batches) {
          repo->add_data_batch(batch);
        }
        _lists_repo = repo.get();
        manager->add_new_repository(get_operator_id(), "lists", std::move(repo));
      }
    }
  } else if (right_pin->tier == cucascade::memory::Tier::HOST) {
    _corpus = make_host_pinned_chunk_source(*right_pin, right.column, batch_telemetry());
    // Sized from the widest chunk, since any one of them may be the one in flight when
    // the reservation is granted.
    auto const& names = right_pin->cache_info.column_names();
    auto const it     = std::find(names.begin(), names.end(), right.column);
    if (it != names.end()) {
      auto const col = static_cast<std::size_t>(std::distance(names.begin(), it));
      for (auto const& chunk : right_pin->host_chunks) {
        if (chunk) {
          _max_chunk_bytes =
            std::max(_max_chunk_bytes, uncompressed_host_chunk(*chunk).column_size(col));
        }
      }
    }
  } else {
    _corpus = make_gpu_pinned_chunk_source(
      *right_pin, right.column, vss::pinned_entry_gpu_space(*right_pin));
  }

  // Row counts per chunk are not known until a chunk is staged, so the neighbor-id base is
  // accumulated while streaming rather than pre-summed. The total comes from the pin, or on
  // the build path from the materialized batches, which report rows without being staged.
  if (_build_side) {
    _right_total_rows = 0;
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _right_total_rows += static_cast<std::int64_t>(_corpus->chunk_rows(i));
    }
  } else {
    _right_total_rows = static_cast<std::int64_t>(right_pin->num_rows);
  }

  _num_left = _probe->num_chunks();
  // A probe that stood in for a scalar subquery keeps the subquery's contract: one row. Counted
  // here, raised in execute(), where an exception becomes the query's error.
  if (_request.probe_scalar) {
    _scalar_probe_rows = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      _scalar_probe_rows += _probe->chunk_rows(i);
    }
  }
  if (_probe->is_streaming()) {
    for (std::size_t i = 0; i < _num_left; ++i) {
      _max_probe_chunk_bytes = std::max(_max_probe_chunk_bytes, _probe->chunk_bytes(i));
    }
  }
  plan_probe_blocks_locked();
  // Lists on the device leave this join's tasks the rest of it, which the engine cannot enlarge by
  // moving anything. As many tasks may hold memory at once as fit there. The materialize stage runs
  // in the same task after the search has freed its scratch, so a task needs the search's estimate;
  // the quarter on top is for what that stage stages once for all tasks, outside any of them.
  _admission->pipeline = get_pipeline();
  if (_lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU && _sirius_ctx != nullptr &&
      _num_left > 1) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (!spaces.empty()) {
      std::size_t need = 0;
      for (std::size_t i = 0; i < _num_left; ++i) {
        need = std::max(need, per_left_batch_estimate(i));
      }
      need += need / 4;
      auto const room = 0.9 * static_cast<double>(spaces.front()->get_available_memory());
      _admission->limit =
        std::max<std::size_t>(1, static_cast<std::size_t>(room / static_cast<double>(need)));
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] admission: %zu of %zu tasks at once (%.2f GiB free on the "
                     "device beside the lists, %.2f GiB a task)\n",
                     _admission->limit,
                     _num_left,
                     room / 0.9 / 1073741824.0,
                     static_cast<double>(need) / 1073741824.0);
      }
    }
  }
  _initialized = true;
}

void sirius_physical_vector_join_stream::plan_probe_blocks_locked()
{
  _blocks.clear();
  // Lists in host memory cross PCIe in every task, once per sweep, so the probe rows one task
  // searches set how often they are read. Deep100M, 9.6 GB of INT8 lists, 10M probes at 64 probes
  // each on a 24 GB device: one task per ~245k-row probe chunk 86.2 s, ~0.9M-row blocks (a quarter
  // of the device) 62.7 s, 1.25M-row blocks (a third) 59.6 s; lists on the device 53.6 s. Blocks
  // cut and join probe chunks to that size; only top-k answers are split back. A corpus the join
  // scans itself is read by every task too, from wherever the engine left it, the disk tier for
  // one larger than the host pool: SIFT100M from disk, 1M probes, ~5 passes as probe chunks.
  bool const reread = (_lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST) ||
                      (_lists == nullptr && _build_side != nullptr);
  bool const wanted = reread && _request.mode != vss::vector_join_mode::threshold &&
                      _request.earlier_by.empty() && !_request.probe_scalar && _num_left > 0;
  if (!wanted) { return; }
  auto const k_join = std::max<std::int64_t>(
    1, _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k);
  std::int64_t block_rows = 0;
  if (auto const* env = std::getenv("SIRIUS_VSS_PROBE_BLOCK_ROWS")) {
    block_rows = std::max<std::int64_t>(0, std::atoll(env));
  } else if (_sirius_ctx != nullptr) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (spaces.empty()) { return; }
    // The estimate is affine in the row count past a million rows; the joined probe matrix is on
    // top of it.
    constexpr std::size_t kA = std::size_t{1} << 20, kB = std::size_t{1} << 21;
    auto const per_row = static_cast<double>(estimate_for_rows(kB) - estimate_for_rows(kA)) / kA +
                         static_cast<double>(_request.dim) * sizeof(float);
    auto const fixed = static_cast<double>(estimate_for_rows(kA)) -
                       static_cast<double>(kA) * (per_row - _request.dim * sizeof(float));
    // A third of the device, so a few tasks run at once; never less than a whole probe chunk,
    // unless one does not fit in most of the device, which is what makes a small device work.
    auto const device        = static_cast<double>(spaces.front()->get_max_memory());
    std::size_t widest_chunk = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      widest_chunk = std::max(widest_chunk, _probe->chunk_rows(i));
    }
    auto const chunk_need = fixed + per_row * static_cast<double>(widest_chunk);
    auto const budget =
      chunk_need <= 0.8 * device ? std::max(device / 3, chunk_need) : 0.8 * device;
    block_rows =
      budget > fixed ? static_cast<std::int64_t>((budget - fixed) / per_row) : std::int64_t{0};
    block_rows = std::max<std::int64_t>(block_rows, std::int64_t{1} << 14);
  }
  block_rows = std::min<std::int64_t>(
    block_rows, static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max()) / k_join);
  if (block_rows <= 0) { return; }
  // Blocks of even size, so the last is not a sliver that pays for a whole read of the lists alone.
  std::int64_t total = 0;
  for (std::size_t i = 0; i < _num_left; ++i) {
    total += static_cast<std::int64_t>(_probe->chunk_rows(i));
  }
  if (total == 0) { return; }
  auto const n_blocks = (total + block_rows - 1) / block_rows;
  block_rows          = (total + n_blocks - 1) / n_blocks;
  probe_block current;
  for (std::size_t i = 0; i < _num_left; ++i) {
    auto const rows = static_cast<std::int64_t>(_probe->chunk_rows(i));
    for (std::int64_t at = 0; at < rows;) {
      auto const take = std::min(rows - at, block_rows - current.rows);
      current.pieces.push_back(probe_piece{i, at, at + take});
      current.rows += take;
      at += take;
      if (current.rows == block_rows) {
        _blocks.push_back(std::move(current));
        current = probe_block{};
      }
    }
  }
  if (current.rows > 0) { _blocks.push_back(std::move(current)); }
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] probe blocks: %zu of up to %lld rows over %zu probe chunks\n",
                 _blocks.size(),
                 static_cast<long long>(block_rows),
                 _num_left);
  }
}

void sirius_physical_vector_join_stream::on_finalize_operator()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  auto drain = [](cucascade::shared_data_repository* repo) {
    if (repo == nullptr) { return; }
    for (std::size_t p = 0; p < repo->num_partitions(); ++p) {
      for (auto const id : repo->get_batch_ids(p)) {
        std::ignore = repo->pop_data_batch_by_id(id, p);
      }
    }
  };
  // The lists outlive the query in the session's index cache; only this query's references go.
  drain(_lists_repo);
  _lists_repo = nullptr;
  _corpus_key.reset();
  _layout_key.reset();
  _layout_key_host    = {};
  _probe_row_base     = {};
  _earlier_keys_built = false;
  // The probe and corpus batches were only ever borrowed by id (every probe task reads the same
  // corpus); the materialize stage holds its own references to the probe batches it still needs.
  for (auto const* name : {"default", "build"}) {
    if (auto* port = try_get_port(name); port != nullptr) { drain(port->repo); }
  }
}

//===----------------------------------------------------------------------===//
// Source / scheduling interface
//===----------------------------------------------------------------------===//
std::optional<task_creation_hint> sirius_physical_vector_join_stream::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Before the corpus is complete the base rule names the build pipeline as the producer to
  // wait on; the per-probe-chunk schedule below only starts once it says READY.
  if (!build_side_ready_locked()) { return sirius_physical_operator::get_next_task_hint(); }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (num_tasks() == 0 || _next_left >= num_tasks()) { return std::nullopt; }
  if (_admission->capped()) {
    // At the cap, a task's release re-arms this operator.
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (_hint_returned) { return std::nullopt; }
  _hint_returned = true;
  return task_creation_hint{TaskCreationHint::READY, this};
}

bool sirius_physical_vector_join_stream::all_ports_empty()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Work is still to come, it just cannot be scheduled yet.
  if (!build_side_ready_locked()) { return false; }
  ensure_initialized_locked();
  // Not empty until the task carrying the error has failed the query.
  if (_init_error) { return false; }
  return _next_left >= num_tasks();
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (!build_side_ready_locked()) { return nullptr; }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return nullptr; }
    _init_error_task_issued = true;
    return std::make_unique<vector_join_stream_input>(0, 0);
  }
  if (_next_left >= num_tasks()) { return nullptr; }

  // The probe batch is deliberately NOT carried in the task input as a pipelineable batch: a
  // queued task subscribes to its batches, which removes them from the repository spill tier, and
  // under device pressure (10M self-join through every list) every task then waits for memory
  // that only those batches could free. Left idle in the port, the engine evicts them and the
  // chunk source stages each one back when its task runs.
  std::shared_ptr<void> ticket;
  if (_admission->capped()) {
    {
      std::lock_guard<std::mutex> admission_lock(_admission->mutex);
      if (_admission->in_flight >= _admission->limit) { return nullptr; }
      ++_admission->in_flight;
    }
    ticket = std::make_shared<admission_ticket>(_admission);
  }
  auto const task = _next_left++;
  std::unique_ptr<vector_join_stream_input> input;
  if (_blocks.empty()) {
    input = std::make_unique<vector_join_stream_input>(task, per_left_batch_estimate(task));
  } else {
    auto const& block = _blocks[task];
    input             = std::make_unique<vector_join_stream_input>(
      block.pieces.front().chunk, estimate_for_rows(static_cast<std::size_t>(block.rows)), task);
  }
  input->set_ticket(std::move(ticket));
  return input;
}

//===----------------------------------------------------------------------===//
// Execution
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_cluster_index(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_cluster_index_built) { return; }

  _n_clusters = static_cast<std::int64_t>(
    vss::list_column_as_dataset_view(_centroids->view(), _request.dim).extent(0));

  // Lists carry their order on the host already: list c is one range of layout rows, and a
  // chunk is a fixed range of them, so the runs are the overlaps of the two.
  if (_lists != nullptr) {
    if (_lists->n_clusters != _n_clusters) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] lists hold " +
                               std::to_string(_lists->n_clusters) + " clusters but clustering '" +
                               _request.clustering + "' has " + std::to_string(_n_clusters));
    }
    auto const n_chunks = static_cast<std::size_t>(_lists->num_chunks());
    _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
    _chunk_cluster_runs.assign(n_chunks, {});
    _chunk_row_base.assign(n_chunks, 0);
    for (std::size_t j = 0; j < n_chunks; ++j) {
      _chunk_row_base[j] = static_cast<std::int64_t>(j) * _lists->chunk_rows;
    }
    for (std::int64_t c = 0; c < _n_clusters; ++c) {
      auto const lo                              = _lists->offsets[static_cast<std::size_t>(c)];
      auto const hi                              = _lists->offsets[static_cast<std::size_t>(c) + 1];
      _cluster_rows[static_cast<std::size_t>(c)] = hi - lo;
      for (auto r = lo; r < hi;) {
        auto const j    = r / _lists->chunk_rows;
        auto const base = _chunk_row_base[static_cast<std::size_t>(j)];
        auto const end  = std::min(hi, base + _lists->chunk_rows);
        _chunk_cluster_runs[static_cast<std::size_t>(j)].push_back(
          chunk_cluster_run{static_cast<std::int32_t>(c), r - base, end - base});
        r = end;
      }
    }
    _cluster_index_built = true;
    return;
  }

  // The labels come from wherever the vectors come from, and chunk for chunk: a label's meaning
  // is its position in the corpus row order, so reading them from a second source -- a pin
  // behind a build-phase scan, say -- would be reading a different row order.
  std::unique_ptr<vector_chunk_source> build_labels;
  std::shared_ptr<const scan_manager::pinned_entry> pin;
  if (_build_side) {
    // The plan generator projects the corpus scan as [vector, emitted columns..., cluster id],
    // so the cluster column's position is arithmetic rather than a name lookup -- the same
    // arrangement that puts the vector column at 0. A `dim` of 1 gives the source a four-byte
    // row width, which is what one INT32 label per row occupies.
    // With the context, like the corpus source: a label batch the engine took to disk comes
    // back through the host space.
    build_labels =
      make_materialized_chunk_source(*_build_side,
                                     /*column_index=*/1 + _request.right.output_columns.size(),
                                     /*dim=*/1,
                                     batch_telemetry(),
                                     _sirius_ctx);
  } else {
    pin = _scan_manager->find_pinned_entry_for_duckdb_table(
      _request.right.catalog, _request.right.schema, _request.right.table);
    if (pin == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] clustering needs the corpus table '" +
        _request.right.table + "' pinned");
    }
  }

  auto const n_chunks = build_labels
                          ? build_labels->num_chunks()
                          : vss::pinned_column_chunk_count(*pin, _request.build_cluster_column);
  if (n_chunks != _corpus->num_chunks()) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] cluster column '" + _request.build_cluster_column +
      "' has " + std::to_string(n_chunks) + " chunks but the vector column has " +
      std::to_string(_corpus->num_chunks()) + "; both must come from the same corpus");
  }

  _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
  _chunk_cluster_runs.clear();
  _chunk_cluster_runs.resize(n_chunks);
  _chunk_row_base.assign(n_chunks, 0);

  // The cluster column is read to the host one chunk at a time: it is one INT32 per corpus
  // row, so even a 100M-row corpus is 400 MB, and having it host-side turns slice lookup into
  // arithmetic instead of a device round-trip on every probe run. Read per chunk rather than
  // flattened because a slice is only searchable once its own chunk is staged, so what the
  // fold needs is chunk-local rows -- a corpus row index would have to be undone again.
  std::vector<std::int32_t> labels;
  std::int64_t row_base = 0;
  for (std::size_t j = 0; j < n_chunks; ++j) {
    _chunk_row_base[j] = row_base;

    // Both staged chunks are declared here so whichever one holds the labels outlives the copy.
    staged_vector_chunk staged_build;
    vss::staged_pinned_chunk staged_pin;
    cudf::column_view labels_view;
    if (build_labels) {
      staged_build = stage_for_fold(*build_labels, j, space, stream, stream);
      labels_view  = staged_build.view;
    } else {
      staged_pin = vss::stage_pinned_column_chunk(
        *pin, _request.build_cluster_column, j, space, stream, batch_telemetry());
      labels_view = staged_pin.view;
    }
    // A pin may store the ids narrowed (compressed materialization keeps the narrowest integer
    // type that holds them), so any integer width is widened back rather than refused.
    std::unique_ptr<cudf::column> widened_labels;
    if (labels_view.type().id() != cudf::type_id::INT32) {
      if (!cudf::is_integral(labels_view.type())) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column +
                                 "' must be an integer; sirius_kmeans_assign emits cluster_id "
                                 "as INTEGER");
      }
      widened_labels = cudf::cast(labels_view,
                                  cudf::data_type{cudf::type_id::INT32},
                                  stream,
                                  cudf::get_current_device_resource_ref());
      labels_view    = widened_labels->view();
    }
    auto const rows = static_cast<std::size_t>(labels_view.size());
    if (rows == 0) { continue; }

    labels.resize(rows);
    CUDF_CUDA_TRY(cudaMemcpyAsync(labels.data(),
                                  labels_view.data<std::int32_t>(),
                                  rows * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    row_base += static_cast<std::int64_t>(rows);

    // A chunk is read as runs of one cluster each, and a cluster may come as several runs --
    // within a chunk as across chunks, since a slice carries its own chunk and nothing reads
    // across a run. A build phase's batches are ordered spans of an ORDER BY, but the stage that
    // coalesces them into chunks joins spans in the order they finish, so a chunk can be two
    // sorted runs back to back. Only a corpus never put in cluster order is refused: its runs
    // are a few rows long, and the search would visit it a few rows at a time.
    auto const runs_before = _chunk_cluster_runs[j].size();
    std::size_t start      = 0;
    for (std::size_t i = 1; i <= rows; ++i) {
      if (i < rows && labels[i] == labels[start]) { continue; }
      auto const c = labels[start];
      if (c < 0 || c >= _n_clusters) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column + "' holds id " + std::to_string(c) +
                                 ", outside the clustering's " + std::to_string(_n_clusters) +
                                 " clusters");
      }
      auto& runs = _chunk_cluster_runs[j];
      runs.push_back(
        chunk_cluster_run{c, static_cast<std::int64_t>(start), static_cast<std::int64_t>(i)});
      _cluster_rows[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(i - start);
      start = i;
    }
    auto const chunk_runs = _chunk_cluster_runs[j].size() - runs_before;
    if (chunk_runs > 1024 && rows < 8 * chunk_runs) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(j) +
        " is not stored in cluster order: " + std::to_string(chunk_runs) + " runs over " +
        std::to_string(rows) + " rows. Materialize the corpus with ORDER BY " +
        _request.build_cluster_column);
    }
  }
  if (row_base == 0) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                             _request.build_cluster_column + "' is empty");
  }
  // Only on the pinned path: there _right_total_rows is the pin's own count and exact, while on
  // the build path it is summed from per-batch sizes that a spilled batch reports in bytes, so a
  // mismatch there would mean the estimate is loose rather than that the labels are wrong.
  if (pin != nullptr && row_base != _right_total_rows) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column has " +
                             std::to_string(row_base) + " rows but the corpus has " +
                             std::to_string(_right_total_rows) +
                             "; both must come from the same pin");
  }

  _cluster_index_built = true;

  if (std::getenv("SIRIUS_VECTOR_JOIN_PRUNE_DEBUG") != nullptr) {
    std::size_t empty = 0;
    std::size_t runs  = 0;
    for (auto const rows : _cluster_rows) {
      if (rows == 0) { ++empty; }
    }
    for (auto const& per_chunk : _chunk_cluster_runs) {
      runs += per_chunk.size();
    }
    // The clustering is session state and cuvs::cluster::kmeans::fit is not bit-stable across
    // processes -- roughly one session in six converges to a different centroid set. The probe
    // side is assigned from those centroids at join time, so two approximate runs are only
    // comparable when this hash agrees; without it a re-fit reads as a result regression.
    std::uint64_t centroid_hash = 1469598103934665603ull;
    {
      auto const nvals =
        static_cast<std::size_t>(_n_clusters) * static_cast<std::size_t>(_request.dim);
      std::vector<float> host_centroids(nvals);
      auto const values = _centroids->view().child(cudf::lists_column_view::child_column_index);
      CUDF_CUDA_TRY(cudaMemcpyAsync(host_centroids.data(),
                                    values.data<float>(),
                                    nvals * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      for (auto const value : host_centroids) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        centroid_hash = (centroid_hash ^ bits) * 1099511628211ull;
      }
    }
    std::fprintf(
      stderr, "[vecjoin] centroids=%016llx\n", static_cast<unsigned long long>(centroid_hash));
    std::fprintf(stderr,
                 "[vecjoin] cluster index: %ld clusters over %ld rows in %zu chunks, %zu runs, "
                 "%zu empty\n",
                 static_cast<long>(_n_clusters),
                 static_cast<long>(row_base),
                 n_chunks,
                 runs,
                 empty);
  }
}

void sirius_physical_vector_join_stream::ensure_earlier_keys(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_earlier_keys_built) { return; }
  if (_right_pin == nullptr || _left_pin == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] earlier_by needs both tables pinned");
  }
  auto const bytes = static_cast<std::size_t>(_right_total_rows) * sizeof(std::int64_t);
  // Every task of the query reads them, so they are allocated the way the lists are: on the
  // default stream, outside any one task's.
  auto const persistent    = cudf::get_default_stream();
  auto const persistent_mr = space.get_default_allocator();
  // Row positions are their own keys: nothing is read, and over lists the row map is the keys.
  // A probe task only has to know where its chunk starts, from the chunks' own row counts (the
  // chunk source's are estimates from byte sizes, good for a reservation and not for an order).
  std::unique_ptr<rmm::device_buffer> keys;
  if (_request.key_is_rowid) {
    std::vector<std::int64_t> base{0};
    if (_left_pin->tier == cucascade::memory::Tier::HOST) {
      for (auto const& chunk : _left_pin->host_chunks) {
        auto const& columns = uncompressed_host_chunk(*chunk).get_host_table()->columns;
        base.push_back(base.back() + (columns.empty() ? 0 : columns.front().num_rows));
      }
    } else {
      for (auto const& view :
           vss::pinned_column_chunk_views(*_left_pin, _request.left.column, space)) {
        base.push_back(base.back() + view.size());
      }
    }
    _probe_row_base = std::move(base);
  } else {
    auto const& name    = _request.earlier_by;
    auto const n_chunks = vss::pinned_column_chunk_count(*_right_pin, name);
    keys                = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
    std::int64_t row    = 0;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      auto const staged =
        vss::stage_pinned_column_chunk(*_right_pin, name, j, space, stream, batch_telemetry());
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (row + rows > _right_total_rows) { break; }
      copy_earlier_keys(
        staged.view, static_cast<std::int64_t*>(keys->data()) + row, name, stream, mr);
      row += rows;
    }
    if (row != _right_total_rows) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                               "' does not hold the corpus's " + std::to_string(_right_total_rows) +
                               " rows");
    }
  }
  if (_lists != nullptr) {
    std::unique_ptr<rmm::device_buffer> layout;
    void const* layout_keys = _lists->row_ids->data();
    if (keys) {
      layout = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
      vss::gather_bytes(keys->data(),
                        sizeof(std::int64_t),
                        static_cast<std::int64_t const*>(_lists->row_ids->data()),
                        _right_total_rows,
                        layout->data(),
                        stream);
      layout_keys = layout->data();
    }
    // Lists keep the pin's row order, so a corpus stored in key order has ascending keys within
    // each list, and row positions always do. Checked rather than assumed: the cut it allows
    // would drop pairs otherwise.
    std::vector<std::int64_t> host(static_cast<std::size_t>(_right_total_rows));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(host.data(), layout_keys, bytes, cudaMemcpyDefault, stream.get()));
    stream.sync();
    bool ascending = true;
    for (std::size_t c = 0; ascending && c + 1 < _lists->offsets.size(); ++c) {
      auto const first = host.begin() + _lists->offsets[c];
      auto const last  = host.begin() + _lists->offsets[c + 1];
      ascending        = std::is_sorted(first, last);
    }
    if (ascending) { _layout_key_host = std::move(host); }
    _layout_key = std::move(layout);
  }
  _corpus_key         = std::move(keys);
  _earlier_keys_built = true;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_vector_join_stream::execute"};
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (_init_error) { std::rethrow_exception(_init_error); }
  }

  auto const* join_in = dynamic_cast<const vector_join_stream_input*>(&input_data);
  if (join_in == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream::execute] expected vector_join_stream_input; got " +
      std::string(typeid(input_data).name()));
  }
  auto* mem_space = join_in->get_gpu_memory_space();
  if (mem_space == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream::execute] no memory space set; prepare_for_processing "
      "was not called");
  }

  auto const left_idx = join_in->left_idx();
  auto const dim      = _request.dim;
  // A capped task keeps its admission ticket until the materialize stage is done with the output.
  auto const output = [&](std::vector<std::shared_ptr<cucascade::data_batch>> batches)
    -> std::unique_ptr<operator_data> {
    if (join_in->ticket()) {
      return std::make_unique<vector_join_stream_output>(
        std::move(batches), left_idx, join_in->ticket());
    }
    return std::make_unique<partitioned_operator_data>(std::move(batches), left_idx);
  };
  if (_request.probe_scalar && _scalar_probe_rows != 1) {
    throw std::runtime_error(
      _scalar_probe_rows > 1
        ? "More than one row returned by a subquery used as an expression - scalar subqueries can "
          "only return a single row."
        : "sirius vector join: the scalar subquery giving the query vector returned no rows");
  }
  auto const mr = mem_space->get_default_allocator();

  // Held for the whole task: every corpus chunk is searched against this probe chunk. A copy
  // staged back from the host is freed on the compute stream (the chunk sources rebind it), so
  // dropping it as execute returns, before the task's stream sync, is ordered behind the searches.
  // A block's pieces are cut from their chunks into one probe matrix, and the chunks dropped.
  probe_block const* const block = join_in->block() ? &_blocks[*join_in->block()] : nullptr;
  staged_vector_chunk staged_probe;
  std::unique_ptr<cudf::column> block_probe;
  if (block == nullptr) {
    staged_probe = _probe->stage_for_task(left_idx, *mem_space, stream);
  } else {
    std::vector<staged_vector_chunk> chunks;
    std::vector<cudf::column_view> cuts;
    chunks.reserve(block->pieces.size());
    for (auto const& piece : block->pieces) {
      chunks.push_back(_probe->stage_for_task(piece.chunk, *mem_space, stream));
      cuts.push_back(cudf::slice(chunks.back().view,
                                 {static_cast<cudf::size_type>(piece.begin),
                                  static_cast<cudf::size_type>(piece.end)},
                                 stream)
                       .front());
    }
    block_probe = cudf::concatenate(cuts, stream, mr);
  }
  auto const probe_view = block != nullptr ? block_probe->view() : staged_probe.view;
  auto const queries    = vss::list_column_as_dataset_view(probe_view, dim);
  auto const n_left     = static_cast<std::int64_t>(queries.extent(0));
  // An empty probe batch joins to nothing; the search libraries refuse a zero-row query matrix.
  if (n_left == 0) {
    std::vector<std::unique_ptr<cudf::column>> empty_cols;
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32}));
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32}));
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    batches.push_back(sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(empty_cols)), *mem_space, stream, batch_telemetry()));
    return output(std::move(batches));
  }

  // Every mode is served by searching each left row to some depth and then deciding which
  // of those candidates survive. The depth differs: global top-k needs k_global per left
  // row (a single left row may own the entire global answer), and threshold needs a cap on
  // how many in-range neighbours one left row may have, which is what k supplies there.
  auto const k_join = std::min<std::int64_t>(_request.k, _right_total_rows);
  vss::column_size(n_left * k_join, "vector join output");
  // A top-k task whose estimate exceeds the whole device cannot fit however much memory is
  // released, so it is refused here, once, instead of through every out-of-memory retry of the
  // executor (k = 32,768 over 10,000 probes used to retry for ~5 s before failing). The routing
  // term of a clustered search only paces admission; it is not exact enough to refuse on. The rest
  // is within ~10% of the peak, and pinned tables hold part of the device, so the bar is 90% of it.
  if (_request.mode != vss::vector_join_mode::threshold) {
    auto const need = block != nullptr
                        ? estimate_for_rows(static_cast<std::size_t>(block->rows), false)
                        : per_left_batch_estimate(left_idx, /*with_routing=*/false);
    if (static_cast<double>(need) > 0.9 * static_cast<double>(mem_space->get_max_memory())) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] k = " + std::to_string(k_join) + " over " +
        std::to_string(n_left) + " probe rows needs ~" +
        std::format("{:.1f}", need / 1073741824.0) + " GiB on the device, more than 90% of its (" +
        std::format("{:.1f}", mem_space->get_max_memory() / 1073741824.0) +
        " GiB); ask for a smaller k or join fewer probe rows at a time");
    }
  }

  raft::device_resources res{stream};
  auto const exact_unexpanded = _request.search_mode == vss::vector_join_search_mode::exact;
  auto const metric =
    vss::join_selection_distance_type_from_metric(_request.metric, exact_unexpanded);

  // Running [n_left x k_join] accumulator. Seeded by the first right batch, then
  // every later batch is folded in and released, so peak device memory does not
  // grow with the number of right batches.
  std::unique_ptr<cudf::column> acc_neighbors;
  std::unique_ptr<cudf::column> acc_distances;

  // A radius join needs no fold. Top-k folds because chunk j+1 can displace chunk j's winners,
  // so a running [n_left, k] merge is unavoidable; "within eps" is independent per chunk, so a
  // chunk's surviving edges are final when produced and the chunks only have to be concatenated.
  // That is why this path accumulates ragged edge lists instead of a fixed-width block, and why
  // it has no k -- and therefore none of the k <= 1024 ceiling that knn_merge_parts imposes.
  bool const radius_join = _request.mode == vss::vector_join_mode::threshold;
  // A count-only statement never sees the pairs: each part is counted and dropped, and the task
  // ends with one BIGINT row, the count, in place of the edge lists and host pieces below.
  bool const count_only = radius_join && _request.count_only;
  std::vector<std::unique_ptr<cudf::column>> radius_left, radius_neighbors, radius_distances;
  // A threshold's answer can outgrow the device. Once the pairs held on it (16 B each) pass a
  // budget they are closed into an output batch and moved to host memory, the way the downgrade
  // executor spills a batch waiting between operators; materialize takes the batches one at a time,
  // so only the host pool bounds the answer. Past host and device together nothing can hold it,
  // and an out-of-memory retry would only re-fold the corpus to the same point.
  std::vector<std::shared_ptr<::cucascade::data_batch>> offloaded;
  std::int64_t held_pairs  = 0;
  std::int64_t total_pairs = 0;
  float radius_scale       = 1.0f;  // unit-row cosine search reports twice the cosine distance
  cucascade::memory::memory_space const* host_space = nullptr;
  if (_sirius_ctx != nullptr) {
    for (auto const* h : _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
           cucascade::memory::Tier::HOST)) {
      if (host_space == nullptr || h->get_available_memory() > host_space->get_available_memory()) {
        host_space = h;
      }
    }
  }
  // Pairs stay on the device while closing them (a concatenate, as much again) and the next search
  // still fit in what this task can allocate; past that they move to host. A fixed share of the
  // device moved answers that fit (379M pairs on SIFT1M: 0.44 -> 1.24 s).
  std::optional<std::int64_t> flush_pairs;
  if (auto const* env = std::getenv("SIRIUS_VSS_RADIUS_FLUSH_PAIRS")) {
    flush_pairs = std::max<std::int64_t>(1, std::atoll(env));
  }
  auto const next_search_room = mem_space->get_max_memory() / 8;
  auto must_flush             = [&] {
    if (flush_pairs) { return held_pairs > *flush_pairs; }
    if (held_pairs < (std::int64_t{1} << 20)) { return false; }
    auto const held_bytes = static_cast<std::size_t>(held_pairs) * 16;
    return held_bytes + next_search_room > mem_space->get_available_memory(stream);
  };
  auto const max_pairs = static_cast<std::int64_t>(
    ((host_space != nullptr ? host_space->get_max_memory() : 0) + mem_space->get_max_memory() / 2) /
    16);
  auto flush_radius = [&]() {
    if (radius_left.empty()) { return; }
    auto concat = [&](std::vector<std::unique_ptr<cudf::column>>& parts) {
      std::unique_ptr<cudf::column> out;
      if (parts.size() == 1) {
        out = std::move(parts.front());
      } else {
        std::vector<cudf::column_view> views;
        for (auto const& c : parts) {
          views.push_back(c->view());
        }
        out = cudf::concatenate(views, stream, mr);
      }
      parts.clear();
      return out;
    };
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(concat(radius_left));
    cols.push_back(concat(radius_neighbors));
    cols.push_back(concat(radius_distances));
    if (radius_scale != 1.0f) {
      vss::scale_in_place(
        cols[2]->mutable_view().data<float>(), cols[2]->size(), radius_scale, stream);
    }
    auto piece = sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, batch_telemetry());
    piece->to_mutable().convert_to<cucascade::host_data_representation>(
      sirius::converter_registry::get(), host_space, stream);
    offloaded.push_back(std::move(piece));
    SIRIUS_LOG_DEBUG(
      "[sirius_physical_vector_join_stream] left batch {}: {} threshold pairs moved "
      "to host memory (piece {})",
      left_idx,
      held_pairs,
      offloaded.size());
    held_pairs = 0;
  };
  auto note_radius_part = [&](std::int64_t pairs) {
    held_pairs += pairs;
    total_pairs += pairs;
    if (!count_only && total_pairs > max_pairs) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] the pairs within the threshold reach " +
        std::to_string(total_pairs) + " for one probe batch, more than host and device memory " +
        "can hold as output (~" + std::to_string(max_pairs) + "); tighten the threshold or join " +
        "fewer probe rows at a time");
    }
    if (host_space != nullptr && !count_only && must_flush()) { flush_radius(); }
  };
  // The kernel works in distance space. For cosine with a similarity threshold the user's
  // "score >= eps" is the same set as "distance <= 1 - eps"; for a distance threshold it is eps
  // directly. Identical to what the shape_threshold path below computes.
  auto const radius_eps = _request.output_type == vss::vector_join_output_type::similarity
                            ? static_cast<float>(1.0 - _request.eps)
                            : static_cast<float>(_request.eps);

  // A threshold join asked for the pairs in one order only (earlier_by / other_by) keeps a pair
  // by its two rows' keys; candidate ids are pin rows, or over inexact lists their layout rows.
  bool const keyed = radius_join && !_request.earlier_by.empty();
  // A best-match join folds every pair it finds into one (distance, id) per probe row and emits
  // those at the end, through the pieces a plain threshold join's pairs leave by.
  bool const best_only = radius_join && _request.best_only && !count_only;
  std::optional<rmm::device_uvector<std::uint32_t>> best_order, best_scratch;
  std::optional<rmm::device_uvector<std::int64_t>> best_ids, probe_keys;
  std::unique_ptr<cudf::column> probe_positions;
  vss::earlier_keys pin_keys{}, layout_keys{};
  // Whether the fold's ids are layout rows of the lists, and its distances squared, at the end.
  bool best_ids_are_layout = false, best_take_sqrt = false;
  std::int64_t best_rescored = 0;
  // Set when the lists' keys ascend within each list: no row at or past probe_key_max can be
  // earlier than any probe row of this task, so each list is searched only up to there.
  std::int64_t const* earlier_cut = nullptr;
  std::int64_t probe_key_max      = 0;
  if (best_only) {
    best_order.emplace(static_cast<std::size_t>(n_left), stream, mr);
    best_scratch.emplace(static_cast<std::size_t>(n_left), stream, mr);
    best_ids.emplace(static_cast<std::size_t>(n_left), stream, mr);
    vss::best_match_reset(best_order->data(), best_ids->data(), n_left, stream);
  }
  if (keyed) {
    ensure_earlier_keys(*mem_space, stream, mr);
    // This task's probe rows are chunk left_idx of the pinned probe table.
    std::int64_t const* probe_key = nullptr;
    if (_request.key_is_rowid) {
      if (left_idx + 1 >= _probe_row_base.size() ||
          _probe_row_base[left_idx + 1] - _probe_row_base[left_idx] != n_left) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] probe chunk " +
                                 std::to_string(left_idx) + " holds " + std::to_string(n_left) +
                                 " rows, not what the pin records for it");
      }
      auto const first_row = _probe_row_base[left_idx];
      cudf::numeric_scalar<std::int64_t> const first(first_row, true, stream),
        step(1, true, stream);
      probe_positions =
        cudf::sequence(static_cast<cudf::size_type>(n_left), first, step, stream, mr);
      probe_key     = probe_positions->view().data<std::int64_t>();
      probe_key_max = first_row + n_left - 1;
    } else {
      probe_keys.emplace(static_cast<std::size_t>(n_left), stream, mr);
      auto const staged = vss::stage_pinned_column_chunk(
        *_left_pin, _request.earlier_by, left_idx, *mem_space, stream, batch_telemetry());
      if (static_cast<std::int64_t>(staged.view.size()) != n_left) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] earlier_by column '" + _request.earlier_by +
          "' and the probe vectors are chunked differently; both must come from the same pin");
      }
      copy_earlier_keys(staged.view, probe_keys->data(), _request.earlier_by, stream, mr);
      probe_key = probe_keys->data();
    }
    pin_keys = {probe_key,
                _corpus_key ? static_cast<std::int64_t const*>(_corpus_key->data()) : nullptr,
                _request.key_differs};
    if (_lists != nullptr) {
      layout_keys = {probe_key,
                     static_cast<std::int64_t const*>(_layout_key ? _layout_key->data()
                                                                  : _lists->row_ids->data()),
                     _request.key_differs};
    }
    // SIRIUS_VSS_EARLIER_CUT=0 searches the whole lists, the A/B for the cut.
    bool const cut_enabled = [] {
      auto const* v = std::getenv("SIRIUS_VSS_EARLIER_CUT");
      return v == nullptr || std::string_view{v} != "0";
    }();
    if (cut_enabled && !_request.key_differs && !_layout_key_host.empty()) {
      if (!_request.key_is_rowid) {
        std::vector<std::int64_t> host(static_cast<std::size_t>(n_left));
        CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                      probe_keys->data(),
                                      host.size() * sizeof(std::int64_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        stream.sync();
        probe_key_max = *std::max_element(host.begin(), host.end());
      }
      earlier_cut = _layout_key_host.data();
    }
  }
  auto fold_best = [&](std::int32_t const* rows,
                       std::int64_t const* ids,
                       float const* distances,
                       std::int64_t n,
                       float max_distance,
                       vss::earlier_keys keys,
                       float* bound_rows) {
    vss::best_match_fold(rows,
                         ids,
                         distances,
                         n,
                         max_distance,
                         keys,
                         best_order->data(),
                         best_ids->data(),
                         best_scratch->data(),
                         n_left,
                         bound_rows,
                         stream);
  };
  // A search that returns finished pairs (exact distances, pin-row ids): the ones the keys keep
  // join the answer, or only its count.
  auto keep_keyed =
    [&](std::int32_t const* rows, std::int64_t const* ids, float const* distances, std::int64_t n) {
      auto kept        = vss::take_pairs(rows,
                                  ids,
                                  distances,
                                  n,
                                  pin_keys,
                                  std::numeric_limits<float>::infinity(),
                                  nullptr,
                                  false,
                                  stream,
                                  mr);
      auto const pairs = static_cast<std::int64_t>(kept.rows.size());
      if (pairs == 0) { return; }
      if (!count_only) {
        radius_left.push_back(std::make_unique<cudf::column>(
          std::move(kept.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
        radius_neighbors.push_back(std::make_unique<cudf::column>(
          std::move(kept.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
        radius_distances.push_back(std::make_unique<cudf::column>(
          std::move(kept.distances), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
      }
      note_radius_part(pairs);
    };
  auto emit_best = [&] {
    if (!best_only) { return; }
    auto best = vss::best_match_emit(
      best_order->data(),
      best_ids->data(),
      n_left,
      best_ids_are_layout ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr,
      best_take_sqrt,
      stream,
      mr);
    auto const pairs = static_cast<std::int64_t>(best.rows.size());
    if (pairs == 0) { return; }
    radius_left.push_back(std::make_unique<cudf::column>(
      std::move(best.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    radius_neighbors.push_back(std::make_unique<cudf::column>(
      std::move(best.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    radius_distances.push_back(std::make_unique<cudf::column>(
      std::move(best.distances), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    note_radius_part(pairs);
  };

  // Rows the exhaustive fold searched; a corpus with none has nothing to join against.
  std::int64_t exhaustive_rows_seen = 0;

  // The clustered path replaces the whole-corpus fold below. It is a separate branch rather
  // than a predicate inside it because the two iterate different things: the exhaustive fold
  // walks corpus chunks, while this walks (probe run x neighbouring cluster) pairs.
  if (_cagra != nullptr) {
    // One graph search for the whole probe batch; the index holds the corpus, so no chunk of it
    // is staged, and its ids are already pin rows.
    auto knn = vss::search_cagra_index(
      res, *_cagra->index, queries, k_join, static_cast<std::size_t>(_request.itopk_size), mr);
    acc_neighbors = std::move(knn.neighbors);
    acc_distances = std::move(knn.distances);
  } else if (_centroids != nullptr) {
    auto const dbg = std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr;
    auto phase_t0  = std::chrono::steady_clock::now();
    auto phase     = [&](const char* name) {
      if (!dbg) { return; }
      stream.sync();
      auto const now = std::chrono::steady_clock::now();
      std::fprintf(
        stderr,
        "[vecjoin-phase] %-22s %8.3f s, device in use %.2f GiB\n",
        name,
        std::chrono::duration<double>(now - phase_t0).count(),
        static_cast<double>(mem_space->get_max_memory() - mem_space->get_available_memory(stream)) /
          1073741824.0);
      phase_t0 = now;
    };

    ensure_cluster_index(*mem_space, stream, mr);
    phase("cluster index");

    // Lists of unit rows answer a cosine join as L2 over unit vectors, |q - x|^2 = 2 (1 - cos):
    // the probe rows are normalized too, the radius doubled, and the distances halved at the end.
    // Routing below keeps the join's metric; it only picks clusters.
    bool const unit_cosine = _lists != nullptr && _lists->unit_rows;
    if (unit_cosine && _request.metric != "cosine") {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] cluster lists built with metric => 'cosine' hold "
        "unit rows and answer only cosine joins; rebuild them without it for an " +
        _request.metric + " join");
    }
    if (unit_cosine) { radius_scale = 0.5f; }
    auto const search_metric = unit_cosine ? cuvs::distance::DistanceType::L2Expanded : metric;
    auto const search_radius = unit_cosine ? 2.f * radius_eps : radius_eps;
    std::optional<rmm::device_uvector<float>> unit_probe;
    if (unit_cosine) {
      unit_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      vss::normalize_rows(queries.data_handle(), n_left, dim, unit_probe->data(), stream);
    }
    auto const search_queries = unit_cosine ? raft::make_device_matrix_view<const float, int64_t>(
                                                unit_probe->data(), n_left, dim)
                                            : queries;

    auto const n_probes = std::clamp<std::int64_t>(_request.n_probes, 1, _n_clusters);

    // Each probe row picks its own n_probes nearest centroids, the way an IVF index routes a
    // query. Routing a whole probe cluster through its centroid's nearest centroids kept a
    // run contiguous, but a row at the edge of its cluster has its neighbours next door, and
    // that cost about 3x the probes at equal recall. Contiguity comes back below by sorting
    // the (row, cluster) edges by cluster instead.
    vss::assignment_spec routing;
    routing.n_probes = n_probes;
    auto assignment  = vss::assign_to_centroids(
      res, probe_view, _centroids->view(), dim, routing, 0, metric, stream, mr);
    auto const n_edges = n_left * n_probes;  // row-major [n_left x n_probes]
    phase("assign probe->clusters");

    // A row whose clusters cannot supply k is refused before a single search is issued, rather
    // than after the merge has silently padded its answer out with misses. The edge list is
    // row-major, so a row's clusters are n_probes consecutive entries.
    std::vector<std::int32_t> host_edges(static_cast<std::size_t>(n_edges));
    CUDF_CUDA_TRY(cudaMemcpyAsync(host_edges.data(),
                                  assignment.cluster_ids->view().data<std::int32_t>(),
                                  host_edges.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    std::vector<bool> wanted(static_cast<std::size_t>(_n_clusters), false);
    std::vector<std::int64_t> edge_begin(static_cast<std::size_t>(_n_clusters) + 1, 0);
    for (std::int64_t r = 0; r < n_left; ++r) {
      std::int64_t candidates = 0;
      for (std::int64_t t = 0; t < n_probes; ++t) {
        auto const c = host_edges[static_cast<std::size_t>(r * n_probes + t)];
        if (c < 0 || c >= _n_clusters) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                                   std::to_string(r) + " was routed to cluster id " +
                                   std::to_string(c) + ", outside the clustering's " +
                                   std::to_string(_n_clusters) + " clusters");
        }
        ++edge_begin[static_cast<std::size_t>(c) + 1];
        auto const rows = _cluster_rows[static_cast<std::size_t>(c)];
        candidates += rows;
        if (rows > 0) { wanted[static_cast<std::size_t>(c)] = true; }
      }
      if (candidates == 0) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                                 std::to_string(r) + " reached no non-empty corpus cluster");
      }
      if (candidates < k_join) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                                 std::to_string(r) + " reaches only " + std::to_string(candidates) +
                                 " corpus rows, fewer than k=" + std::to_string(k_join) +
                                 "; raise n_probes or cluster with fewer, larger clusters");
      }
    }
    for (std::size_t c = 0; c < static_cast<std::size_t>(_n_clusters); ++c) {
      edge_begin[c + 1] += edge_begin[c];
    }
    std::vector<std::int64_t> nearest_edges(static_cast<std::size_t>(_n_clusters), 0);
    for (std::int64_t r = 0; r < n_left; ++r) {
      ++nearest_edges[static_cast<std::size_t>(host_edges[static_cast<std::size_t>(r * n_probes)])];
    }
    phase("edges to host");

    // Sorted by cluster, each cluster's rows are one contiguous range of the edge list. That
    // range is what a slice's search gathers its queries from and what its answer folds back
    // through. Only the per-cluster counts are needed to place the ranges, and those are
    // already on the host, so the sorted labels never come back.
    // Within a cluster, the rows for which it is the nearest cluster come first: the bounded search
    // below seeds every row from its nearest cluster before it searches any of the others. Rows
    // then run in probe order, which keeps a tile's probe-row loads close together.
    cudf::numeric_scalar<std::int32_t> const edge0(0, true, stream), edge_step(1, true, stream);
    cudf::numeric_scalar<std::int32_t> const probes_scalar(
      static_cast<std::int32_t>(n_probes), true, stream);
    auto const edge_ids =
      cudf::sequence(static_cast<cudf::size_type>(n_edges), edge0, edge_step, stream, mr);
    auto const edge_rank = cudf::binary_operation(edge_ids->view(),
                                                  probes_scalar,
                                                  cudf::binary_operator::MOD,
                                                  cudf::data_type{cudf::type_id::INT32},
                                                  stream,
                                                  mr);
    cudf::numeric_scalar<std::int32_t> const rank0(0, true, stream);
    auto const later_edge = cudf::binary_operation(edge_rank->view(),
                                                   rank0,
                                                   cudf::binary_operator::GREATER,
                                                   cudf::data_type{cudf::type_id::BOOL8},
                                                   stream,
                                                   mr);
    auto const order      = cudf::sorted_order(
      cudf::table_view{
             {assignment.cluster_ids->view(), later_edge->view(), assignment.row_ids->view()}},
      {},
      {},
      stream,
      mr);
    auto const sorted      = cudf::gather(cudf::table_view{{assignment.row_ids->view()}},
                                     order->view(),
                                     cudf::out_of_bounds_policy::DONT_CHECK,
                                     stream,
                                     mr);
    auto const sorted_rows = sorted->get_column(0).view();  // INT64 probe row per edge
    phase("sort edges");

    // The prune, made explicit: a chunk holding no cluster any row wants is never staged, so
    // an out-of-core clustered corpus pays no transfer for the part it skips.
    std::vector<std::size_t> needed_chunks;
    for (std::size_t j = 0; j < _chunk_cluster_runs.size(); ++j) {
      for (auto const& slice : _chunk_cluster_runs[j]) {
        if (wanted[static_cast<std::size_t>(slice.cluster)]) {
          needed_chunks.push_back(j);
          break;
        }
      }
    }

    // A miss -- id -1 at infinite distance -- is what the accumulator is seeded with, so a row's
    // first answer merges against nothing. It can only survive the fold when a row had fewer
    // than k real candidates, which was refused above.
    cudf::numeric_scalar<std::int64_t> const miss_id(-1, true, stream);
    cudf::numeric_scalar<float> const miss_distance(
      std::numeric_limits<float>::infinity(), true, stream);

    // The per-slice query matrix, sized for the busiest cluster and reused by every slice: the
    // slices are issued in stream order, so each one's gather waits for the last one's search.
    std::int64_t max_routed = 0;
    for (std::size_t c = 0; c < static_cast<std::size_t>(_n_clusters); ++c) {
      max_routed = std::max(max_routed, edge_begin[c + 1] - edge_begin[c]);
    }
    rmm::device_uvector<float> routed_queries(
      static_cast<std::size_t>(max_routed * dim), stream, mr);
    auto const* routed_rows = sorted_rows.data<std::int64_t>();

    // Running [n_left x k_join] accumulator in the caller's row order, seeded with misses so
    // a row's first answer merges against nothing. Each slice folds its answer in through the
    // rows it served, so device memory does not grow with n_probes: a row's answers from its
    // n_probes clusters never coexist.
    {
      auto const total = vss::column_size(n_left * k_join, "vector join output");
      acc_neighbors    = cudf::make_column_from_scalar(miss_id, total, stream, mr);
      acc_distances    = cudf::make_column_from_scalar(miss_distance, total, stream, mr);
    }

    // Staging runs on its own stream so the next needed chunk's H2D overlaps this one's
    // compute, exactly as in the exhaustive fold below.
    std::optional<rmm::cuda_stream> staging_stream;
    if (_corpus->is_streaming()) { staging_stream.emplace(); }
    auto const stage_on = staging_stream ? *staging_stream : stream;
    borrow_window borrowed{stream};
    auto release_staged = [&](staged_vector_chunk& chunk) {
      if (chunk.owner) {
        auto mut = chunk.owner->to_mutable();
        mut.rebind_stream(stream);
      }
      if (chunk.buffer) { chunk.buffer->set_stream(stream); }
      if (chunk.reader) { borrowed.hold(std::move(*chunk.reader)); }
      chunk = staged_vector_chunk{};
    };

    bool const bound_gemm_enabled = [] {
      auto const* v = std::getenv("SIRIUS_VSS_BOUND_GEMM");
      return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    // Byte-valued lists, searched by a byte-valued probe side, run on the int8 tensor cores
    // straight from the stored bytes: no chunk is widened, the row norms were
    // computed at build time, and every dot product is exact. Only the probe is converted, once.
    // A radius join has only the bounded form of that search.
    bool const l2 = search_metric == cuvs::distance::DistanceType::L2Expanded ||
                    search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
    // INT8 codes are only ever answered by the bounded search below, which filters with them and
    // re-scores what passes in FP32; decoded on their own they would give approximate distances.
    bool const codes_int8 = _lists != nullptr && _lists->encoding == vss::list_encoding::int8;
    if (codes_int8 &&
        !(gemm_search_enabled() && bound_gemm_enabled && l2 && _lists->has_exact_rows() &&
          _lists->row_sq != nullptr && vss::bound_filter_int8_supports(dim))) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] int8 cluster lists answer only l2 joins through the "
        "bounded search (vector width a multiple of 16, at most 256, and the FP32 rows kept); "
        "rebuild the lists with storage => 'float16' or 'float32'");
    }
    bool int8_search =
      gemm_search_enabled() && _lists != nullptr &&
      (!radius_join || (bound_gemm_enabled && vss::bound_filter_int8_supports(dim))) &&
      (_lists->encoding == vss::list_encoding::uint8 || codes_int8) && _lists->row_sq != nullptr &&
      l2 && dim % 4 == 0;
    std::optional<rmm::device_uvector<std::int8_t>> probe_i8, routed_i8;
    std::optional<rmm::device_uvector<std::int32_t>> probe_sq, routed_sq;
    // The rotated probe lives as long as its codes: freed while the quantize reading it is still
    // queued, its memory went to a concurrent task (one task per probe chunk) and corrupted them.
    std::optional<rmm::device_uvector<float>> probe_code_error, rotated_probe;
    if (int8_search && !codes_int8) {
      rmm::device_uvector<unsigned long long> non_bytes(1, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(non_bytes.data(), 0, sizeof(unsigned long long), stream.get()));
      vss::count_non_uint8(search_queries.data_handle(), n_left * dim, non_bytes.data(), stream);
      unsigned long long non_bytes_host = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&non_bytes_host,
                                    non_bytes.data(),
                                    sizeof(non_bytes_host),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      int8_search = non_bytes_host == 0;
    }
    if (int8_search) {
      probe_i8.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      probe_sq.emplace(static_cast<std::size_t>(n_left), stream, mr);
      routed_i8.emplace(static_cast<std::size_t>(max_routed * dim), stream, mr);
      routed_sq.emplace(static_cast<std::size_t>(max_routed), stream, mr);
      if (codes_int8) {
        // The probe gets the lists' codes too, and its own exact coding error per row -- rotated
        // first, like the rows, when the lists were (the FP32 re-score keeps the unrotated probe).
        probe_code_error.emplace(static_cast<std::size_t>(n_left), stream, mr);
        if (_lists->code_rotation) {
          rotated_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
          vss::rotate_rows(search_queries.data_handle(),
                           n_left,
                           dim,
                           static_cast<float const*>(_lists->code_rotation->data()),
                           rotated_probe->data(),
                           stream);
        }
        vss::quantize_rows_int8(
          rotated_probe ? rotated_probe->data() : search_queries.data_handle(),
          n_left,
          dim,
          static_cast<float const*>(_lists->code_offset->data()),
          _lists->code_scale,
          probe_i8->data(),
          probe_code_error->data(),
          nullptr,
          stream,
          _lists->code_rotation ? vss::rotation_slack(dim) : 0.f);
      } else {
        vss::narrow_to_shifted_int8(
          search_queries.data_handle(), n_left * dim, probe_i8->data(), stream);
      }
      vss::int8_row_sq_norms(probe_i8->data(), n_left, dim, probe_sq->data(), stream);
    }

    // Bounded search: sweep 0 searches each row's nearest cluster and folds as usual, which gives
    // every row a k-th distance; sweep 1 searches the remaining clusters with a GEMM that keeps
    // only pairs under that bound, so the scores of the other n_probes - 1 clusters never reach
    // memory. Distances stay squared until the end, where the bound is compared.
    // A radius join is the same search with the radius as every row's bound, in one sweep: there
    // is no k-th distance to seed, and a pair under the bound is final when found.
    // Lists on the device can seed sweep 0 (below), which makes even one probe a bounded search.
    bool const seed_enabled = [] {
      auto const* v = std::getenv("SIRIUS_VSS_SEED");
      return v == nullptr || std::string_view{v} != "0";
    }();
    // A seed for inexact rows (INT8 codes, FLOAT16) is raised by the coding error and its survivors
    // are re-scored, so a sample of a large cluster seeds too loosely to pay: past ~20 samples'
    // worth of rows per cluster (Deep100M, ~97k rows a cluster: 0.39 -> 0.86 s at 10k probes) the
    // GEMM sweep's exact k-th is cheaper. Lossless UINT8 rows seed exactly at any cluster size.
    bool const small_clusters =
      _lists != nullptr && !_lists->offsets.empty() &&
      _lists->offsets.back() <=
        static_cast<std::int64_t>(_lists->offsets.size() - 1) * 20 * vss::kSeedSample;
    // The sample is scored on CUDA cores, so past a small batch the GEMM sweep (tensor cores) is
    // cheaper even when the bound is good (470k DataComp rows, d = 768, k = 2: 1.07 s seeded vs
    // 0.76 s). The A5000's 2^21 probe values moves with the device's CUDA-core : INT8 tensor ratio.
    auto const& scale      = vss::current_device_scale();
    bool const small_batch = static_cast<double>(n_left) * static_cast<double>(dim) <=
                             static_cast<double>(std::int64_t{1} << 21) * scale.fp32 / scale.int8;
    // A single list -- the exact join's compact layout, no partitioning -- lowers each row's bound
    // as its bounded sweep goes: every slice is cut into pieces whose merge points double from the
    // first piece, and what passes is merged before the next, so after the first pieces the filter
    // runs under a bound near the final one (Deep10M INT8, 10k probes: 0.33 s, against 0.37 s
    // through its best partitioning). On the device the seed's sample bounds the first piece; host
    // lists, with no device rows to sample, start from an unbounded first piece instead. Either way
    // the first piece is cut to the batch, so that what it lets through -- every row of an
    // unbounded piece, about k per sample's worth under the seed -- stays near 2^24 pairs: a 1M-row
    // probe batch over host lists would otherwise buffer a billion. Later pieces pass about k a
    // row. SIRIUS_VSS_RUNNING_BOUND=<rows> sets the first piece for any lists, 0 turns it off.
    std::int64_t const running_bound_rows = [&] {
      if (auto const* v = std::getenv("SIRIUS_VSS_RUNNING_BOUND"); v != nullptr) {
        return std::max<std::int64_t>(0, std::atoll(v));
      }
      if (_lists == nullptr || _lists->offsets.size() != 2) { return std::int64_t{0}; }
      constexpr std::int64_t kFirstPiecePairs = std::int64_t{1} << 24;
      auto const rows                         = std::max<std::int64_t>(n_left, 1);
      auto const at_least                     = std::max<std::int64_t>(4 * k_join, 64);
      // The upper bounds give way to at_least for a large k (std::clamp needs lo <= hi).
      return _lists->tier == cucascade::memory::Tier::GPU
               ? std::clamp<std::int64_t>(
                   kFirstPiecePairs / rows * vss::kSeedSample / std::max<std::int64_t>(k_join, 1),
                   at_least,
                   std::max<std::int64_t>(at_least, 10'000))
               : std::clamp<std::int64_t>(kFirstPiecePairs / rows,
                                          at_least,
                                          std::max<std::int64_t>(at_least, vss::kSeedSample));
    }();
    // Lists in host memory have no device rows to sample; with the bound lowered as it goes, their
    // sweep starts from an unbounded first piece instead, which serves as the sample.
    bool const seedable =
      int8_search && !radius_join &&
      (_lists->tier == cucascade::memory::Tier::GPU || running_bound_rows > 0) && k_join <= 64 &&
      seed_enabled && (!codes_int8 || (small_clusters && small_batch) || running_bound_rows > 0);
    bool const bounded = int8_search && (n_probes > 1 || radius_join || codes_int8 || seedable) &&
                         vss::bound_filter_int8_supports(dim) && bound_gemm_enabled;
    // FLOAT16 lists that kept their FP32 rows get the same two sweeps with the half-precision
    // GEMM, and an exact answer: sweep 0's nearest-cluster answers are re-scored in FP32 only to
    // give each row a bound (their largest distance) and then dropped, and sweep 1 searches every
    // routed cluster, nearest one included, keeping pairs whose FP16 distance is within the bound
    // plus the FP16 rounding slack. What passes is re-scored in FP32 before it is merged, and ids
    // stay layout rows until the end, where the re-scoring needs them.
    // A scanned corpus has no lists, but every chunk it stages can be coded on the device and
    // searched the same way: sweep 0 ranks each row's nearest cluster in FP32 and re-scores that
    // answer exactly, so its largest distance bounds the row; sweep 1 codes each staged chunk to
    // FLOAT16 and filters every routed cluster under the bound, re-scoring what passes from the
    // chunk's FP32 rows before the chunk is released. Deep10M self-join (k 10, 32 probes) spent 82
    // % of its GPU time in the FP32 GEMM and the top-k selection of the ranked search this
    // replaces. With one probe sweep 0 is the whole search already, and sweep 1 would only repeat
    // it.
    bool const scan_f16 = _lists == nullptr && !int8_search && gemm_search_enabled() &&
                          bound_gemm_enabled && l2 && !radius_join && earlier_cut == nullptr &&
                          n_probes > 1 && vss::bound_filter_f16_supports(dim) &&
                          scan_bounded_enabled();
    bool const f16_bounded =
      scan_f16 || (!int8_search && gemm_search_enabled() && _lists != nullptr &&
                   _lists->encoding == vss::list_encoding::float16 && _lists->has_exact_rows() &&
                   (search_metric == cuvs::distance::DistanceType::L2Expanded ||
                    search_metric == cuvs::distance::DistanceType::L2SqrtExpanded) &&
                   vss::bound_filter_f16_supports(dim) && bound_gemm_enabled);
    bool const any_bounded = bounded || f16_bounded;
    // FP16 and INT8 lists filter with inexact distances: their bounded search keeps layout rows as
    // ids and re-scores every candidate in FP32 from the kept rows. Unseeded, they search the
    // nearest cluster again in sweep 1 (sweep 0 only sets the bound). INT8 filters in code space,
    // under a per-row limit derived from the FP32 bound and both sides' coding errors.
    bool const rescore = f16_bounded || codes_int8;
    // Both filter under a per-row limit derived from the FP32 bound and both sides' rounding.
    std::optional<rmm::device_uvector<float>> code_limit;
    // A radius join whose score is never read keeps the filter's verdict where it already proves
    // the pair is inside the radius, and re-scores only the rest.
    bool const skip_certain = radius_join && rescore && !_request.score_read && !best_only;
    std::optional<rmm::device_uvector<float>> certain_limit;
    std::optional<rmm::device_uvector<std::uint16_t>> probe_f16;
    std::optional<rmm::device_uvector<float>> probe_sqf, probe_half_error;
    // The FLOAT16 rows' largest rounding error and norm, which the filter limit allows for: the
    // lists' own, or for a scanned corpus the staged chunk's, set as each chunk is coded.
    float row_half_error = _lists != nullptr ? _lists->half_error : 0.f;
    float row_norm_max   = _lists != nullptr ? _lists->max_row_norm : 0.f;
    auto code_limits     = [&](float const* bound_rows, float* limit, bool lower) {
      if (codes_int8) {
        vss::int8_code_limit(bound_rows,
                             probe_code_error->data(),
                             _lists->code_error,
                             _lists->code_scale,
                             n_left,
                             limit,
                             stream,
                             lower);
      } else if (f16_bounded) {
        vss::float16_bound_limit(bound_rows,
                                 probe_sqf->data(),
                                 probe_half_error->data(),
                                 row_half_error,
                                 row_norm_max,
                                 dim,
                                 n_left,
                                 limit,
                                 stream,
                                 lower);
      }
    };
    auto refresh_code_limit = [&](float const* bound_rows) {
      code_limits(bound_rows, code_limit->data(), false);
    };
    bool const sqrt_at_end =
      any_bounded && search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
    // Lists on the device run sweep 0 -- each row's nearest cluster, which only sets the bounded
    // sweep's starting bound -- as a bounded search too, a few grouped launches instead of a GEMM
    // and a selection per cluster. Its own bound comes from the first kSeedSample rows of that
    // cluster: their k-th smallest distance, which for INT8 codes and FLOAT16 rows is first raised
    // by both sides' coding or rounding error so it bounds the FP32 distance. What passes is merged
    // (re-scored in FP32 where the rows are inexact), so sweep 1 starts from the nearest cluster's
    // exact k-th and need not search that cluster again. SIRIUS_VSS_SEED=0 keeps the GEMM.
    bool const seed_f16 =
      f16_bounded && _lists != nullptr && !radius_join &&
      (_lists->tier == cucascade::memory::Tier::GPU || running_bound_rows > 0) && k_join <= 64 &&
      seed_enabled && ((small_clusters && small_batch) || running_bound_rows > 0);
    bool const seed = (bounded && seedable) || seed_f16;
    // Unseeded, sweep 0 ranks each row's nearest cluster on the half-precision tensor cores from
    // the stored rows; only the bound it leaves is used, and that is re-scored in FP32 first.
    // SIRIUS_VSS_F16_GEMM=0 widens the rows and ranks them with the FP32 GEMM instead.
    bool const f16_sweep0 = f16_bounded && !scan_f16 && !seed && [] {
      auto const* v = std::getenv("SIRIUS_VSS_F16_GEMM");
      return v == nullptr || std::string_view{v} != "0";
    }();
    std::optional<rmm::device_uvector<std::uint16_t>> routed_f16;
    if (f16_sweep0) { routed_f16.emplace(static_cast<std::size_t>(max_routed * dim), stream, mr); }
    if (f16_bounded) {
      // The probe is rounded like the rows, with its rounded norms and its own rounding error.
      probe_f16.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      probe_sqf.emplace(static_cast<std::size_t>(n_left), stream, mr);
      probe_half_error.emplace(static_cast<std::size_t>(n_left), stream, mr);
      vss::narrow_to_float16(search_queries.data_handle(), n_left * dim, probe_f16->data(), stream);
      vss::half_rows_norms(search_queries.data_handle(),
                           probe_f16->data(),
                           n_left,
                           dim,
                           probe_sqf->data(),
                           probe_half_error->data(),
                           nullptr,
                           nullptr,
                           stream);
    }
    // Where the FP32 re-score reads a layout row: the lists' kept rows, or for a scanned corpus the
    // staged chunk, pointed at as each chunk is coded (its candidates are flushed before it goes).
    auto exact_source = rescore && _lists != nullptr ? _lists->exact_source() : vss::exact_rows{};
    std::optional<rmm::device_uvector<float>> bound;
    std::optional<vss::bound_candidates> candidates;
    std::int64_t pending = 0, bounded_emitted = 0, bounded_merges = 0, bounded_launches = 0,
                 bounded_padded = 0;
    // The kernels compare squared distances.
    auto const radius_bound = search_metric == cuvs::distance::DistanceType::L2SqrtExpanded
                                ? search_radius * search_radius
                                : search_radius;
    // Debug only (they synchronize): time spent re-scoring candidates and taking/merging them.
    double rescore_seconds = 0, take_seconds = 0;
    auto debug_mark = [&] {
      if (!dbg) { return std::chrono::steady_clock::time_point{}; }
      stream.sync();
      return std::chrono::steady_clock::now();
    };
    auto flush = [&] {
      if (pending == 0) { return; }
      ++bounded_merges;
      bounded_emitted += pending;
      auto const t0      = debug_mark();
      auto const* c_rows = candidates->rows.data();
      auto const* c_ids  = candidates->ids.data();
      auto const* c_dist = candidates->distances.data();
      auto const done    = [&] {
        CUDF_CUDA_TRY(
          cudaMemsetAsync(candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
        pending = 0;
        if (dbg) { rescore_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
      };
      if (keyed && !best_only) {
        // The pairs the keys drop are dropped before anything is re-scored; the rest are held to
        // the radius as every pair of a threshold join is.
        auto const no_limit = std::numeric_limits<float>::infinity();
        auto const* row_map =
          rescore ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr;
        auto kept =
          rescore
            ? vss::take_pairs(
                c_rows, c_ids, c_dist, pending, layout_keys, no_limit, nullptr, false, stream, mr)
            : vss::take_pairs(c_rows,
                              c_ids,
                              c_dist,
                              pending,
                              pin_keys,
                              radius_bound,
                              nullptr,
                              sqrt_at_end,
                              stream,
                              mr);
        if (rescore && kept.rows.size() > 0) {
          auto const n = static_cast<std::int64_t>(kept.rows.size());
          vss::exact_distances(search_queries.data_handle(),
                               kept.rows.data(),
                               0,
                               kept.ids.data(),
                               kept.distances.data(),
                               n,
                               exact_source,
                               dim,
                               stream,
                               mr,
                               certain_limit ? certain_limit->data() : nullptr,
                               radius_bound);
          kept = vss::take_pairs(kept.rows.data(),
                                 kept.ids.data(),
                                 kept.distances.data(),
                                 n,
                                 {},
                                 radius_bound,
                                 row_map,
                                 sqrt_at_end,
                                 stream,
                                 mr);
        }
        if (kept.rows.size() > 0) {
          auto const pairs = static_cast<std::int64_t>(kept.rows.size());
          if (!count_only) {
            radius_left.push_back(std::make_unique<cudf::column>(
              std::move(kept.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
            radius_neighbors.push_back(std::make_unique<cudf::column>(
              std::move(kept.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
            radius_distances.push_back(std::make_unique<cudf::column>(
              std::move(kept.distances),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
              0));
          }
          note_radius_part(pairs);
        }
        done();
        return;
      }
      if (best_only) {
        if (rescore) {
          // The filter's distances are inexact, so a row's nearest by them is re-scored first: its
          // exact distance bounds the row's best match, and the filter limit of that bound admits
          // few of the row's other pairs. Those are re-scored too, and the rest never are.
          rmm::device_uvector<std::int64_t> winner(static_cast<std::size_t>(n_left), stream, mr);
          vss::best_match_winners(c_rows,
                                  c_ids,
                                  c_dist,
                                  pending,
                                  layout_keys,
                                  code_limit->data(),
                                  best_scratch->data(),
                                  winner.data(),
                                  n_left,
                                  stream);
          for (bool const winners : {true, false}) {
            auto taken   = vss::best_match_take(c_rows,
                                              c_ids,
                                              c_dist,
                                              pending,
                                              layout_keys,
                                              code_limit->data(),
                                              winner.data(),
                                              winners,
                                              stream,
                                              mr);
            auto const n = static_cast<std::int64_t>(taken.rows.size());
            if (n == 0) { continue; }
            vss::exact_distances(search_queries.data_handle(),
                                 taken.rows.data(),
                                 0,
                                 taken.ids.data(),
                                 taken.distances.data(),
                                 n,
                                 exact_source,
                                 dim,
                                 stream,
                                 mr);
            fold_best(taken.rows.data(),
                      taken.ids.data(),
                      taken.distances.data(),
                      n,
                      radius_bound,
                      {},
                      bound->data());
            refresh_code_limit(bound->data());
            best_rescored += n;
          }
        } else {
          fold_best(c_rows, c_ids, c_dist, pending, radius_bound, pin_keys, bound->data());
        }
        done();
        return;
      }
      if (rescore) {
        vss::exact_distances(search_queries.data_handle(),
                             candidates->rows.data(),
                             0,
                             candidates->ids.data(),
                             candidates->distances.data(),
                             pending,
                             exact_source,
                             dim,
                             stream,
                             mr,
                             certain_limit ? certain_limit->data() : nullptr,
                             radius_bound);
      }
      auto const t1 = debug_mark();
      if (dbg) { rescore_seconds += std::chrono::duration<double>(t1 - t0).count(); }
      if (radius_join) {
        // FP16 survivors were re-scored above and are held to the radius again in FP32; int8
        // distances are already exact. Their ids stay layout rows until here.
        auto kept = vss::take_within(
          *candidates,
          pending,
          radius_bound,
          rescore ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr,
          sqrt_at_end,
          stream,
          mr);
        if (kept.rows.size() > 0) {
          auto const pairs = static_cast<std::int64_t>(kept.rows.size());
          if (!count_only) {
            radius_left.push_back(std::make_unique<cudf::column>(
              std::move(kept.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
            radius_neighbors.push_back(std::make_unique<cudf::column>(
              std::move(kept.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
            radius_distances.push_back(std::make_unique<cudf::column>(
              std::move(kept.distances),
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
              0));
          }
          note_radius_part(pairs);
        }
        CUDF_CUDA_TRY(
          cudaMemsetAsync(candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
        pending = 0;
        if (dbg) { take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
        return;
      }
      vss::merge_bound_candidates(acc_distances->mutable_view().data<float>(),
                                  acc_neighbors->mutable_view().data<std::int64_t>(),
                                  n_left,
                                  k_join,
                                  *candidates,
                                  pending,
                                  bound->data(),
                                  stream,
                                  mr);
      refresh_code_limit(bound->data());
      CUDF_CUDA_TRY(
        cudaMemsetAsync(candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
      pending = 0;
      if (dbg) { take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
    };
    // The buffer's fill is read back once per group of slices, not per slice: a group that
    // overflowed is rolled back to the count before it and replayed a slice at a time, first
    // after the buffered pairs are merged, which tightens the bound, then into a bigger buffer.
    using bounded_slice = vss::bound_slice;
    // With the lists on the device every slice's rows stay put, so a group's slices of one probe
    // tile at most are launched together, a few grouped launches in place of one per slice. A
    // Host-tier lists are staged a chunk at a time and released as the sweep moves on, so there
    // each slice launches at once.
    // SIRIUS_VSS_GROUP=0 launches each slice on its own.
    // A scanned chunk stays staged until its group is checked, so its slices group too.
    bool const group_launch =
      (scan_f16 || (_lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU)) && [] {
        auto const* v = std::getenv("SIRIUS_VSS_GROUP");
        return v == nullptr || std::string_view{v} != "0";
      }();
    std::size_t const kBoundedGroup = group_launch ? 256 : 64;
    // Which slices join the grouped launch. Narrow slices (<= 128 probe rows) always do. A wide
    // slice launched alone keeps its corpus tiles in L2 across its probe tiles, which pays when the
    // slice's GEMM is large and costs a launch when it is small; measured 2026-10-05: SIFT1M 10k x
    // 16 lists (156 probes x 977 rows per slice) went 15 -> 8 ms grouped, SIFT100M (98k-row lists)
    // and a 1M-probe self-join over 64 lists (250k probes x 15k rows) lost 3-13 % grouped. So a
    // wide slice joins the group when probes x rows is at most 4M. SIRIUS_VSS_GROUP_M_MAX and
    // SIRIUS_VSS_GROUP_WORK_MAX override.
    auto const env_i64 = [](char const* name, std::int64_t dflt) {
      auto const* v = std::getenv(name);
      return v == nullptr ? dflt : std::max<std::int64_t>(0, std::atoll(v));
    };
    std::int64_t const group_m_max    = env_i64("SIRIUS_VSS_GROUP_M_MAX", 128);
    std::int64_t const group_work_max = env_i64("SIRIUS_VSS_GROUP_WORK_MAX", 4'000'000);
    std::vector<bounded_slice> group, deferred;
    auto launch_bounded = [&](bounded_slice const& sl) {
      if (f16_bounded) {
        vss::bound_filter_f16(static_cast<std::uint16_t const*>(sl.x),
                              static_cast<float const*>(sl.x_sq),
                              sl.n,
                              sl.id_base,
                              probe_f16->data(),
                              probe_sqf->data(),
                              sl.rows,
                              sl.m,
                              dim,
                              code_limit->data(),
                              vss::float16_slack{},
                              *candidates,
                              stream);
        return;
      }
      vss::bound_filter_int8(static_cast<std::int8_t const*>(sl.x),
                             static_cast<std::int32_t const*>(sl.x_sq),
                             sl.n,
                             sl.id_base,
                             sl.id_map,
                             probe_i8->data(),
                             probe_sq->data(),
                             sl.rows,
                             sl.m,
                             dim,
                             codes_int8 ? code_limit->data() : bound->data(),
                             *candidates,
                             stream);
    };
    auto read_count = [&] {
      unsigned long long total = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &total, candidates->count.data(), sizeof(total), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      return static_cast<std::int64_t>(total);
    };
    auto rollback = [&] {
      auto const keep = static_cast<unsigned long long>(pending);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        candidates->count.data(), &keep, sizeof(keep), cudaMemcpyHostToDevice, stream.get()));
    };
    auto check_group = [&] {
      if (group.empty()) { return; }
      if (!deferred.empty()) {
        vss::bound_filter_group(deferred,
                                f16_bounded,
                                f16_bounded ? static_cast<void const*>(probe_f16->data())
                                            : static_cast<void const*>(probe_i8->data()),
                                f16_bounded ? static_cast<void const*>(probe_sqf->data())
                                            : static_cast<void const*>(probe_sq->data()),
                                dim,
                                f16_bounded || codes_int8 ? code_limit->data() : bound->data(),
                                *candidates,
                                stream,
                                mr);
        deferred.clear();
      }
      auto total = read_count();
      if (total > candidates->capacity()) {
        rollback();
        for (auto const& sl : group) {
          while (true) {
            launch_bounded(sl);
            total = read_count();
            if (total <= candidates->capacity()) { break; }
            auto const slice_pairs = total - pending;
            rollback();
            if (pending > 0) {
              flush();
            } else {
              candidates.reset();
              candidates.emplace(slice_pairs + slice_pairs / 4, stream, mr);
            }
          }
          pending = total;
        }
      }
      pending = total;
      group.clear();
      if (pending > candidates->capacity() / 2) { flush(); }
    };

    std::int64_t scanned_pairs = 0;
    std::int64_t running_piece = running_bound_rows;
    std::int64_t since_merge   = 0;
    staged_vector_chunk prefetched;

    // Lists that did not fit the device are read by the same searches: a sweep that reads the
    // lists in place copies each needed chunk's stored rows in as they are, still compact, and
    // points the search at the copy. Four rows of slack, as on the device.
    bool const lists_on_host = _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST;
    // The per-row norms the searches read (INT32 for byte rows, FP32 for half rows) are copied in
    // behind the rows, so lists on the host keep none of their size on the device.
    void const* const list_norms = _lists == nullptr ? nullptr
                                   : _lists->encoding == vss::list_encoding::float16
                                     ? (_lists->row_sq_f32 ? _lists->row_sq_f32->data() : nullptr)
                                     : (_lists->row_sq ? _lists->row_sq->data() : nullptr);
    auto const staged_rows_bytes = [&](std::int64_t rows) {
      return (static_cast<std::size_t>(rows + 4) * _lists->row_bytes() + 255) / 256 * 256;
    };
    auto stage_compact = [&](std::size_t j) {
      auto const rows = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
      auto const bytes =
        staged_rows_bytes(rows) + (list_norms != nullptr ? static_cast<std::size_t>(rows) * 4 : 0);
      std::shared_ptr<cucascade::memory::reservation> reservation{
        mem_space->make_reservation_or_null(bytes)};
      if (!reservation) {
        vss::throw_staging_shortfall(
          *mem_space,
          bytes,
          "[sirius_physical_vector_join_stream] lists chunk " + std::to_string(j));
      }
      auto buffer =
        std::make_unique<rmm::device_buffer>(bytes, stage_on, reservation->get_memory_resource());
      auto* out       = static_cast<std::byte*>(buffer->data());
      auto const lock = vss::lock_host_list_chunk(*_lists, j, stage_on);
      vss::copy_host_list_rows(*_lists, lock, 0, rows, out, stage_on);
      if (list_norms != nullptr) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          out + staged_rows_bytes(rows),
          static_cast<std::byte const*>(list_norms) +
            static_cast<std::size_t>(static_cast<std::int64_t>(j) * _lists->chunk_rows) * 4,
          static_cast<std::size_t>(rows) * 4,
          cudaMemcpyDefault,
          stage_on.get()));
      }
      // As the chunk sources do: the host waits on the copy while the device runs what the
      // previous chunk issued, and the copy is complete before anything reads it. The read lock
      // ends with it.
      stage_on.sync();
      staged_vector_chunk staged{cudf::column_view{}, nullptr, std::move(reservation)};
      staged.buffer = std::move(buffer);
      return staged;
    };

    // Sweep 0 of a bounded search only reads each row's nearest cluster, so only the chunks
    // holding one; with few probe rows that is a small part of what sweep 1 reads.
    std::vector<std::size_t> nearest_chunks;
    if (any_bounded) {
      for (auto const j : needed_chunks) {
        for (auto const& slice : _chunk_cluster_runs[j]) {
          if (nearest_edges[static_cast<std::size_t>(slice.cluster)] > 0) {
            nearest_chunks.push_back(j);
            break;
          }
        }
      }
    }

    // The compact chunks sweep 0 copied in stay on the device for sweep 1 while the budget still
    // has a margin free, and sweep 1 starts with them: lists that nearly fit are read about once.
    std::map<std::size_t, staged_vector_chunk> kept;
    // Probe blocks are sized to share the device, so only a lone small one keeps chunks: a ~1M-row
    // task that kept them filled the device and ran out of memory in sweep 1.
    bool const small_lone_block =
      block != nullptr && _blocks.size() == 1 &&
      estimate_for_rows(static_cast<std::size_t>(block->rows)) <= mem_space->get_max_memory() / 8;
    bool const keep_chunks =
      lists_on_host && any_bounded && !radius_join && (block == nullptr || small_lone_block) && [] {
        auto const* v = std::getenv("SIRIUS_VSS_KEEP_LIST_CHUNKS");
        return v == nullptr || std::strcmp(v, "0") != 0;
      }();
    auto const keep_margin = mem_space->get_max_memory() / 12;
    auto can_keep = [&] { return mem_space->make_reservation_or_null(keep_margin) != nullptr; };
    std::vector<std::size_t> kept_first;
    auto check_chunk_base = [&](std::size_t j, std::int64_t chunk_base) {
      if (chunk_base != static_cast<std::int64_t>(j) * _lists->chunk_rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] lists chunk " +
                                 std::to_string(j) + " starts at row " +
                                 std::to_string(static_cast<std::int64_t>(j) * _lists->chunk_rows) +
                                 " but its cluster runs at " + std::to_string(chunk_base));
      }
    };

    // A sample is at most a quarter of its cluster (kSeedSample rows at most, a few times k at
    // least): a sample near the whole cluster is the sweep again, on CUDA cores.
    auto seed_rows = [&](std::int64_t size) {
      auto const floor = std::max<std::int64_t>(64, 8 * k_join);
      return std::min(
        size,
        std::clamp<std::int64_t>(size / 4, floor, std::max<std::int64_t>(floor, vss::kSeedSample)));
    };
    auto seed_bound = [&] {
      std::vector<std::int64_t> first(static_cast<std::size_t>(n_left));
      std::vector<std::int32_t> count(static_cast<std::size_t>(n_left));
      // Every probe row shares one sample when they share a nearest cluster: a single-list join,
      // or a batch routed to one cluster.
      bool one_sample = true;
      for (std::int64_t r = 0; r < n_left; ++r) {
        auto const c = static_cast<std::size_t>(host_edges[static_cast<std::size_t>(r * n_probes)]);
        one_sample   = one_sample && c == static_cast<std::size_t>(host_edges[0]);
        auto const lo                      = _lists->offsets[c];
        first[static_cast<std::size_t>(r)] = lo;
        count[static_cast<std::size_t>(r)] =
          static_cast<std::int32_t>(seed_rows(_lists->offsets[c + 1] - lo));
      }
      if (f16_bounded && one_sample && n_left > 0 && count[0] >= k_join) {
        // One cuVS half brute-force call over the shared sample, on the tensor cores, instead of
        // seed_bound_f16's warp per probe row. Several clusters would take a call each, so those
        // stay on seed_bound_f16. cuVS clamping a negative distance to 0 only raises the seed.
        auto const* x =
          static_cast<std::uint16_t const*>(_lists->device_vectors->data()) + first[0] * dim;
        auto const* x_sq = static_cast<float const*>(_lists->row_sq_f32->data()) + first[0];
        // Probe rows go in chunks to bound the k-column outputs.
        constexpr std::int64_t seed_chunk = 65536;
        for (std::int64_t q0 = 0; q0 < n_left; q0 += seed_chunk) {
          auto const rows = std::min(seed_chunk, n_left - q0);
          auto const knn  = vss::brute_force_f16_topk(res,
                                                     x,
                                                     x_sq,
                                                     count[0],
                                                     probe_f16->data() + q0 * dim,
                                                     rows,
                                                     dim,
                                                     k_join,
                                                     /*take_sqrt=*/false,
                                                     mr);
          vss::kth_distance_bound(
            knn.distances->view().data<float>(), rows, k_join, bound->data() + q0, stream);
        }
      } else {
        // Probe rows by nearest cluster, so the kernel reads one cluster's sample at a time.
        std::vector<std::int64_t> order(static_cast<std::size_t>(n_left));
        {
          std::vector<std::int64_t> at(_lists->offsets.size(), 0);
          for (std::int64_t r = 0; r < n_left; ++r) {
            ++at[static_cast<std::size_t>(host_edges[static_cast<std::size_t>(r * n_probes)]) + 1];
          }
          std::partial_sum(at.begin(), at.end(), at.begin());
          for (std::int64_t r = 0; r < n_left; ++r) {
            auto const c =
              static_cast<std::size_t>(host_edges[static_cast<std::size_t>(r * n_probes)]);
            order[static_cast<std::size_t>(at[c]++)] = r;
          }
        }
        rmm::device_uvector<std::int64_t> order_d(order.size(), stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(order_d.data(),
                                      order.data(),
                                      order.size() * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        rmm::device_uvector<std::int64_t> first_d(first.size(), stream, mr);
        rmm::device_uvector<std::int32_t> count_d(count.size(), stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(first_d.data(),
                                      first.data(),
                                      first.size() * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(count_d.data(),
                                      count.data(),
                                      count.size() * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        if (f16_bounded) {
          vss::seed_bound_f16(static_cast<std::uint16_t const*>(_lists->device_vectors->data()),
                              static_cast<float const*>(_lists->row_sq_f32->data()),
                              probe_f16->data(),
                              probe_sqf->data(),
                              first_d.data(),
                              count_d.data(),
                              order_d.data(),
                              n_left,
                              dim,
                              static_cast<int>(k_join),
                              bound->data(),
                              stream);
        } else {
          vss::seed_bound_int8(static_cast<std::int8_t const*>(_lists->device_vectors->data()),
                               static_cast<std::int32_t const*>(_lists->row_sq->data()),
                               probe_i8->data(),
                               probe_sq->data(),
                               first_d.data(),
                               count_d.data(),
                               order_d.data(),
                               n_left,
                               dim,
                               static_cast<int>(k_join),
                               bound->data(),
                               stream);
        }
      }
      if (f16_bounded) {
        vss::float16_seed_upper_bound(bound->data(),
                                      probe_sqf->data(),
                                      probe_half_error->data(),
                                      _lists->half_error,
                                      _lists->max_row_norm,
                                      dim,
                                      n_left,
                                      stream);
      } else if (codes_int8) {
        vss::int8_seed_upper_bound(bound->data(),
                                   probe_code_error->data(),
                                   _lists->code_error,
                                   _lists->code_scale,
                                   n_left,
                                   stream);
      }
      if (rescore) {
        code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
        refresh_code_limit(bound->data());
      }
    };
    for (int sweep = radius_join && any_bounded ? 1 : 0; sweep < (any_bounded ? 2 : 1); ++sweep) {
      if (sweep == 1 && !kept.empty()) {
        for (auto const& entry : kept) {
          kept_first.push_back(entry.first);
        }
        for (auto const j : needed_chunks) {
          if (kept.count(j) == 0) { kept_first.push_back(j); }
        }
      }
      auto const& chunks = any_bounded && sweep == 0 ? nearest_chunks
                           : kept_first.empty()      ? needed_chunks
                                                     : kept_first;
      // A sweep that reads the lists in place stages nothing. FP16 lists on the host are copied
      // in compact for sweep 0 as well (and widened on the device when it ranks in FP32), so that
      // copy can be kept.
      bool const direct =
        _lists != nullptr && (int8_search || (f16_bounded && (sweep == 1 || seed)) || f16_sweep0);
      bool const widen_compact = lists_on_host && f16_bounded && sweep == 0 && !direct;
      bool const copy_compact  = (direct && lists_on_host) || widen_compact;
      // Sweep 0 over lossy rows only sets each probe row's bound, which sweep 1 re-searches past:
      // every cluster in one launch over the device lists (nearest_cluster_topk) instead of one
      // GEMM and top-k call per cluster, whose ~0.18 ms of host setup dwarfs its arithmetic once
      // each cluster has only tens of probe rows. SIRIUS_VSS_GROUPED_SWEEP0=0 keeps the calls.
      bool const grouped_sweep0 = sweep == 0 && rescore && !seed && !radius_join &&
                                  earlier_cut == nullptr && k_join <= 64 && !lists_on_host &&
                                  ((int8_search && probe_i8) || (f16_sweep0 && probe_f16)) && [] {
                                    auto const* v = std::getenv("SIRIUS_VSS_GROUPED_SWEEP0");
                                    return v == nullptr || std::string_view{v} != "0";
                                  }();
      std::vector<chunk_cluster_run> const no_runs;
      auto stage_next = [&](std::size_t j) {
        if (copy_compact) {
          if (auto it = kept.find(j); it != kept.end()) {
            auto chunk = std::move(it->second);
            kept.erase(it);
            return chunk;
          }
          return stage_compact(j);
        }
        return direct ? staged_vector_chunk{}
                      : stage_for_fold(*_corpus, j, *mem_space, stage_on, stream);
      };
      prefetched = chunks.empty() ? staged_vector_chunk{} : stage_next(chunks[0]);
      if (sweep == 0 && seed) {
        bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
        if (lists_on_host) {
          vss::fill_bound(bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
          if (rescore) {
            code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
            refresh_code_limit(bound->data());
          }
        } else {
          seed_bound();
        }
        candidates.emplace(
          std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join), stream, mr);
      }
      if (sweep == 1) {
        if (seed) {
          check_group();
          flush();
        }
        phase("nearest-cluster sweep");
        bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
        if (radius_join) {
          vss::fill_bound(bound->data(), n_left, radius_bound, stream);
        } else if (rescore && !seed) {
          // A scanned corpus re-scored sweep 0's answers chunk by chunk, while each was staged.
          if (_lists != nullptr) {
            vss::exact_distances(search_queries.data_handle(),
                                 nullptr,
                                 k_join,
                                 acc_neighbors->view().data<std::int64_t>(),
                                 acc_distances->mutable_view().data<float>(),
                                 n_left * k_join,
                                 exact_source,
                                 dim,
                                 stream,
                                 mr);
          }
          vss::row_max_bound(
            acc_distances->view().data<float>(), n_left, k_join, bound->data(), stream);
          vss::fill_misses(acc_distances->mutable_view().data<float>(),
                           acc_neighbors->mutable_view().data<std::int64_t>(),
                           n_left * k_join,
                           stream);
        } else {
          vss::kth_distance_bound(
            acc_distances->view().data<float>(), n_left, k_join, bound->data(), stream);
        }
        if (rescore) {
          code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
          refresh_code_limit(bound->data());
        }
        if (skip_certain) {
          certain_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
          code_limits(bound->data(), certain_limit->data(), true);
        }
        // A radius join's buffer only has to amortize the flush that appends it to the result.
        candidates.emplace(radius_join
                             ? std::int64_t{1} << 22
                             : std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join),
                           stream,
                           mr);
      }
      if (grouped_sweep0) {
        // Each cluster is contiguous in the device lists, so one task group covers it whole.
        std::vector<vss::nearest_task> tasks;
        auto const& offsets = _lists->offsets;
        for (std::size_t c = 0; c + 1 < offsets.size(); ++c) {
          auto const nearest = static_cast<std::int64_t>(nearest_edges[c]);
          auto const n_rows  = offsets[c + 1] - offsets[c];
          if (nearest == 0 || n_rows == 0) { continue; }
          for (std::int64_t e = 0; e < nearest; e += vss::kNearestTaskProbes) {
            tasks.push_back({offsets[c],
                             n_rows,
                             edge_begin[c] + e,
                             static_cast<std::int32_t>(
                               std::min<std::int64_t>(vss::kNearestTaskProbes, nearest - e)),
                             offsets[c]});
          }
          scanned_pairs += n_rows * nearest;
        }
        rmm::device_uvector<vss::nearest_task> device_tasks(tasks.size(), stream, mr);
        // From a pageable vector, so the copy has completed when the call returns.
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_tasks.data(),
                                      tasks.data(),
                                      tasks.size() * sizeof(vss::nearest_task),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        bool const f16 = !int8_search;
        vss::nearest_cluster_topk(
          device_tasks.data(),
          static_cast<std::int64_t>(tasks.size()),
          f16,
          _lists->device_vectors->data(),
          static_cast<std::int64_t>(_lists->row_bytes()),
          f16 ? static_cast<void const*>(_lists->row_sq_f32->data()) : _lists->row_sq->data(),
          routed_rows,
          f16 ? static_cast<void const*>(probe_f16->data()) : probe_i8->data(),
          f16 ? static_cast<void const*>(probe_sqf->data()) : probe_sq->data(),
          k_join,
          acc_distances->mutable_view().data<float>(),
          acc_neighbors->mutable_view().data<std::int64_t>(),
          stream);
      }
      for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        auto const j            = chunks[ci];
        auto staged             = std::move(prefetched);
        auto const chunk_base   = _chunk_row_base[j];
        float const* chunk_data = nullptr;
        std::int64_t chunk_n    = 0;
        // Chunk j's stored rows and their norms, where a direct sweep reads them.
        std::byte const* compact     = nullptr;
        std::byte const* chunk_norms = nullptr;
        std::optional<rmm::device_buffer> widened;
        if (direct) {
          chunk_n = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
          check_chunk_base(j, chunk_base);
          compact = copy_compact ? static_cast<std::byte const*>(staged.buffer->data())
                                 : static_cast<std::byte const*>(_lists->device_vectors->data()) +
                                     static_cast<std::size_t>(chunk_base) * _lists->row_bytes();
          if (list_norms != nullptr) {
            chunk_norms = copy_compact ? compact + staged_rows_bytes(chunk_n)
                                       : static_cast<std::byte const*>(list_norms) +
                                           static_cast<std::size_t>(chunk_base) * 4;
          }
        } else if (widen_compact) {
          chunk_n = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
          check_chunk_base(j, chunk_base);
          widened.emplace(static_cast<std::size_t>(chunk_n * dim) * sizeof(float), stream, mr);
          vss::widen_float16(static_cast<std::uint16_t const*>(staged.buffer->data()),
                             chunk_n * dim,
                             static_cast<float*>(widened->data()),
                             stream);
          chunk_data = static_cast<float const*>(widened->data());
        } else {
          auto const chunk_view = vss::list_column_as_dataset_view(staged.view, dim);
          chunk_data            = chunk_view.data_handle();
          chunk_n               = chunk_view.extent(0);
        }
        // A scanned chunk read by the re-score: sweep 1's candidates carry corpus rows, which the
        // one block below maps onto the chunk (rows_per_block past any row, so block 0 always, its
        // base chunk_base rows before the chunk); sweep 0's ranked answers carry rows local to
        // their slice, one block per slice.
        std::optional<rmm::device_uvector<float const*>> scan_blocks;
        std::optional<rmm::device_uvector<std::uint16_t>> scan_f16_rows;
        std::optional<rmm::device_uvector<float>> scan_sqf;
        auto scan_source = [&](std::size_t block) {
          vss::exact_rows src;
          src.copy_blocks    = scan_blocks->data() + block;
          src.rows_per_block = std::numeric_limits<std::int64_t>::max();
          return src;
        };
        if (scan_f16 && chunk_n > 0) {
          auto const& runs = _chunk_cluster_runs[j];
          std::vector<float const*> bases;
          if (sweep == 1) {
            // Unsigned arithmetic: the base may lie before the allocation, and only rows of the
            // chunk are ever added back onto it.
            bases.push_back(
              reinterpret_cast<float const*>(reinterpret_cast<std::uintptr_t>(chunk_data) -
                                             static_cast<std::uintptr_t>(chunk_base) *
                                               static_cast<std::uintptr_t>(dim) * sizeof(float)));
          } else {
            for (auto const& slice : runs) {
              bases.push_back(chunk_data + slice.begin * dim);
            }
          }
          scan_blocks.emplace(bases.size(), stream, mr);
          // From a pageable vector, so the copy has completed when the call returns.
          CUDF_CUDA_TRY(cudaMemcpyAsync(scan_blocks->data(),
                                        bases.data(),
                                        bases.size() * sizeof(float const*),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
          if (sweep == 1) {
            // The chunk as the FLOAT16 lists would hold it: rounded rows, their norms, and the
            // largest rounding error and norm, which this chunk's filter limit allows for.
            scan_f16_rows.emplace(static_cast<std::size_t>(chunk_n * dim), stream, mr);
            scan_sqf.emplace(static_cast<std::size_t>(chunk_n), stream, mr);
            rmm::device_uvector<unsigned int> maxima(2, stream, mr);
            CUDF_CUDA_TRY(
              cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
            vss::narrow_to_float16(chunk_data, chunk_n * dim, scan_f16_rows->data(), stream);
            vss::half_rows_norms(chunk_data,
                                 scan_f16_rows->data(),
                                 chunk_n,
                                 dim,
                                 scan_sqf->data(),
                                 nullptr,
                                 maxima.data(),
                                 maxima.data() + 1,
                                 stream);
            unsigned int bits[2] = {0, 0};
            CUDF_CUDA_TRY(cudaMemcpyAsync(
              bits, maxima.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
            stream.sync();
            float max_sq = 0;
            std::memcpy(&row_half_error, &bits[0], sizeof(float));
            std::memcpy(&max_sq, &bits[1], sizeof(float));
            row_norm_max = std::sqrt(max_sq);
            if (!(row_norm_max < 65504.f)) {
              throw std::runtime_error(
                "[sirius_physical_vector_join_stream] a corpus row norm of " +
                std::to_string(row_norm_max) +
                " is outside float16's range for the bounded search over a scanned corpus; "
                "SIRIUS_VSS_SCAN_BOUNDED=0 searches it in FP32");
            }
            refresh_code_limit(bound->data());
            compact      = reinterpret_cast<std::byte const*>(scan_f16_rows->data());
            chunk_norms  = reinterpret_cast<std::byte const*>(scan_sqf->data());
            exact_source = scan_source(0);
          }
        }

        for (auto const& slice : grouped_sweep0 ? no_runs : _chunk_cluster_runs[j]) {
          auto eb          = edge_begin[static_cast<std::size_t>(slice.cluster)];
          auto ee          = edge_begin[static_cast<std::size_t>(slice.cluster) + 1];
          auto const split = eb + nearest_edges[static_cast<std::size_t>(slice.cluster)];
          if (any_bounded && !radius_join && (!rescore || seed)) { (sweep == 0 ? ee : eb) = split; }
          if (rescore && sweep == 0) { ee = split; }
          if (eb == ee) { continue; }
          // The slice was cut from the cluster column's chunk j; this is the first point at
          // which the vector column's chunk j is resident and its row count exactly known. The
          // two are the same pin's row groups, so a mismatch is a broken invariant rather than
          // a user error -- but it would read past the end of the chunk, so it is checked.
          if (slice.end > chunk_n) {
            throw std::runtime_error(
              "[sirius_physical_vector_join_stream] cluster column chunk " + std::to_string(j) +
              " describes row " + std::to_string(slice.end) + " but the vector column's chunk " +
              "holds " + std::to_string(chunk_n) + "; both must come from the same pin");
          }
          auto slice_rows = slice.end - slice.begin;
          if (earlier_cut != nullptr) {
            auto const* first = earlier_cut + chunk_base + slice.begin;
            slice_rows        = std::lower_bound(first, first + slice_rows, probe_key_max) - first;
            if (slice_rows == 0) { continue; }
          }
          auto const slice_view =
            raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
              chunk_data == nullptr ? nullptr : chunk_data + slice.begin * dim, slice_rows, dim);
          auto const k_eff = std::min<std::int64_t>(k_join, slice_rows);

          // ONE search per slice: every row routed here searches the same dataset, and the
          // fold's dominant term is per call rather than per pair (X1 measured 278 us/call at
          // 42-96% of runtime). The rows are gathered into one query matrix; a row is gathered
          // once per cluster it visits, so the copies total n_probes probe batches per join --
          // the price of routing rows rather than runs.
          auto const m       = ee - eb;
          auto const* rows_c = routed_rows + eb;
          if (!direct) {
            vss::gather_rows(
              search_queries.data_handle(), dim, rows_c, m, routed_queries.data(), stream);
          }
          auto const queries_view =
            raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
              routed_queries.data(), m, dim);
          scanned_pairs += slice_rows * m;
          // Neighbour ids come back local to the slice; the slice's own start in corpus row
          // space is the base that makes them corpus row ids, exactly as the chunk offset does
          // in the exhaustive fold.
          auto const id_base = chunk_base + slice.begin;
          // Lists are in cluster order, not pin order; their row map turns a layout row back into
          // the pin row every later stage reads the corpus by.
          auto const* id_map =
            _lists != nullptr ? static_cast<const std::int64_t*>(_lists->row_ids->data()) + id_base
                              : nullptr;

          if (sweep == 1 || seed) {
            bounded_slice const sl =
              f16_bounded
                ? bounded_slice{reinterpret_cast<std::uint16_t const*>(compact) + slice.begin * dim,
                                reinterpret_cast<float const*>(chunk_norms) + slice.begin,
                                slice_rows,
                                id_base,
                                nullptr,
                                rows_c,
                                m}
                : bounded_slice{reinterpret_cast<std::int8_t const*>(compact) + slice.begin * dim,
                                reinterpret_cast<std::int32_t const*>(chunk_norms) + slice.begin,
                                slice_rows,
                                id_base,
                                rescore ? nullptr : id_map,
                                rows_c,
                                m};
            if (running_bound_rows > 0) {
              for (std::int64_t o = 0; o < slice_rows;) {
                auto const n = std::min(slice_rows - o, running_piece - since_merge);
                auto piece   = sl;
                piece.x    = static_cast<std::byte const*>(sl.x) + o * dim * (f16_bounded ? 2 : 1);
                piece.x_sq = static_cast<std::byte const*>(sl.x_sq) + o * 4;
                piece.n    = n;
                piece.id_base += o;
                if (piece.id_map != nullptr) { piece.id_map += o; }
                launch_bounded(piece);
                ++bounded_launches;
                bounded_padded += ((n + 127) / 128) * ((m + 127) / 128);
                group.push_back(piece);
                o += n;
                since_merge += n;
                if (since_merge >= running_piece) {
                  check_group();
                  flush();
                  since_merge   = 0;
                  running_piece = std::min<std::int64_t>(2 * running_piece, std::int64_t{1} << 22);
                } else if (group.size() >= kBoundedGroup) {
                  check_group();
                }
              }
              continue;
            }
            if (group_launch && (m <= group_m_max || m * slice_rows <= group_work_max)) {
              deferred.push_back(sl);
            } else {
              launch_bounded(sl);
            }
            ++bounded_launches;
            bounded_padded += ((slice_rows + 127) / 128) * ((m + 127) / 128);
            group.push_back(sl);
            if (group.size() >= kBoundedGroup) { check_group(); }
            continue;
          }

          if (radius_join) {
            // Same construction as the exhaustive radius path: a slice's in-range pairs are
            // final when produced, so they are appended, never folded, and there is no k. The
            // kernel numbers query rows within the gathered matrix; rows_c maps them back.
            auto edges = threshold_search(res,
                                          slice_view,
                                          queries_view,
                                          search_radius,
                                          search_metric,
                                          mr,
                                          0,
                                          count_only && !keyed);
            if (count_only && !keyed) {
              note_radius_part(edges.n_edges);
            } else if (edges.n_edges > 0) {
              auto left =
                cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          vss::column_size(edges.n_edges, "vector join threshold"),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
              vss::remap_radius_edges(edges.query_rows->view().data<std::int64_t>(),
                                      rows_c,
                                      left->mutable_view().data<std::int32_t>(),
                                      edges.neighbors->mutable_view().data<std::int64_t>(),
                                      edges.n_edges,
                                      id_base,
                                      stream,
                                      id_map);
              if (best_only) {
                fold_best(left->view().data<std::int32_t>(),
                          edges.neighbors->view().data<std::int64_t>(),
                          edges.distances->view().data<float>(),
                          edges.n_edges,
                          std::numeric_limits<float>::infinity(),
                          pin_keys,
                          nullptr);
                continue;
              }
              if (keyed) {
                keep_keyed(left->view().data<std::int32_t>(),
                           edges.neighbors->view().data<std::int64_t>(),
                           edges.distances->view().data<float>(),
                           edges.n_edges);
                continue;
              }
              radius_left.push_back(std::move(left));
              radius_neighbors.push_back(std::move(edges.neighbors));
              radius_distances.push_back(std::move(edges.distances));
              note_radius_part(edges.n_edges);
            }
            continue;
          }

          // Search all routed queries together against this corpus slice.
          auto const knn = [&] {
            if (f16_sweep0) {
              vss::gather_bytes(probe_f16->data(),
                                dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                                rows_c,
                                m,
                                routed_f16->data(),
                                stream);
              return vss::brute_force_f16_topk(
                res,
                reinterpret_cast<std::uint16_t const*>(compact) + slice.begin * dim,
                reinterpret_cast<float const*>(chunk_norms) + slice.begin,
                slice_rows,
                routed_f16->data(),
                m,
                dim,
                k_eff,
                /*take_sqrt=*/false,
                mr);
            }
            if (int8_search) {
              vss::gather_bytes(probe_i8->data(), dim, rows_c, m, routed_i8->data(), stream);
              vss::gather_int32(probe_sq->data(), rows_c, m, routed_sq->data(), stream);
              return vss::gemm_int8_topk(
                res,
                reinterpret_cast<std::int8_t const*>(compact) + slice.begin * dim,
                reinterpret_cast<std::int32_t const*>(chunk_norms) + slice.begin,
                slice_rows,
                routed_i8->data(),
                routed_sq->data(),
                m,
                dim,
                k_eff,
                search_metric == cuvs::distance::DistanceType::L2SqrtExpanded && !bounded,
                mr);
            }
            return gemm_search_enabled() && vss::gemm_search_supports(search_metric)
                     ? vss::gemm_topk(res, slice_view, queries_view, k_eff, search_metric, mr)
                     : vss::brute_force_knn_untrimmed(
                         res,
                         vss::brute_force_build(res, slice_view, search_metric),
                         queries_view,
                         k_eff,
                         mr);
          }();

          // Over a scanned corpus this sweep only sets each row's bound, the largest of its k
          // distances, so they are made exact first, read from the slice's rows. The accumulator
          // may then be out of order; only that largest distance is read before it is reset.
          if (scan_f16) {
            auto const s = static_cast<std::size_t>(&slice - _chunk_cluster_runs[j].data());
            vss::exact_distances(routed_queries.data(),
                                 nullptr,
                                 knn.k,
                                 knn.neighbors->view().data<std::int64_t>(),
                                 knn.distances->mutable_view().data<float>(),
                                 m * knn.k,
                                 scan_source(s),
                                 dim,
                                 stream,
                                 mr);
          }
          // Fold in place: a row is routed to a cluster at most once, so the rows of one slice
          // are distinct and no two threads of the fold write the same accumulator row.
          vss::fold_topk_rows(acc_distances->mutable_view().data<float>(),
                              acc_neighbors->mutable_view().data<std::int64_t>(),
                              k_join,
                              knn.distances->view().data<float>(),
                              knn.neighbors->view().data<std::int64_t>(),
                              knn.k,
                              k_eff,
                              rows_c,
                              m,
                              id_base,
                              stream,
                              rescore ? nullptr : id_map);
        }

        // The searches above are issued, not finished. Staging the next needed chunk now runs its
        // H2D while the GPU works on this one.
        prefetched = ci + 1 < chunks.size() ? stage_next(chunks[ci + 1]) : staged_vector_chunk{};
        if (keep_chunks && sweep == 0 && can_keep()) {
          kept.emplace(j, std::move(staged));
        } else {
          // A group that overflowed replays its slices, which read this chunk's staged rows: check
          // it while they are still there. A scanned chunk's candidates are re-scored from its
          // rows, so they are merged before it goes too.
          if (scan_f16 && sweep == 1) {
            check_group();
            flush();
            exact_source = vss::exact_rows{};
          } else if (any_bounded && (staged.buffer || staged.owner || staged.reader)) {
            check_group();
          }
          release_staged(staged);
        }
      }
    }
    if (any_bounded && !kept.empty()) { check_group(); }
    for (auto& entry : kept) {
      release_staged(entry.second);
    }
    kept.clear();
    if (any_bounded) {
      check_group();
      flush();
      // Lists hold layout rows; a scanned corpus's candidates already carry corpus rows.
      if (rescore && !radius_join && _lists != nullptr) {
        vss::map_ids(acc_neighbors->mutable_view().data<std::int64_t>(),
                     n_left * k_join,
                     static_cast<std::int64_t const*>(_lists->row_ids->data()),
                     stream);
      }
      if (dbg) {
        std::fprintf(stderr,
                     "[vecjoin-phase] bounded: %lld pairs passed, %lld merges, %lld launches, "
                     "%lld 128x128 tiles; re-score %.3f s, take/merge %.3f s\n",
                     static_cast<long long>(bounded_emitted),
                     static_cast<long long>(bounded_merges),
                     static_cast<long long>(bounded_launches),
                     static_cast<long long>(bounded_padded),
                     rescore_seconds,
                     take_seconds);
        if (best_only) {
          std::fprintf(stderr,
                       "[vecjoin-phase] best match: %lld of those pairs re-scored\n",
                       static_cast<long long>(best_rescored));
        }
      }
      if (sqrt_at_end && !radius_join) {
        vss::sqrt_in_place(acc_distances->mutable_view().data<float>(), n_left * k_join, stream);
      }
    }
    if (best_only) {
      best_ids_are_layout = any_bounded && rescore;
      best_take_sqrt      = sqrt_at_end;
      emit_best();
    }
    if (unit_cosine) {
      if (radius_join) {
        for (auto& part : radius_distances) {
          vss::scale_in_place(part->mutable_view().data<float>(), part->size(), 0.5f, stream);
        }
      } else {
        vss::scale_in_place(
          acc_distances->mutable_view().data<float>(), n_left * k_join, 0.5f, stream);
      }
    }

    // What the pruning did, reported as a value rather than only a print: an approximate join
    // that skipped nothing returns a correct answer, so nothing in the result set distinguishes
    // it from one that pruned hard. This is what a test can assert on.
    auto const exhaustive_pairs = n_left * _right_total_rows;
    if (_sirius_ctx != nullptr) {
      _sirius_ctx->record_vector_join_prune(static_cast<std::uint64_t>(scanned_pairs),
                                            static_cast<std::uint64_t>(exhaustive_pairs),
                                            needed_chunks.size(),
                                            _chunk_cluster_runs.size());
    }

    if (std::getenv("SIRIUS_VECTOR_JOIN_PRUNE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin] batch: %lld probe rows x %ld probes, %zu of %zu corpus chunks "
                   "staged, %lld of %lld probe-row x corpus-row pairs scored (%.2f%%)\n",
                   static_cast<long long>(n_left),
                   static_cast<long>(n_probes),
                   needed_chunks.size(),
                   _chunk_cluster_runs.size(),
                   static_cast<long long>(scanned_pairs),
                   static_cast<long long>(exhaustive_pairs),
                   exhaustive_pairs == 0 ? 0.0
                                         : 100.0 * static_cast<double>(scanned_pairs) /
                                             static_cast<double>(exhaustive_pairs));
    }
    phase("search+fold slices");
  } else {
    auto const n_chunks = _corpus->num_chunks();
    std::int64_t offset = 0;  // running base of the current chunk in right-table row space

    // Staging runs on its own stream so chunk j+1's H2D overlaps chunk j's compute. The
    // converter host-synchronizes at the end of its copy, so what is actually overlapped is
    // "host blocked on the copy" against "GPU busy with the previous chunk" -- the compute
    // below is issued asynchronously and does not block the host. Only worth a stream when
    // the corpus actually streams; a GPU-tier pin stages nothing.
    std::optional<rmm::cuda_stream> staging_stream;
    if (_corpus->is_streaming()) { staging_stream.emplace(); }
    auto const stage_on = staging_stream ? *staging_stream : stream;

    auto prefetched = n_chunks > 0 ? stage_for_fold(*_corpus, 0, *mem_space, stage_on, stream)
                                   : staged_vector_chunk{};

    auto advance = [&](std::size_t next) {
      prefetched = next < n_chunks ? stage_for_fold(*_corpus, next, *mem_space, stage_on, stream)
                                   : staged_vector_chunk{};
    };

    // Borrowed build-side batches whose read locks have to outlive the searches reading them.
    borrow_window borrowed{stream};

    // The staged copy is read by kernels that are still pending on the compute stream, but it
    // was allocated on the staging stream, so dropping it here would hand the buffer back to
    // RMM's free list for that other stream while a kernel is still reading it. Rebinding
    // moves the deallocation onto the compute stream, where it is ordered behind that kernel.
    // Only ever applied to a copy this task made: `owner` is null for a borrow, and upgrading a
    // borrowed batch to mutable while its own read lock is held would deadlock against itself.
    auto release_staged = [&](staged_vector_chunk& chunk) {
      if (chunk.owner) {
        auto mut = chunk.owner->to_mutable();
        mut.rebind_stream(stream);
      }
      if (chunk.buffer) { chunk.buffer->set_stream(stream); }
      if (chunk.reader) { borrowed.hold(std::move(*chunk.reader)); }
      chunk = staged_vector_chunk{};
    };

    // Running [n_left x k_join] accumulator, seeded with misses (id -1 at infinite distance) so the
    // first chunk merges against nothing; a miss can only survive for a row with fewer than k
    // corpus rows in total.
    std::unique_ptr<cudf::column> all_rows;
    if (!radius_join) {
      cudf::numeric_scalar<std::int64_t> const miss_id(-1, true, stream);
      cudf::numeric_scalar<float> const miss_distance(
        std::numeric_limits<float>::infinity(), true, stream);
      auto const total = vss::column_size(n_left * k_join, "vector join output");
      acc_neighbors    = cudf::make_column_from_scalar(miss_id, total, stream, mr);
      acc_distances    = cudf::make_column_from_scalar(miss_distance, total, stream, mr);
      cudf::numeric_scalar<std::int64_t> const zero(0, true, stream);
      cudf::numeric_scalar<std::int64_t> const one(1, true, stream);
      all_rows = cudf::sequence(static_cast<cudf::size_type>(n_left), zero, one, stream, mr);
    }
    std::size_t last_edge_bytes = 0;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      // Held for this iteration only; released at the bottom once its compute is ordered,
      // which is what keeps device memory bounded by the chunks in flight, not the corpus.
      auto staged           = std::move(prefetched);
      auto const dataset    = vss::list_column_as_dataset_view(staged.view, dim);
      auto const batch_rows = static_cast<std::int64_t>(dataset.extent(0));
      if (batch_rows == 0) {
        advance(j + 1);
        continue;
      }

      if (radius_join) {
        // Pushed-down corpus predicates: only the rows they keep are searched, and those rows
        // carry their corpus ids, so the kernel's local ids map back through them instead of
        // through the chunk offset.
        std::optional<filtered_chunk> kept;
        auto searched = dataset;
        if (!_request.right_predicates.empty()) {
          kept.emplace(filter_corpus_chunk(*_right_pin,
                                           _request.right_predicates,
                                           j,
                                           dataset,
                                           offset,
                                           *mem_space,
                                           stream,
                                           mr,
                                           batch_telemetry()));
          searched = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
            kept->vectors.data(), kept->rows, dim);
        }
        // The search holds its score tile and the prepared chunk, and its edges grow the result;
        // the last chunk's edge count is the estimate for this one's.
        if (_corpus->is_streaming()) {
          ensure_device_headroom(_sirius_ctx,
                                 *mem_space,
                                 vss::gemm_search_tile_bytes() +
                                   static_cast<std::size_t>(batch_rows) *
                                     static_cast<std::size_t>(dim + 4) * sizeof(float) +
                                   2 * last_edge_bytes);
        }
        auto edges = searched.extent(0) == 0
                       ? vss::threshold_join_result{nullptr, nullptr, nullptr, 0}
                       : threshold_search(res,
                                          searched,
                                          queries,
                                          radius_eps,
                                          metric,
                                          mr,
                                          kGemmMinProbeRows,
                                          count_only && !keyed);
        last_edge_bytes =
          static_cast<std::size_t>(edges.n_edges) * (2 * sizeof(std::int64_t) + sizeof(float));
        advance(j + 1);
        release_staged(staged);
        auto const chunk_base = offset;
        offset += batch_rows;
        if (count_only && !keyed) {
          note_radius_part(edges.n_edges);
        } else if (edges.n_edges > 0) {
          if (kept) {
            auto mapped     = cudf::gather(cudf::table_view{{kept->row_ids->view()}},
                                       edges.neighbors->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK,
                                       stream,
                                       mr);
            edges.neighbors = std::move(mapped->release().front());
          } else if (chunk_base != 0) {
            // Local dataset-batch rows -> right-table row space, the same shift the top-k path
            // applies to its neighbour ids.
            cudf::numeric_scalar<std::int64_t> const off_scalar(chunk_base, true, stream);
            edges.neighbors = cudf::binary_operation(edges.neighbors->view(),
                                                     off_scalar,
                                                     cudf::binary_operator::ADD,
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     stream,
                                                     mr);
          }
          // shaped_join_result carries left_rows as INT32; the kernel emits INT64.
          auto const pairs = static_cast<std::int64_t>(edges.neighbors->size());
          if (best_only) {
            auto const left = cudf::cast(
              edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
            fold_best(left->view().data<std::int32_t>(),
                      edges.neighbors->view().data<std::int64_t>(),
                      edges.distances->view().data<float>(),
                      pairs,
                      std::numeric_limits<float>::infinity(),
                      pin_keys,
                      nullptr);
            continue;
          }
          if (keyed) {
            auto const left = cudf::cast(
              edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
            keep_keyed(left->view().data<std::int32_t>(),
                       edges.neighbors->view().data<std::int64_t>(),
                       edges.distances->view().data<float>(),
                       pairs);
            continue;
          }
          radius_left.push_back(cudf::cast(
            edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
          radius_neighbors.push_back(std::move(edges.neighbors));
          radius_distances.push_back(std::move(edges.distances));
          note_radius_part(pairs);
        }
        continue;
      }

      auto const k_eff = std::min<std::int64_t>(k_join, batch_rows);

      // Expanded L2 and cosine go through the GEMM-ranked search; the unexpanded `exact` mode keeps
      // cuVS.
      if (_corpus->is_streaming()) {
        ensure_device_headroom(
          _sirius_ctx,
          *mem_space,
          vss::gemm_search_tile_bytes() + static_cast<std::size_t>(batch_rows) *
                                            static_cast<std::size_t>(dim + 4) * sizeof(float));
      }
      auto knn =
        gemm_search_enabled() && vss::gemm_search_supports(metric) && n_left >= kGemmMinProbeRows
          ? vss::gemm_topk(res, dataset, queries, k_eff, metric, mr)
          : vss::brute_force_knn(res, dataset, queries, k_eff, metric, mr);

      // The search above is issued, not finished. Staging the next chunk now runs its H2D
      // while the GPU works on this one; the host blocks inside the converter, the device
      // does not.
      advance(j + 1);
      release_staged(staged);

      // Fold in place, the chunk's ids shifted to corpus rows by the fold itself. Every probe row
      // is in every chunk's answer, so the rows are the identity. Unlike the knn_merge_parts
      // fold this replaced, a chunk shorter than k simply contributes fewer candidates, and k has
      // no 1024 ceiling.
      auto const chunk_base = offset;
      offset += batch_rows;
      exhaustive_rows_seen += batch_rows;
      vss::fold_topk_rows(acc_distances->mutable_view().data<float>(),
                          acc_neighbors->mutable_view().data<std::int64_t>(),
                          k_join,
                          knn.distances->view().data<float>(),
                          knn.neighbors->view().data<std::int64_t>(),
                          knn.k,
                          k_eff,
                          all_rows->view().data<std::int64_t>(),
                          n_left,
                          chunk_base,
                          stream);
    }
    emit_best();
  }

  // An empty right table joins to nothing: the answer is empty, as DuckDB's is.
  bool const nothing_searched =
    !radius_join &&
    (!acc_neighbors || (_centroids == nullptr && _cagra == nullptr && exhaustive_rows_seen == 0));
  if (nothing_searched && _right_total_rows > 0) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] right table produced no rows to join against");
  }

  if (count_only) {
    // One row, the pairs this probe batch found; the aggregate above sums the batches.
    cudf::numeric_scalar<std::int64_t> const count(total_pairs, true, stream);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(cudf::make_column_from_scalar(count, 1, stream, mr));
    auto batch = sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, batch_telemetry());
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
    batches.push_back(std::move(batch));
    return output(std::move(batches));
  }

  vss::shaped_join_result shaped;
  if (nothing_searched) {
    shaped.left_rows = cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32});
    shaped.neighbors = cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64});
    shaped.distances = cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32});
  } else if (block != nullptr) {
    // One output per left batch the block touched, shaped from its rows of the accumulator, with
    // left rows counted from the start of that batch.
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
    std::vector<std::size_t> partitions;
    std::int64_t first = 0;
    for (auto const& piece : block->pieces) {
      auto const rows = piece.end - piece.begin;
      std::vector<cudf::size_type> const span{
        static_cast<cudf::size_type>(first * k_join),
        static_cast<cudf::size_type>((first + rows) * k_join)};
      auto neighbors = std::make_unique<cudf::column>(
        cudf::slice(acc_neighbors->view(), span, stream).front(), stream, mr);
      auto distances = std::make_unique<cudf::column>(
        cudf::slice(acc_distances->view(), span, stream).front(), stream, mr);
      auto part = _request.mode == vss::vector_join_mode::global_top_k
                    ? vss::shape_global_top_k(
                        neighbors->view(), distances->view(), rows, k_join, _request.k, stream, mr)
                    : vss::shape_per_row_top_k(
                        std::move(neighbors), std::move(distances), rows, k_join, stream, mr);
      if (piece.begin > 0) {
        cudf::numeric_scalar<std::int32_t> const shift(
          static_cast<std::int32_t>(piece.begin), true, stream);
        part.left_rows = cudf::binary_operation(part.left_rows->view(),
                                                shift,
                                                cudf::binary_operator::ADD,
                                                cudf::data_type{cudf::type_id::INT32},
                                                stream,
                                                mr);
      }
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.push_back(std::move(part.left_rows));
      cols.push_back(std::move(part.neighbors));
      cols.push_back(std::move(part.distances));
      batches.push_back(sirius::make_data_batch(
        std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, batch_telemetry()));
      partitions.push_back(piece.chunk);
      first += rows;
    }
    return std::make_unique<vector_join_stream_block_output>(
      std::move(batches), std::move(partitions), join_in->ticket());
  } else if (radius_join) {
    // Concatenate the per-chunk edge lists. No merge and no truncation test: every edge the
    // kernel emitted is inside eps and nothing later can displace it, so the answer is complete
    // by construction rather than complete-if-k-was-big-enough.
    auto const join_cols = [&](std::vector<std::unique_ptr<cudf::column>>& parts,
                               cudf::type_id id) -> std::unique_ptr<cudf::column> {
      if (parts.empty()) { return cudf::make_empty_column(cudf::data_type{id}); }
      if (parts.size() == 1) { return std::move(parts.front()); }
      std::vector<cudf::column_view> views;
      views.reserve(parts.size());
      for (auto const& c : parts) {
        views.push_back(c->view());
      }
      return cudf::concatenate(views, stream, mr);
    };
    shaped.left_rows = join_cols(radius_left, cudf::type_id::INT32);
    shaped.neighbors = join_cols(radius_neighbors, cudf::type_id::INT64);
    shaped.distances = join_cols(radius_distances, cudf::type_id::FLOAT32);
  } else {
    // The fold is mode-independent; only which of its candidates survive is not.
    switch (_request.mode) {
      case vss::vector_join_mode::global_top_k: {
        // Each left row is searched to depth k_join (k clamped to the corpus), but the batch keeps
        // the requested k: with k beyond one row's candidates the answer spans several rows.
        shaped = vss::shape_global_top_k(
          acc_neighbors->view(), acc_distances->view(), n_left, k_join, _request.k, stream, mr);
        break;
      }
      case vss::vector_join_mode::threshold: {
        // The kernel works in distance space. For cosine with a similarity threshold the
        // user's "score >= eps" is the same set as "distance <= 1 - eps"; for a distance
        // threshold it is eps directly.
        auto const max_distance = _request.output_type == vss::vector_join_output_type::similarity
                                    ? static_cast<float>(1.0 - _request.eps)
                                    : static_cast<float>(_request.eps);
        bool truncated          = false;
        shaped                  = vss::shape_threshold(acc_neighbors->view(),
                                      acc_distances->view(),
                                      n_left,
                                      k_join,
                                      max_distance,
                                      truncated,
                                      stream,
                                      mr);
        if (truncated) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] threshold join truncated: at least one left row "
            "has k=" +
            std::to_string(k_join) +
            " neighbours inside the threshold, so pairs beyond k were never searched for. Raise k "
            "or tighten eps.");
        }
        break;
      }
      case vss::vector_join_mode::per_row_top_k:
      default: {
        shaped = vss::shape_per_row_top_k(
          std::move(acc_neighbors), std::move(acc_distances), n_left, k_join, stream, mr);
        break;
      }
    }
  }

  std::vector<std::unique_ptr<cudf::column>> out_cols;
  out_cols.reserve(3);
  out_cols.push_back(std::move(shaped.left_rows));
  out_cols.push_back(std::move(shaped.neighbors));
  out_cols.push_back(std::move(shaped.distances));
  auto out_table = std::make_unique<cudf::table>(std::move(out_cols));

  auto batch = sirius::make_data_batch(std::move(out_table), *mem_space, stream, batch_telemetry());
  auto batches = std::move(offloaded);
  batches.push_back(std::move(batch));
  return output(std::move(batches));
}

//===----------------------------------------------------------------------===//
// Sink
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::sink(const operator_data& output_data,
                                              ::cuda::stream_ref /*stream*/)
{
  auto const& part         = dynamic_cast<const partitioned_operator_data&>(output_data);
  auto const partition_idx = part.get_partition_idx().value_or(0);
  auto const* block        = dynamic_cast<const vector_join_stream_block_output*>(&output_data);
  auto const& out          = part.get_data_batches();
  for (std::size_t i = 0; i < out.size(); ++i) {
    auto const& batch = out[i];
    for (auto& next_port_info : next_port_after_sink) {
      auto* consumer =
        dynamic_cast<sirius_physical_partition_consumer_operator*>(next_port_info.next_operator);
      if (consumer == nullptr) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream::sink] next operator is not a partition consumer");
      }
      consumer->push_data_batch_partitioned(
        next_port_info.next_operator_port_name,
        batch,
        block != nullptr ? block->partitions()[i] : partition_idx);
    }
  }
}

//===----------------------------------------------------------------------===//
// Memory estimation
//===----------------------------------------------------------------------===//
std::size_t sirius_physical_vector_join_stream::per_left_batch_estimate(std::size_t left_idx,
                                                                        bool with_routing) const
{
  auto const n_left = _probe->chunk_rows(left_idx);
  // No reservation holds an output past a column's row limit: refuse here, once, instead of
  // through every out-of-memory retry of the task.
  auto const k_join =
    _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k;
  vss::column_size(static_cast<std::int64_t>(n_left) * k_join, "vector join output");
  return estimate_for_rows(n_left, with_routing);
}

std::size_t sirius_physical_vector_join_stream::estimate_for_rows(std::size_t n_left,
                                                                  bool with_routing) const
{
  // Live at once: the accumulator, one batch's partial, and the stacked pair the
  // merge reads (2x), plus the merge output. Six [n_left x k] blocks covers it, with
  // the same 1 MiB floor the split design used. Notably independent of the right
  // batch count -- the split design's merge stage scaled with it.
  auto const k     = static_cast<std::size_t>(std::max<std::int64_t>(
    _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k, 1));
  auto const block = n_left * k * (sizeof(std::int64_t) + sizeof(float));

  // cuVS tiles the pairwise distances against a bounded internal workspace, so its
  // scratch does not scale with the search shape -- the two figures recorded on the
  // split path (~35 MB L2, ~209 MB cosine, both at 50k x 50k) are workspace sizes, not
  // a function of n. Modelled as a metric-dependent constant on that basis. Leaving it
  // out entirely is what let tasks reserve far less than they used; these figures are
  // observations from one shape, so treat them as a floor to refine, not a derivation.
  auto const cuvs_scratch =
    (_request.metric == "cosine") ? (std::size_t{220} << 20) : (std::size_t{40} << 20);

  // A streamed corpus also holds the staged chunk itself; it is drawn from this task's
  // budget, so it has to be reserved here too.
  // A CAGRA join reads the corpus through its index: no chunk of it is staged and no GEMM runs.
  std::size_t staged_chunk = 0;
  if (_cagra == nullptr && _corpus && _corpus->is_streaming()) { staged_chunk = _max_chunk_bytes; }
  // A streamed probe side holds its chunk for the whole task, so it is live alongside the
  // corpus chunk rather than instead of it. A probe block holds its rows joined into one matrix,
  // after the chunks they were cut from are dropped.
  if (_probe && _probe->is_streaming()) { staged_chunk += _max_probe_chunk_bytes; }
  if (!_blocks.empty()) {
    staged_chunk += n_left * static_cast<std::size_t>(_request.dim) * sizeof(float);
  }

  // The GEMM-ranked search holds its score tile, the prepared corpus chunk ([rows x d+pad]) and
  // the prepared probe chunk at once, and a threshold search its edge buffer (1M edges to start).
  // Left out, a task under a small pool reserved a fraction of what it used, ran out mid-fold
  // and was restarted from its first chunk, over and over.
  std::size_t gemm_scratch = 0;
  if (_cagra == nullptr && gemm_search_enabled()) {
    auto const row_bytes       = static_cast<std::size_t>(_request.dim + 4) * sizeof(float);
    std::size_t max_chunk_rows = 0;
    for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
      max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
    }
    gemm_scratch = vss::gemm_search_tile_bytes() + max_chunk_rows * row_bytes + n_left * row_bytes;
    if (_request.mode == vss::vector_join_mode::threshold) {
      gemm_scratch += (std::size_t{1} << 20) * (2 * sizeof(std::int64_t) + sizeof(float));
    }
  }

  // Clustered search: each probe row's routing edges (~45 B an edge across assignment and the
  // sort that orders them), and on the bounded paths the candidate buffer and its merge.
  std::size_t routed = 0;
  if (with_routing && _centroids != nullptr) {
    auto const probes = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
    routed            = n_left * probes * 45;
    // A scanned corpus searched like FLOAT16 lists also holds the probe rounded to half and each
    // staged chunk's half copy and norms.
    bool const scan_bounded = _lists == nullptr && _request.metric == "l2" && probes > 1 &&
                              _request.mode != vss::vector_join_mode::threshold &&
                              scan_bounded_enabled();
    if (_lists != nullptr || scan_bounded) {
      routed += std::max<std::size_t>(std::size_t{1} << 22, 4 * n_left * k) * 16 + n_left * k * 32;
    }
    if (scan_bounded) {
      std::size_t max_chunk_rows = 0;
      for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
        max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
      }
      auto const half_row = static_cast<std::size_t>(_request.dim) * sizeof(std::uint16_t);
      routed +=
        max_chunk_rows * (half_row + sizeof(float)) + n_left * (half_row + 4 * sizeof(float));
    }
  }

  // A CAGRA search up to 512 candidates a row works in shared memory. Past that cuVS runs its
  // multi-CTA kernel, which keeps ~32 B a candidate (its results and visited set) for each of up
  // to 65,535 rows at a time.
  std::size_t cagra_scratch = 0;
  if (_cagra != nullptr) {
    auto const itopk = std::max(static_cast<std::size_t>(_request.itopk_size), k);
    if (itopk > 512) { cagra_scratch = std::min<std::size_t>(n_left, 65535) * itopk * 32; }
  }

  return (block * 6) + std::max(cuvs_scratch, gemm_scratch) + staged_chunk + routed +
         cagra_scratch + (std::size_t{1} << 20);
}

std::size_t sirius_physical_vector_join_stream::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // As in the split design, cuVS's on-demand search scratch is not modelled here.
  return std::max<std::size_t>(stats.bytes, std::size_t{1} << 20);
}

std::string_view sirius_physical_vector_join_stream::input_port_for(
  sirius_physical_operator const& producer) const
{
  if (producer.type == SiriusPhysicalOperatorType::CONCAT) {
    return producer.Cast<sirius_physical_concat>().is_build_concat() ? "build" : "default";
  }
  return sirius_physical_operator::input_port_for(producer);
}

std::string sirius_physical_vector_join_stream::params_to_string() const
{
  return _request.left.table + "(" + _request.left.column + ") x " + _request.right.table + "(" +
         _request.right.column + ") metric=" + _request.metric +
         " k=" + std::to_string(_request.k) +
         " mode=" + std::to_string(static_cast<int>(_request.mode)) +
         (_request.best_only ? " keep=best" : "") +
         (_request.earlier_by.empty()
            ? ""
            : (_request.key_differs ? " other_by=" : " earlier_by=") +
                (_request.key_is_rowid ? std::string("rowid") : _request.earlier_by)) +
         " streaming";
}

}  // namespace sirius::op
