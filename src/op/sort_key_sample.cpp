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

#include "op/sort_key_sample.hpp"

#include <cudf/column/column.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <utility>

namespace sirius::op {

namespace {

//! Bytes in host memory. They are not zeroed when made: what follows writes them.
class host_bytes {
 public:
  host_bytes() = default;
  explicit host_bytes(std::size_t size)
    : _bytes(size != 0 ? std::make_unique_for_overwrite<std::uint8_t[]>(size) : nullptr),
      _size(size)
  {
  }

  [[nodiscard]] std::uint8_t* data() noexcept { return _bytes.get(); }
  [[nodiscard]] std::uint8_t const* data() const noexcept { return _bytes.get(); }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }

  [[nodiscard]] host_bytes copy() const
  {
    host_bytes copied(_size);
    if (_size != 0) { std::memcpy(copied.data(), data(), _size); }
    return copied;
  }

 private:
  std::unique_ptr<std::uint8_t[]> _bytes;
  std::size_t _size = 0;
};

}  // namespace

struct sort_key_sample::piece {
  std::uint64_t batch_id = 0;
  std::size_t rows       = 0;  //!< Rows of the batch.
  std::size_t bytes      = 0;  //!< Bytes of the batch.
  std::size_t stride     = 1;  //!< Stride the key rows were taken at.
  std::size_t key_rows   = 0;
  //! The key rows in the layout of cudf::pack(), the data in host memory.
  std::unique_ptr<std::vector<std::uint8_t>> metadata;
  host_bytes data;
};

namespace {

//! A device INT32 column holding first, first + step, ... below @p end.
std::unique_ptr<cudf::column> row_indices(std::size_t first,
                                          std::size_t step,
                                          std::size_t end,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr)
{
  auto const count = end > first ? 1 + (end - first - 1) / step : std::size_t{0};
  cudf::numeric_scalar<cudf::size_type> const init(
    static_cast<cudf::size_type>(first), true, stream, cudf::memory_resources{mr, mr});
  cudf::numeric_scalar<cudf::size_type> const increment(
    static_cast<cudf::size_type>(step), true, stream, cudf::memory_resources{mr, mr});
  return cudf::sequence(
    static_cast<cudf::size_type>(count), init, increment, stream, cudf::memory_resources{mr, mr});
}

//! Which of the key rows kept at one stride are kept at a larger one: first, first + step, ...
struct thinned_rows {
  std::size_t first = 0;
  std::size_t step  = 1;

  //! How many of @p held rows these are.
  [[nodiscard]] std::size_t count(std::size_t held) const noexcept
  {
    return held > first ? 1 + (held - first - 1) / step : 0;
  }
};

//! Of the key rows a batch of @p rows rows keeps at stride @p from, those it keeps at the larger
//! stride @p to.
//! @throws std::logic_error unless both are powers of two and @p to is not the smaller.
thinned_rows rows_to_keep(std::size_t rows, std::size_t from, std::size_t to)
{
  if (!std::has_single_bit(from) || !std::has_single_bit(to) || to < from) {
    throw std::logic_error(
      std::format("[sort_key_sample] cannot thin key rows of stride {} to stride {}", from, to));
  }
  // Kept row i is input row first_kept_row(rows, from) + i * from.
  return {
    (sort_key_sample::first_kept_row(rows, to) - sort_key_sample::first_kept_row(rows, from)) /
      from,
    to / from};
}

//! The rows @p keep of @p keys, taken on the GPU.
std::unique_ptr<cudf::table> thin(cudf::table_view keys,
                                  thinned_rows keep,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  auto index =
    row_indices(keep.first, keep.step, static_cast<std::size_t>(keys.num_rows()), stream, mr);
  return cudf::gather(keys,
                      index->view(),
                      cudf::out_of_bounds_policy::DONT_CHECK,
                      stream,
                      cudf::memory_resources{mr, mr});
}

//! Key rows in the layout of cudf::pack(), in host memory.
struct host_rows {
  std::unique_ptr<std::vector<std::uint8_t>> metadata;
  host_bytes data;
};

//! cudf::pack() starts every buffer at a multiple of this.
constexpr std::size_t packed_alignment = 64;

constexpr std::size_t aligned(std::size_t bytes) noexcept
{
  return (bytes + packed_alignment - 1) / packed_alignment * packed_alignment;
}

/**
 * @brief The rows @p keep of key rows held in host memory, taken there with no GPU work.
 *
 * Handles fixed-width and string columns, with or without nulls. The result is laid out as
 * cudf::pack() would lay those rows out.
 *
 * @return std::nullopt for a column of another type or layout; the caller then takes the rows on
 * the GPU.
 */
std::optional<host_rows> thin_on_host(std::vector<std::uint8_t> const& metadata,
                                      host_bytes const& data,
                                      thinned_rows keep)
{
  // The views point into host memory. They are only read here, never handed to the GPU.
  auto const held  = cudf::unpack(metadata.data(), data.data());
  auto const count = keep.count(static_cast<std::size_t>(held.num_rows()));
  if (count == 0) { return std::nullopt; }
  auto const row = [&](std::size_t kept) { return keep.first + kept * keep.step; };

  struct layout {
    std::size_t width           = 0;  //!< Of a fixed-width value; 0 for strings.
    std::size_t offset_width    = 0;  //!< Of a string offset.
    std::size_t chars           = 0;  //!< Bytes of the kept strings.
    std::uint8_t const* values  = nullptr;
    std::uint8_t const* offsets = nullptr;
    std::size_t values_at       = 0;
    std::size_t offsets_at      = 0;
    std::size_t mask_at         = 0;
  };
  auto const offset_at = [](layout const& column, std::size_t index) {
    if (column.offset_width == sizeof(std::int32_t)) {
      std::int32_t value;
      std::memcpy(&value, column.offsets + index * sizeof(value), sizeof(value));
      return static_cast<std::size_t>(value);
    }
    std::int64_t value;
    std::memcpy(&value, column.offsets + index * sizeof(value), sizeof(value));
    return static_cast<std::size_t>(value);
  };

  auto const mask_bytes = aligned((count + 31) / 32 * sizeof(cudf::bitmask_type));
  std::vector<layout> columns;
  columns.reserve(static_cast<std::size_t>(held.num_columns()));
  std::size_t total = 0;
  for (auto const& column : held) {
    if (column.offset() != 0) { return std::nullopt; }
    layout made;
    made.values = static_cast<std::uint8_t const*>(column.head());
    if (cudf::is_fixed_width(column.type())) {
      if (column.num_children() != 0 || made.values == nullptr) { return std::nullopt; }
      made.width     = cudf::size_of(column.type());
      made.values_at = total;
      total += aligned(count * made.width);
    } else if (column.type().id() == cudf::type_id::STRING) {
      if (column.num_children() != 1) { return std::nullopt; }
      auto const offsets = column.child(0);
      auto const id      = offsets.type().id();
      if (offsets.offset() != 0 || offsets.size() != column.size() + 1 ||
          offsets.head() == nullptr || (id != cudf::type_id::INT32 && id != cudf::type_id::INT64)) {
        return std::nullopt;
      }
      made.offset_width = cudf::size_of(offsets.type());
      made.offsets      = static_cast<std::uint8_t const*>(offsets.head());
      for (std::size_t kept = 0; kept < count; ++kept) {
        made.chars += offset_at(made, row(kept) + 1) - offset_at(made, row(kept));
      }
      if (made.chars != 0 && made.values == nullptr) { return std::nullopt; }
      // INT32 offsets hold the kept strings: they are a part of the strings held.
      made.values_at = total;
      total += aligned(made.chars);
      made.offsets_at = total;
      total += aligned((count + 1) * made.offset_width);
    } else {
      return std::nullopt;
    }
    if (column.nullable()) {
      made.mask_at = total;
      total += mask_bytes;
    }
    columns.push_back(made);
  }

  host_rows out;
  out.data         = host_bytes(total);
  auto* const base = out.data.data();
  std::vector<cudf::column_view> views;
  views.reserve(columns.size());
  for (cudf::size_type position = 0; position < held.num_columns(); ++position) {
    auto const& column = held.column(position);
    auto const& made   = columns[static_cast<std::size_t>(position)];

    cudf::bitmask_type const* mask = nullptr;
    cudf::size_type null_count     = 0;
    if (column.nullable()) {
      auto* const bits = base + made.mask_at;
      std::memset(bits, 0, mask_bytes);
      auto const* const from =
        static_cast<std::uint8_t const*>(static_cast<void const*>(column.null_mask()));
      for (std::size_t kept = 0; kept < count; ++kept) {
        auto const source = row(kept);
        // Bit i of a mask is bit i % 8 of its byte i / 8: the words are little-endian.
        if ((from[source / 8] >> (source % 8)) & 1U) {
          bits[kept / 8] = static_cast<std::uint8_t>(bits[kept / 8] | (1U << (kept % 8)));
        } else {
          ++null_count;
        }
      }
      mask = static_cast<cudf::bitmask_type const*>(static_cast<void const*>(bits));
    }

    if (made.width != 0) {
      auto* const values = base + made.values_at;
      for (std::size_t kept = 0; kept < count; ++kept) {
        std::memcpy(values + kept * made.width, made.values + row(kept) * made.width, made.width);
      }
      views.emplace_back(
        column.type(), static_cast<cudf::size_type>(count), values, mask, null_count);
      continue;
    }

    auto* const chars   = base + made.values_at;
    auto* const offsets = base + made.offsets_at;
    std::size_t written = 0;
    auto const put      = [&](std::size_t index, std::size_t value) {
      if (made.offset_width == sizeof(std::int32_t)) {
        auto const narrow = static_cast<std::int32_t>(value);
        std::memcpy(offsets + index * sizeof(narrow), &narrow, sizeof(narrow));
      } else {
        auto const wide = static_cast<std::int64_t>(value);
        std::memcpy(offsets + index * sizeof(wide), &wide, sizeof(wide));
      }
    };
    for (std::size_t kept = 0; kept < count; ++kept) {
      auto const begin = offset_at(made, row(kept));
      auto const bytes = offset_at(made, row(kept) + 1) - begin;
      put(kept, written);
      if (bytes != 0) { std::memcpy(chars + written, made.values + begin, bytes); }
      written += bytes;
    }
    put(count, written);
    cudf::column_view const offsets_view(
      column.child(0).type(), static_cast<cudf::size_type>(count + 1), offsets, nullptr, 0);
    views.emplace_back(column.type(),
                       static_cast<cudf::size_type>(count),
                       chars,
                       mask,
                       null_count,
                       0,
                       std::vector<cudf::column_view>{offsets_view});
  }
  out.metadata = std::make_unique<std::vector<std::uint8_t>>(
    cudf::pack_metadata(cudf::table_view(views), base, total));
  return out;
}

//! Bytes of the values of @p keys: fixed-width values, and the characters and offsets of strings.
//! At most what cudf::pack() writes for them; columns of other types count as nothing.
std::size_t value_bytes(cudf::table_view keys, ::cuda::stream_ref stream)
{
  auto const rows   = static_cast<std::size_t>(keys.num_rows());
  std::size_t bytes = 0;
  for (auto const& column : keys) {
    if (cudf::is_fixed_width(column.type())) {
      bytes += rows * cudf::size_of(column.type());
    } else if (column.type().id() == cudf::type_id::STRING && rows != 0) {
      bytes += static_cast<std::size_t>(cudf::strings_column_view{column}.chars_size(stream)) +
               rows * sizeof(cudf::size_type);
    }
  }
  return bytes;
}

//! The data of @p packed copied to @p data. Returns its metadata.
std::unique_ptr<std::vector<std::uint8_t>> to_host(cudf::packed_columns packed,
                                                   host_bytes& data,
                                                   ::cuda::stream_ref stream)
{
  data = host_bytes(packed.gpu_data->size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    data.data(), packed.gpu_data->data(), data.size(), cudaMemcpyDeviceToHost, stream.get()));
  // The copy ends before its source is freed and before other tasks read the rows.
  stream.sync();
  return std::move(packed.metadata);
}

//! @p keys as cudf::pack() writes them: the metadata, and the data copied to @p data.
std::unique_ptr<std::vector<std::uint8_t>> pack_to_host(cudf::table_view keys,
                                                        host_bytes& data,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr)
{
  return to_host(cudf::pack(keys, stream, cudf::memory_resources{mr, mr}), data, stream);
}

//! @p data copied to the GPU. The caller keeps @p data alive until the stream is synchronized.
std::unique_ptr<rmm::device_buffer> to_device(host_bytes const& data,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  auto copied = std::make_unique<rmm::device_buffer>(data.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    copied->data(), data.data(), data.size(), cudaMemcpyHostToDevice, stream.get()));
  return copied;
}

}  // namespace

sort_key_sample::sort_key_sample(std::size_t max_key_rows, std::size_t max_key_bytes)
  : _max_key_rows(max_key_rows), _max_key_bytes(max_key_bytes)
{
  if (max_key_rows == 0) {
    throw std::invalid_argument("[sort_key_sample] max_key_rows must be positive");
  }
  if (max_key_bytes == 0) {
    throw std::invalid_argument("[sort_key_sample] max_key_bytes must be positive");
  }
}

std::size_t sort_key_sample::kept_at(std::size_t stride, std::uint64_t const* skip_batch_id) const
{
  std::size_t kept = 0;
  for (auto const& [id, entry] : _pieces) {
    if (skip_batch_id != nullptr && id == *skip_batch_id) { continue; }
    kept += key_row_count(entry->rows, stride);
  }
  return kept;
}

void sort_key_sample::replace(std::shared_ptr<piece const>& slot, std::shared_ptr<piece const> with)
{
  if (slot) {
    _held_rows -= slot->key_rows;
    _held_bytes -= slot->data.size();
    _rows_at_stride -= key_row_count(slot->rows, _stride);
    if (slot->rows != 0) { --_batches_with_rows; }
  }
  _held_rows += with->key_rows;
  _held_bytes += with->data.size();
  _rows_at_stride += key_row_count(with->rows, _stride);
  if (with->rows != 0) { ++_batches_with_rows; }
  slot = std::move(with);
}

void sort_key_sample::set_stride(std::size_t stride)
{
  _stride         = stride;
  _rows_at_stride = kept_at(stride, nullptr);
}

void sort_key_sample::add(std::uint64_t batch_id,
                          cudf::table_view sorted_keys,
                          std::size_t batch_bytes,
                          cucascade::memory::memory_space& space,
                          ::cuda::stream_ref stream)
{
  if (_closed.load(std::memory_order_acquire)) { return; }
  auto const rows = static_cast<std::size_t>(sorted_keys.num_rows());

  auto made      = std::make_shared<piece>();
  made->batch_id = batch_id;
  made->rows     = rows;
  made->bytes    = batch_bytes;
  {
    std::lock_guard lock(_mutex);
    auto const old      = _pieces.find(batch_id);
    auto const old_rows = old != _pieces.end() ? old->second->rows : std::size_t{0};
    auto const batches  = _batches_with_rows - (old_rows != 0 ? 1 : 0) + (rows != 0 ? 1 : 0);
    auto kept = _rows_at_stride - key_row_count(old_rows, _stride) + key_row_count(rows, _stride);
    // Never past the final stride: the rows counted here are a part of the final input. One row
    // a batch is the least kept. The other batches are walked only once the cap is passed.
    made->stride = _stride;
    while (kept > _max_key_rows && kept > batches) {
      made->stride *= 2;
      kept = kept_at(made->stride, &batch_id) + key_row_count(rows, made->stride);
    }
  }
  made->key_rows = key_row_count(rows, made->stride);

  // Wide keys start at the stride their size gives, so a batch over the byte cap is not gathered
  // and packed whole first. The size counts all the batch's rows, so the stride is an estimate
  // for the rows kept: the packed bytes below decide.
  if (made->key_rows > 1) {
    auto const bytes  = static_cast<double>(value_bytes(sorted_keys, stream));
    auto const fits   = static_cast<double>(_max_key_bytes) * static_cast<double>(rows);
    auto const exceed = [&] { return bytes * static_cast<double>(made->key_rows) > fits; };
    while (made->key_rows > 1 && exceed()) {
      made->stride *= 2;
      made->key_rows = key_row_count(rows, made->stride);
    }
  }

  // The rows are packed on the GPU and reach the host only once they fit the byte cap, or are
  // down to the one row a batch keeps whatever its bytes.
  auto const mr = space.get_default_allocator();
  while (made->key_rows != 0) {
    // Stride 1 keeps every row: the batch's columns are packed as they are.
    std::unique_ptr<cudf::table> taken;
    if (made->stride != 1) {
      auto index = row_indices(first_kept_row(rows, made->stride), made->stride, rows, stream, mr);
      taken      = cudf::gather(sorted_keys,
                           index->view(),
                           cudf::out_of_bounds_policy::DONT_CHECK,
                           stream,
                           cudf::memory_resources{mr, mr});
    }
    auto packed =
      cudf::pack(taken ? taken->view() : sorted_keys, stream, cudf::memory_resources{mr, mr});
    if (packed.gpu_data->size() <= _max_key_bytes || made->key_rows == 1) {
      made->metadata = to_host(std::move(packed), made->data, stream);
      break;
    }
    made->stride *= 2;
    made->key_rows = key_row_count(rows, made->stride);
  }

  {
    std::lock_guard lock(_mutex);
    if (_closed.load(std::memory_order_acquire)) { return; }
    auto& slot = _pieces[batch_id];
    if (slot) {
      --_seen.batches;
      _seen.rows -= slot->rows;
      _seen.bytes -= slot->bytes;
    }
    ++_seen.batches;
    _seen.rows += rows;
    _seen.bytes += batch_bytes;
    auto const stride = made->stride;
    replace(slot, std::move(made));
    // A piece thinned for its bytes is past the common stride. So would be one whose stride was
    // chosen before pieces were dropped or replaced by smaller ones.
    if (stride > _stride) { set_stride(stride); }
    while (_rows_at_stride > _max_key_rows && _rows_at_stride > _batches_with_rows) {
      set_stride(_stride * 2);
    }
  }
  thin_held_rows(space, stream);
}

void sort_key_sample::thin_held_rows(cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream)
{
  {
    std::lock_guard lock(_mutex);
    // The caller that is thinning checks the cap again before it stops, so it sees these rows.
    if (_thinning) { return; }
    _thinning = true;
  }
  try {
    auto const mr = space.get_default_allocator();
    while (true) {
      std::size_t stride = 1;
      std::vector<std::shared_ptr<piece const>> dense;
      {
        std::lock_guard lock(_mutex);
        // One row a batch stays whatever the caps: with no more than that held there is nothing
        // to thin, and the pieces are not walked.
        if (!_closed.load(std::memory_order_acquire) && _held_rows > _batches_with_rows &&
            (_held_rows > _max_key_rows || _held_bytes > _max_key_bytes)) {
          for (auto const& [id, entry] : _pieces) {
            if (entry->stride < _stride) { dense.push_back(entry); }
          }
          // At the current stride the rows fit. The bytes are known only once the rows are taken,
          // so the stride doubles for them when every piece is at it and they still do not fit.
          if (dense.empty()) {
            set_stride(_stride * 2);
            for (auto const& [id, entry] : _pieces) {
              dense.push_back(entry);
            }
          }
          stride = _stride;
        }
        // Stops in the step that finds nothing to thin, so no rows added meanwhile are missed.
        if (dense.empty()) {
          _thinning = false;
          return;
        }
      }

      for (auto const& old : dense) {
        auto thinned      = std::make_shared<piece>();
        thinned->batch_id = old->batch_id;
        thinned->rows     = old->rows;
        thinned->bytes    = old->bytes;
        thinned->stride   = stride;
        thinned->key_rows = key_row_count(old->rows, stride);
        bool on_host      = false;
        if (thinned->key_rows == old->key_rows) {
          // As many rows are the same rows: a batch down to its one row. No GPU work for it.
          if (old->metadata) {
            thinned->metadata = std::make_unique<std::vector<std::uint8_t>>(*old->metadata);
          }
          thinned->data = old->data.copy();
        } else if (thinned->key_rows != 0) {
          auto const keep = rows_to_keep(old->rows, old->stride, stride);
          // Fixed-width and string keys are thinned where they are held. Other keys go to the
          // GPU and back.
          if (auto rows = thin_on_host(*old->metadata, old->data, keep)) {
            thinned->metadata = std::move(rows->metadata);
            thinned->data     = std::move(rows->data);
            on_host           = true;
          } else {
            auto copied = to_device(old->data, stream, mr);
            auto view =
              cudf::unpack(old->metadata->data(), static_cast<std::uint8_t const*>(copied->data()));
            auto keys         = thin(view, keep, stream, mr);
            thinned->metadata = pack_to_host(keys->view(), thinned->data, stream, mr);
          }
        }
        std::lock_guard lock(_mutex);
        if (on_host) { ++_thinned_on_host; }
        // A retried task may have replaced the piece meanwhile.
        if (auto slot = _pieces.find(old->batch_id); slot != _pieces.end() && slot->second == old) {
          replace(slot->second, std::move(thinned));
        }
      }
    }
  } catch (...) {
    std::lock_guard lock(_mutex);
    _thinning = false;
    throw;
  }
}

sort_key_sample::totals sort_key_sample::seen() const
{
  std::lock_guard lock(_mutex);
  return _seen;
}

std::size_t sort_key_sample::stride() const
{
  std::lock_guard lock(_mutex);
  return _stride;
}

std::size_t sort_key_sample::host_key_rows() const
{
  std::lock_guard lock(_mutex);
  return _held_rows;
}

std::size_t sort_key_sample::host_key_bytes() const
{
  std::lock_guard lock(_mutex);
  return _held_bytes;
}

std::size_t sort_key_sample::pieces_thinned_on_host() const
{
  std::lock_guard lock(_mutex);
  return _thinned_on_host;
}

void sort_key_sample::clear()
{
  std::unordered_map<std::uint64_t, std::shared_ptr<piece const>> dropped;
  {
    std::lock_guard lock(_mutex);
    dropped.swap(_pieces);
    _held_rows         = 0;
    _held_bytes        = 0;
    _rows_at_stride    = 0;
    _batches_with_rows = 0;
  }
}

sort_key_sample::device_keys sort_key_sample::on_device(cucascade::memory::memory_space& space,
                                                        ::cuda::stream_ref stream) const
{
  device_keys out;
  {
    std::lock_guard lock(_mutex);
    out.stride = _stride;
    out.input  = _seen;
    out.pieces.reserve(_pieces.size());
    for (auto const& [id, entry] : _pieces) {
      out.pieces.push_back(entry);
    }
  }
  std::sort(out.pieces.begin(), out.pieces.end(), [](auto const& a, auto const& b) {
    return a->batch_id < b->batch_id;
  });

  auto const mr = space.get_default_allocator();
  for (auto const& entry : out.pieces) {
    if (key_row_count(entry->rows, out.stride) == 0) { continue; }
    if (entry->stride != out.stride) {
      auto const keep = rows_to_keep(entry->rows, entry->stride, out.stride);
      if (auto rows = thin_on_host(*entry->metadata, entry->data, keep)) {
        // The copy must end before the thinned host rows are freed.
        auto copied = to_device(rows->data, stream, mr);
        stream.sync();
        auto const view =
          cudf::unpack(rows->metadata->data(), static_cast<std::uint8_t const*>(copied->data()));
        out.metadata.push_back(std::move(rows->metadata));
        out.buffers.push_back(std::move(copied));
        out.key_rows += static_cast<std::size_t>(view.num_rows());
        out.tables.push_back(view);
        continue;
      }
    }
    // out.pieces keeps the host copy alive while the device copy is in flight.
    auto copied = to_device(entry->data, stream, mr);
    auto view =
      cudf::unpack(entry->metadata->data(), static_cast<std::uint8_t const*>(copied->data()));
    if (entry->stride != out.stride) {
      auto thinned = thin(view, rows_to_keep(entry->rows, entry->stride, out.stride), stream, mr);
      view         = thinned->view();
      out.thinned.push_back(std::move(thinned));
      // Only the thinned rows stay on the GPU, so the copies never add up to more than the cap.
      stream.sync();
      copied.reset();
    }
    if (copied) { out.buffers.push_back(std::move(copied)); }
    out.key_rows += static_cast<std::size_t>(view.num_rows());
    out.tables.push_back(view);
  }
  return out;
}

}  // namespace sirius::op
