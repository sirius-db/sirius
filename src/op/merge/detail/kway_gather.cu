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

#include "cudf/bitmask_buffer.hpp"
#include "cudf/column_data_buffer.hpp"
#include "op/merge/detail/kway_merge_detail.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda_runtime_api.h>
#include <thrust/for_each.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::op::merge::detail {

namespace {

/// The (input, row) map as raw device pointers.
struct gather_map {
  std::int32_t const* input;
  cudf::size_type const* row;
};

/// Validity of output row j: the bit of its source row, or valid when the source window's column
/// has no null mask.
struct source_valid_fn {
  gather_map map;
  cudf::bitmask_type const* const* masks;  ///< Per window; nullptr when not nullable.
  cudf::size_type const* mask_offsets;     ///< Per window: the column view's offset().

  __device__ bool operator()(cudf::size_type j) const
  {
    auto const input = map.input[j];
    auto const* mask = masks[input];
    return mask == nullptr || cudf::bit_is_set(mask, mask_offsets[input] + map.row[j]);
  }
};

/// Copies one fixed-width value as the unsigned integer of its width.
template <typename Storage>
struct copy_fixed_fn {
  gather_map map;
  void const* const* sources;  ///< Per window: the first value of the (sliced) column.

  __device__ Storage operator()(cudf::size_type j) const
  {
    auto const* source = static_cast<Storage const*>(sources[map.input[j]]);
    return source[map.row[j]];
  }
};

/// Where one window's STRING column keeps its rows.
struct string_source {
  char const* chars;    ///< Start of the chars buffer (offset values are relative to it).
  void const* offsets;  ///< Offset of the view's row 0: int32 or int64 values.
  bool large;           ///< True when the offsets are int64.

  __device__ std::int64_t offset_at(cudf::size_type row) const
  {
    return large ? static_cast<std::int64_t const*>(offsets)[row]
                 : static_cast<std::int64_t>(static_cast<std::int32_t const*>(offsets)[row]);
  }
};

struct column_staging {
  std::vector<cudf::bitmask_type const*> masks;
  std::vector<cudf::size_type> mask_offsets;
  std::vector<void const*> fixed_sources;
  std::vector<string_source> string_sources;
};

/// CUDA can read the host descriptors after their asynchronous uploads return.
/// Keep the source arrays alive through the gather's existing read-back wait.
struct gather_staging {
  std::vector<column_staging> columns;
  ::cuda::stream_ref stream;
  bool uploads_complete{false};

  ~gather_staging()
  {
    // On an exception before the read-back, drain the queued copies before freeing their sources.
    if (!uploads_complete) { (void)cudaStreamSynchronize(stream.get()); }
  }
};

/// (pointer, size) of the string of output row j; a null source row is an empty string.
struct string_pair_fn {
  gather_map map;
  string_source const* sources;
  bool nullable;
  source_valid_fn valid;

  __device__ cudf::strings::detail::string_index_pair operator()(cudf::size_type j) const
  {
    if (nullable && !valid(j)) { return {nullptr, 0}; }
    auto const& source = sources[map.input[j]];
    auto const row     = map.row[j];
    auto const begin   = source.offset_at(row);
    return {source.chars + begin, static_cast<cudf::size_type>(source.offset_at(row + 1) - begin)};
  }
};

/// The byte size of a string_index_pair.
struct pair_size_fn {
  __device__ cudf::size_type operator()(cudf::strings::detail::string_index_pair const& pair) const
  {
    return pair.second;
  }
};

/// A STRING column whose strings average at most this many bytes is gathered by
/// copy_short_strings_fn, one thread per string.
constexpr std::int64_t kShortStringAverageBytes = 32;
/// The longest string copy_short_strings_fn copies; a longer one sends the column to the batched
/// copy, whose cost does not depend on the longest string.
constexpr cudf::size_type kShortStringCopyLimit = 256;

/// Copies the string of output row j to its place in the output chars, or raises the flag when
/// the string is longer than kShortStringCopyLimit.
template <typename PairIterator>
struct copy_short_strings_fn {
  PairIterator pairs;
  std::int32_t const* offsets;  ///< Output offsets, rows + 1 values.
  char* chars;                  ///< Output chars.
  std::int32_t* too_long;       ///< Set to 1 when some string was not copied.

  __device__ void operator()(cudf::size_type j) const
  {
    cudf::strings::detail::string_index_pair const pair = pairs[j];
    if (pair.second > kShortStringCopyLimit) {
      *too_long = 1;
      return;
    }
    char* const out = chars + offsets[j];
    for (cudf::size_type b = 0; b < pair.second; ++b) {
      out[b] = pair.first[b];
    }
  }
};

/// The output null mask of one column; an empty buffer when no window's column is nullable.
struct gathered_validity {
  sirius::bitmask_buffer mask;
  rmm::device_uvector<cudf::bitmask_type const*> masks;
  rmm::device_uvector<cudf::size_type> mask_offsets;
  bool nullable{false};

  [[nodiscard]] source_valid_fn device_fn(gather_map map) const
  {
    return source_valid_fn{map, masks.data(), mask_offsets.data()};
  }
};

/// Builds the output null mask from the null mask bit of every source row (the null counts of the
/// windows are not read) and adds the number of valid rows to @p valid_count, a zeroed device
/// counter. Does not wait on the stream.
gathered_validity gather_validity(std::span<const cudf::table_view> windows,
                                  cudf::size_type column,
                                  gather_map map,
                                  cudf::size_type rows,
                                  cudf::size_type* valid_count,
                                  column_staging& staging,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto& masks        = staging.masks;
  auto& mask_offsets = staging.mask_offsets;
  masks.resize(windows.size());
  mask_offsets.resize(windows.size());
  bool nullable = false;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    auto const& col = windows[i].column(column);
    masks[i]        = col.null_mask();
    mask_offsets[i] = col.offset();
    nullable        = nullable || col.nullable();
  }
  gathered_validity result{cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                           cudf::detail::make_device_uvector_async(masks, stream, temp_mr),
                           cudf::detail::make_device_uvector_async(mask_offsets, stream, temp_mr),
                           nullable};
  if (nullable) {
    // cudf::detail::valid_if without its read-back of the count.
    result.mask = cudf::create_null_mask(rows, cudf::mask_state::UNINITIALIZED, stream, mr);
    constexpr cudf::size_type block_size{256};
    cudf::detail::grid_1d const grid{rows, block_size};
    cudf::detail::valid_if_kernel<block_size>
      <<<grid.num_blocks, grid.num_threads_per_block, 0, stream.get()>>>(
        static_cast<cudf::bitmask_type*>(result.mask.data()),
        cuda::counting_iterator<cudf::size_type>{0},
        rows,
        result.device_fn(map),
        valid_count);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
  }
  return result;
}

template <typename Storage>
column_data_buffer gather_fixed_values(std::span<const cudf::table_view> windows,
                                       cudf::size_type column,
                                       gather_map map,
                                       cudf::size_type rows,
                                       column_staging& staging,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto& sources      = staging.fixed_sources;
  sources.resize(windows.size());
  for (std::size_t i = 0; i < windows.size(); ++i) {
    auto const& col = windows[i].column(column);
    // data<T>() only accepts the column's own representation; the copy goes by width.
    sources[i] = static_cast<Storage const*>(col.head()) + col.offset();
  }
  auto const d_sources = cudf::detail::make_device_uvector_async(sources, stream, temp_mr);

  // Preserve RMM's 256-byte alignment without rounding CUDA allocations up to 256 bytes.
  auto values = [&] {
    auto const count = static_cast<std::size_t>(rows);
    if constexpr (std::is_same_v<column_data_buffer, rmm::device_buffer>) {
      return make_column_data_buffer(count * sizeof(Storage), stream, mr);
    } else {
      return make_typed_column_buffer<Storage>(count, stream, mr).template as_bytes<std::byte>();
    }
  }();
  auto const begin = cuda::counting_iterator<cudf::size_type>{0};
  thrust::transform(rmm::exec_policy_nosync(stream, temp_mr),
                    begin,
                    begin + rows,
                    reinterpret_cast<Storage*>(values.data()),
                    copy_fixed_fn<Storage>{map, d_sources.data()});
  return values;
}

column_data_buffer gather_fixed_width(std::span<const cudf::table_view> windows,
                                      cudf::size_type column,
                                      gather_map map,
                                      cudf::size_type rows,
                                      column_staging& staging,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  switch (cudf::size_of(windows.front().column(column).type())) {
    case 1:
      return gather_fixed_values<std::uint8_t>(windows, column, map, rows, staging, stream, mr);
    case 2:
      return gather_fixed_values<std::uint16_t>(windows, column, map, rows, staging, stream, mr);
    case 4:
      return gather_fixed_values<std::uint32_t>(windows, column, map, rows, staging, stream, mr);
    case 8:
      return gather_fixed_values<std::uint64_t>(windows, column, map, rows, staging, stream, mr);
    case 16:
      return gather_fixed_values<unsigned __int128>(
        windows, column, map, rows, staging, stream, mr);
    default:
      throw std::invalid_argument("gather_kway: unsupported fixed-width size in column " +
                                  std::to_string(column));
  }
}

/// One output column whose kernels are queued; its null count, and the chars size of a STRING
/// column, are still on the device.
struct pending_column {
  gathered_validity validity;
  column_data_buffer values;                                  ///< Fixed-width only.
  std::optional<rmm::device_uvector<string_source>> sources;  ///< STRING only.
  std::unique_ptr<cudf::column> offsets;                      ///< STRING only: int32 offsets.
};

/// The (pointer, size) pair of every output row of a STRING column.
auto string_pairs(pending_column const& pending, gather_map map)
{
  return cuda::transform_iterator(
    cuda::counting_iterator<cudf::size_type>{0},
    string_pair_fn{
      map, pending.sources->data(), pending.validity.nullable, pending.validity.device_fn(map)});
}

/// Queues the null mask and the int32 offsets of a STRING column; the last offset, the chars
/// size, also goes to the device slot @p chars_bytes with 64 bits. Does not wait on the stream.
pending_column start_strings(std::span<const cudf::table_view> windows,
                             cudf::size_type column,
                             gather_map map,
                             cudf::size_type rows,
                             cudf::size_type* valid_count,
                             std::int64_t* chars_bytes,
                             column_staging& staging,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto& sources      = staging.string_sources;
  sources.resize(windows.size());
  for (std::size_t i = 0; i < windows.size(); ++i) {
    auto const& col = windows[i].column(column);
    // A 0-row strings column may have no children; the map cannot reference it.
    if (col.size() == 0 || col.num_children() == 0) {
      sources[i] = string_source{nullptr, nullptr, false};
      continue;
    }
    cudf::strings_column_view const strings{col};
    auto const offsets = strings.offsets();
    auto const large   = offsets.type().id() == cudf::type_id::INT64;
    auto const* first  = large
                           ? static_cast<void const*>(offsets.data<std::int64_t>() + col.offset())
                           : static_cast<void const*>(offsets.data<std::int32_t>() + col.offset());
    sources[i]         = string_source{strings.chars_begin(stream), first, large};
  }
  pending_column pending{
    gather_validity(windows, column, map, rows, valid_count, staging, stream, mr),
    make_column_data_buffer(0, stream, mr),
    cudf::detail::make_device_uvector_async(sources, stream, temp_mr),
    cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, rows + 1, cudf::mask_state::UNALLOCATED, stream, mr)};

  // The first pass of cudf's make_offsets_child_column, without its read-back of the total: the
  // scan accumulates in 64 bits, stores 32-bit offsets and saves the exact total in the slot.
  // The input has rows + 1 values; the last one (0) is never added.
  auto const sizes = cuda::transform_iterator(string_pairs(pending, map), pair_size_fn{});
  auto const input = cudf::detail::make_counting_transform_iterator(
    0, cudf::strings::detail::string_offsets_fn{sizes, rows});
  auto* const d_offsets = pending.offsets->mutable_view().data<std::int32_t>();
  thrust::exclusive_scan(
    rmm::exec_policy_nosync(stream, temp_mr),
    input,
    input + rows + 1,
    cudf::detail::make_sizes_to_offsets_iterator(d_offsets, d_offsets + rows + 1, chars_bytes),
    std::int64_t{0});
  return pending;
}

/// The chars of a STRING column through cudf's batched copy.
template <typename PairIterator>
auto gather_chars_batched(cudf::column_view const& offsets,
                          std::int64_t chars_bytes,
                          PairIterator pairs,
                          cudf::size_type rows,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr)
{
  return strings_data_buffer(
    cudf::strings::detail::make_chars_buffer(offsets, chars_bytes, pairs, rows, stream, mr));
}

/// Gathers the chars of a STRING column once its chars size is on the host. A column of short
/// strings is copied one thread per string; @p too_long, a zeroed device flag, is then set when
/// a string was too long for that and the chars must be gathered again (regather_strings).
/// Returns the column and whether the flag has to be checked.
std::pair<std::unique_ptr<cudf::column>, bool> finish_strings(pending_column&& pending,
                                                              gather_map map,
                                                              cudf::size_type rows,
                                                              cudf::size_type null_count,
                                                              std::int64_t chars_bytes,
                                                              std::int32_t* too_long,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr)
{
  auto const pairs     = string_pairs(pending, map);
  auto const threshold = cudf::strings::get_offset64_threshold();
  CUDF_EXPECTS(cudf::strings::is_large_strings_enabled() || chars_bytes < threshold,
               "Size of output exceeds the column size limit",
               std::overflow_error);
  if (chars_bytes >= threshold) {
    // Past the large-strings threshold the offsets are int64: cudf builds them again (it waits
    // on the stream for the total).
    auto const sizes = cuda::transform_iterator(pairs, pair_size_fn{});
    std::tie(pending.offsets, chars_bytes) =
      cudf::strings::detail::make_offsets_child_column(sizes, sizes + rows, stream, mr);
  }
  auto const short_strings = chars_bytes < threshold &&
                             chars_bytes <= kShortStringAverageBytes * rows &&
                             pending.offsets->type().id() == cudf::type_id::INT32;
  auto chars = short_strings ? strings_data_buffer(make_typed_column_buffer<char>(
                                 static_cast<std::size_t>(chars_bytes), stream, mr))
                             : gather_chars_batched(
                                 pending.offsets->view(), chars_bytes, pairs, rows, stream, mr);
  if (short_strings) {
    auto const begin = cuda::counting_iterator<cudf::size_type>{0};
    thrust::for_each(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      begin,
      begin + rows,
      copy_short_strings_fn<decltype(pairs)>{pairs,
                                             pending.offsets->view().data<std::int32_t>(),
                                             static_cast<char*>(chars.data()),
                                             too_long});
  }
  return {cudf::make_strings_column(rows,
                                    std::move(pending.offsets),
                                    std::move(chars),
                                    null_count,
                                    std::move(pending.validity.mask)),
          short_strings};
}

/// Gathers the chars of a finished STRING column again, through the batched copy. @p pending is
/// what finish_strings left of the column's state: the device arrays its string pairs read.
std::unique_ptr<cudf::column> regather_strings(std::unique_ptr<cudf::column> column,
                                               pending_column const& pending,
                                               gather_map map,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  auto const rows       = column->size();
  auto const null_count = column->null_count();
  auto const chars_bytes =
    static_cast<std::int64_t>(cudf::strings_column_view{column->view()}.chars_size(stream));
  auto contents = column->release();
  auto chars    = gather_chars_batched(
    contents.children.front()->view(), chars_bytes, string_pairs(pending, map), rows, stream, mr);
  return cudf::make_strings_column(rows,
                                   std::move(contents.children.front()),
                                   std::move(chars),
                                   null_count,
                                   std::move(*contents.null_mask));
}

/// Copies @p read_back.source to the host and waits for it.
void copy_to_host(gather_read_back const& read_back, ::cuda::stream_ref stream)
{
  if (read_back.source.empty()) { return; }
  CUDF_CUDA_TRY(cudaMemcpyAsync(read_back.destination.data(),
                                read_back.source.data(),
                                read_back.source.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
}

void validate_schema(std::span<const cudf::table_view> windows)
{
  if (windows.empty()) { throw std::invalid_argument("gather_kway: no windows"); }
  auto const& first = windows.front();
  for (cudf::size_type c = 0; c < first.num_columns(); ++c) {
    auto const type = first.column(c).type();
    if (!cudf::is_fixed_width(type) && type.id() != cudf::type_id::STRING) {
      throw std::invalid_argument("gather_kway: unsupported type in column " + std::to_string(c));
    }
  }
  for (std::size_t i = 1; i < windows.size(); ++i) {
    if (windows[i].num_columns() != first.num_columns()) {
      throw std::invalid_argument("gather_kway: window " + std::to_string(i) +
                                  " has a different column count");
    }
    for (cudf::size_type c = 0; c < first.num_columns(); ++c) {
      if (!cudf::have_same_types(first.column(c), windows[i].column(c))) {
        throw std::invalid_argument("gather_kway: window " + std::to_string(i) +
                                    " has a different type in column " + std::to_string(c));
      }
    }
  }
}

}  // namespace

cudf::size_type max_gather_rows(cudf::table_view const& schema) noexcept
{
  auto const limit = std::numeric_limits<cudf::size_type>::max();
  for (auto const& column : schema) {
    if (column.type().id() == cudf::type_id::STRING) { return limit - 1; }
  }
  return limit;
}

// Every column's kernels are queued first; the null counts and the STRING chars sizes they
// leave on the device then come back in one copy, together with the caller's read-back, so the
// waits on the stream do not grow with the number of columns or windows.
std::unique_ptr<cudf::table> gather_kway(std::span<const cudf::table_view> windows,
                                         cudf::device_span<const std::int32_t> src_input,
                                         cudf::device_span<const cudf::size_type> src_row,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         gather_read_back read_back)
{
  validate_schema(windows);
  if (src_input.size() != src_row.size()) {
    throw std::invalid_argument("gather_kway: src_input and src_row differ in size");
  }
  if (src_input.size() > static_cast<std::size_t>(max_gather_rows(windows.front()))) {
    throw std::invalid_argument("gather_kway: the map exceeds the column size limit");
  }
  if (read_back.source.size() != read_back.destination.size()) {
    throw std::invalid_argument("gather_kway: the read-back source and destination differ in size");
  }
  auto const rows = static_cast<cudf::size_type>(src_input.size());
  if (rows == 0) {
    copy_to_host(read_back, stream);
    return cudf::empty_like(windows.front());
  }

  gather_map const map{src_input.data(), src_row.data()};
  auto const temp_mr     = cudf::get_current_device_resource_ref();
  auto const num_columns = static_cast<std::size_t>(windows.front().num_columns());
  auto const is_string   = [&](std::size_t c) {
    return windows.front().column(static_cast<cudf::size_type>(c)).type().id() ==
           cudf::type_id::STRING;
  };
  std::size_t num_strings = 0;
  for (std::size_t c = 0; c < num_columns; ++c) {
    num_strings += is_string(c) ? 1 : 0;
  }

  // What comes back from the device, as 64-bit words: the chars size of every STRING column,
  // then, as size_type, the valid rows of every column and the caller's read-back.
  auto const num_counts = num_columns + read_back.source.size();
  rmm::device_uvector<std::int64_t> totals(num_strings + (num_counts + 1) / 2, stream, temp_mr);
  CUDF_CUDA_TRY(
    cudaMemsetAsync(totals.data(), 0, totals.size() * sizeof(std::int64_t), stream.get()));
  auto* const d_chars_bytes = totals.data();
  auto* const d_valid_count = reinterpret_cast<cudf::size_type*>(totals.data() + num_strings);
  if (!read_back.source.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_valid_count + num_columns,
                                  read_back.source.data(),
                                  read_back.source.size() * sizeof(cudf::size_type),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
  }

  std::vector<pending_column> pending;
  pending.reserve(num_columns);
  gather_staging staging{std::vector<column_staging>(num_columns), stream};
  for (std::size_t c = 0, s = 0; c < num_columns; ++c) {
    auto const column = static_cast<cudf::size_type>(c);
    auto& host        = staging.columns[c];
    if (is_string(c)) {
      pending.push_back(start_strings(
        windows, column, map, rows, d_valid_count + c, d_chars_bytes + s++, host, stream, mr));
    } else {
      // The values before the validity, so a rejected width throws before anything else.
      auto values = gather_fixed_width(windows, column, map, rows, host, stream, mr);
      pending.push_back(pending_column{
        gather_validity(windows, column, map, rows, d_valid_count + c, host, stream, mr),
        std::move(values),
        std::nullopt,
        nullptr});
    }
  }

  // The one wait every call makes.
  auto const host_totals = cudf::detail::make_pinned_vector_async(totals, stream);
  stream.sync();
  staging.uploads_complete = true;
  std::vector<cudf::size_type> counts(num_counts);
  std::memcpy(
    counts.data(), host_totals.data() + num_strings, num_counts * sizeof(cudf::size_type));
  if (!read_back.source.empty()) {
    std::memcpy(read_back.destination.data(),
                counts.data() + num_columns,
                read_back.source.size() * sizeof(cudf::size_type));
  }

  // One flag per STRING column: a string was too long for the short-string copy.
  rmm::device_uvector<std::int32_t> too_long(num_strings, stream, temp_mr);
  if (num_strings > 0) {
    CUDF_CUDA_TRY(
      cudaMemsetAsync(too_long.data(), 0, too_long.size() * sizeof(std::int32_t), stream.get()));
  }
  bool check_too_long = false;

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(num_columns);
  for (std::size_t c = 0, s = 0; c < num_columns; ++c) {
    auto& column          = pending[c];
    auto const null_count = column.validity.nullable ? rows - counts[c] : 0;
    if (is_string(c)) {
      auto finished = finish_strings(
        std::move(column), map, rows, null_count, host_totals[s], too_long.data() + s, stream, mr);
      ++s;
      columns.push_back(std::move(finished.first));
      check_too_long = check_too_long || finished.second;
    } else {
      columns.push_back(std::make_unique<cudf::column>(
        windows.front().column(static_cast<cudf::size_type>(c)).type(),
        rows,
        std::move(column.values),
        std::move(column.validity.mask),
        null_count));
    }
  }
  // The chars of the STRING columns are gathered after the read-back. The flags of the
  // short-string copies come back in the same wait.
  if (num_strings > 0) {
    if (!check_too_long) {
      stream.sync();
    } else {
      auto const host_too_long = cudf::detail::make_pinned_vector_async(too_long, stream);
      stream.sync();
      bool regathered = false;
      for (std::size_t c = 0, s = 0; c < num_columns; ++c) {
        if (!is_string(c)) { continue; }
        if (host_too_long[s++] != 0) {
          columns[c] = regather_strings(std::move(columns[c]), pending[c], map, stream, mr);
          regathered = true;
        }
      }
      if (regathered) { stream.sync(); }
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace sirius::op::merge::detail
