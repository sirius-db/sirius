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

#include "op/merge/detail/kway_comparator.cuh"

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/host_vector.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/memory>
#include <cuda_runtime_api.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::op::merge::detail {

namespace {

static_assert(std::is_trivially_copyable_v<cudf::column_device_view>);
static_assert(std::is_trivially_copyable_v<kway_key_device_view>);

bool is_supported_key_type(cudf::data_type type)
{
  return cudf::is_fixed_width(type) || type.id() == cudf::type_id::STRING;
}

/// How kway_fixed_key_device_view loads a first key column of @p type; generic when the type is
/// not specialised.
key_storage storage_of(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT8: return key_storage::i8;
    case cudf::type_id::INT16: return key_storage::i16;
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DECIMAL32: return key_storage::i32;
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
    case cudf::type_id::DECIMAL64: return key_storage::i64;
    case cudf::type_id::DECIMAL128: return key_storage::i128;
    // BOOL8 is one byte holding 0 or 1.
    case cudf::type_id::BOOL8:
    case cudf::type_id::UINT8: return key_storage::u8;
    case cudf::type_id::UINT16: return key_storage::u16;
    case cudf::type_id::UINT32: return key_storage::u32;
    case cudf::type_id::UINT64: return key_storage::u64;
    case cudf::type_id::FLOAT32: return key_storage::f32;
    case cudf::type_id::FLOAT64: return key_storage::f64;
    default: return key_storage::generic;
  }
}

// --- kway_tuning ---------------------------------------------------------------------------

std::mutex tuning_mutex;
std::optional<kway_tuning> tuning_override;  // set_kway_tuning_for_test

/// The switches of SIRIUS_KWAY_TUNING; unknown names and malformed values are ignored.
kway_tuning tuning_from_environment()
{
  kway_tuning tuning;
  const char* const text = std::getenv("SIRIUS_KWAY_TUNING");
  if (text == nullptr) { return tuning; }
  std::string_view rest{text};
  while (!rest.empty()) {
    const auto end  = rest.find(';');
    const auto item = rest.substr(0, end);
    rest            = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
    const auto eq   = item.find('=');
    if (eq == std::string_view::npos) { continue; }
    const auto digits  = item.substr(eq + 1);
    std::int32_t value = 0;
    const auto parsed  = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size()) { continue; }
    set_kway_tuning_field(tuning, item.substr(0, eq), value);
  }
  return tuning;
}

}  // namespace

/// compare_pairs_for_test: less() of one pair through the view of type View.
template <typename View>
struct less_pairs_fn {
  View view;
  const int32_t* ia;
  const cudf::size_type* ra;
  const int32_t* ib;
  const cudf::size_type* rb;

  __device__ uint8_t operator()(std::size_t i) const noexcept
  {
    return view.less(ia[i], ra[i], ib[i], rb[i]) ? 1 : 0;
  }
};

struct kway_key_comparator::impl {
  /// Pinned host image of `views`. The copy to the device is asynchronous and may read it when
  /// the stream reaches the copy, so it lives as long as the device state.
  cudf::detail::host_vector<std::int8_t> staging;
  /// The column views of every window (window-major) followed by the views of their children.
  rmm::device_buffer views;
  const cudf::column_device_view* columns;  ///< Start of the column views inside `views`.
  rmm::device_uvector<cudf::order> column_order;
  rmm::device_uvector<cudf::null_order> null_precedence;
  int32_t num_inputs;
  cudf::size_type num_columns;
  /// Specialised first key column: the host image of `fixed_inputs` (its copy to the device is
  /// asynchronous, as that of `staging`), the device entries and the view's flags.
  std::vector<fixed_key_input> fixed_staging{};
  std::optional<rmm::device_uvector<fixed_key_input>> fixed_inputs{};
  fixed_key_parts fixed{};
};

kway_tuning current_kway_tuning()
{
  static const kway_tuning from_environment = tuning_from_environment();
  const std::lock_guard lock(tuning_mutex);
  return tuning_override.value_or(from_environment);
}

bool set_kway_tuning_field(kway_tuning& tuning, std::string_view name, std::int32_t value)
{
  if (name == "specialized_keys") {
    tuning.specialized_keys = value;
  } else if (name == "warp_corank") {
    tuning.warp_corank = value;
  } else if (name == "tile_rows") {
    tuning.tile_rows = value;
  } else if (name == "baseline_shape") {
    tuning.baseline_shape = value;
  } else if (name == "threads_per_sm") {
    tuning.threads_per_sm = value;
  } else if (name == "max_block_threads") {
    tuning.max_block_threads = value;
  } else if (name == "min_sub_tile_rows") {
    tuning.min_sub_tile_rows = value;
  } else if (name == "sub_tiles") {
    tuning.sub_tiles = value;
  } else {
    return false;
  }
  return true;
}

void set_kway_tuning_for_test(const kway_tuning& tuning)
{
  const std::lock_guard lock(tuning_mutex);
  tuning_override = tuning;
}

void reset_kway_tuning_for_test()
{
  const std::lock_guard lock(tuning_mutex);
  tuning_override.reset();
}

sync_on_unwind::sync_on_unwind(::cuda::stream_ref stream) noexcept
  : _stream(stream), _uncaught(std::uncaught_exceptions())
{
}

sync_on_unwind::~sync_on_unwind()
{
  // Best effort: an error of the wait cannot be reported from here.
  if (std::uncaught_exceptions() > _uncaught) { (void)cudaStreamSynchronize(_stream.get()); }
}

// Nothing here waits on the stream: the column views of all windows are laid out in one pinned
// host buffer and go to the device in one asynchronous copy, whatever the number of windows.
kway_key_comparator kway_key_comparator::create(std::span<const cudf::table_view> key_windows,
                                                std::span<const cudf::order> column_order,
                                                std::span<const cudf::null_order> null_precedence,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  if (key_windows.empty()) {
    throw std::invalid_argument("kway_key_comparator: at least one key window is required");
  }
  const auto num_columns = key_windows.front().num_columns();
  if (num_columns == 0) {
    throw std::invalid_argument("kway_key_comparator: at least one key column is required");
  }
  if (column_order.size() != static_cast<std::size_t>(num_columns) ||
      null_precedence.size() != static_cast<std::size_t>(num_columns)) {
    throw std::invalid_argument(
      "kway_key_comparator: column_order and null_precedence need one entry per key column");
  }
  for (cudf::size_type c = 0; c < num_columns; ++c) {
    const auto type = key_windows.front().column(c).type();
    if (!is_supported_key_type(type)) {
      throw std::invalid_argument("kway_key_comparator: unsupported type of key column " +
                                  std::to_string(c));
    }
  }
  for (const auto& window : key_windows) {
    if (window.num_columns() != num_columns) {
      throw std::invalid_argument("kway_key_comparator: key windows differ in column count");
    }
    for (cudf::size_type c = 0; c < num_columns; ++c) {
      if (window.column(c).type() != key_windows.front().column(c).type()) {
        throw std::invalid_argument(
          "kway_key_comparator: key windows differ in the type of column " + std::to_string(c));
      }
    }
  }

  // Column c of window i is entry i * num_columns + c.
  std::vector<cudf::column_view> columns;
  columns.reserve(key_windows.size() * static_cast<std::size_t>(num_columns));
  std::size_t view_bytes = 0;
  for (const auto& window : key_windows) {
    for (const auto& column : window) {
      view_bytes += cudf::column_device_view::extent(column);
      columns.push_back(column);
    }
  }

  // Both buffers get room to start the views on an aligned address; the host image and the
  // device copy have the same layout from there on.
  const std::size_t padded_bytes = view_bytes + alignof(cudf::column_device_view);
  auto staging = cudf::detail::make_pinned_vector_async<std::int8_t>(padded_bytes, stream);
  rmm::device_buffer views(padded_bytes, stream, mr);
  auto* const h_begin = static_cast<cudf::column_device_view*>(
    cuda::align_up(static_cast<void*>(staging.data()), alignof(cudf::column_device_view)));
  auto* const d_begin = static_cast<cudf::column_device_view*>(
    cuda::align_up(views.data(), alignof(cudf::column_device_view)));
  // Places the column views at h_begin and their children's views behind them, with the child
  // pointers already relative to d_begin.
  const auto* const d_columns =
    cudf::detail::child_columns_to_device_array<cudf::column_device_view>(
      columns.begin(), columns.end(), h_begin, d_begin);

  // The copies queued from here on read `staging`, the caller's two spans and the state's
  // fixed_staging. `staging` and `state` are declared before the guard, so a throw waits for the
  // stream before either is freed.
  std::unique_ptr<impl> state;
  const sync_on_unwind drain{stream};
  cudf::detail::cuda_memcpy_async<std::int8_t>(
    cudf::device_span<std::int8_t>{reinterpret_cast<std::int8_t*>(d_begin), view_bytes},
    cudf::host_span<const std::int8_t>{reinterpret_cast<const std::int8_t*>(h_begin),
                                       view_bytes,
                                       staging.get_allocator().is_device_accessible()},
    stream);
  auto d_column_order = cudf::detail::make_device_uvector_async(
    cudf::host_span<const cudf::order>{column_order.data(), column_order.size()}, stream, mr);
  auto d_null_precedence = cudf::detail::make_device_uvector_async(
    cudf::host_span<const cudf::null_order>{null_precedence.data(), null_precedence.size()},
    stream,
    mr);

  state = std::make_unique<impl>(impl{std::move(staging),
                                      std::move(views),
                                      d_columns,
                                      std::move(d_column_order),
                                      std::move(d_null_precedence),
                                      static_cast<int32_t>(key_windows.size()),
                                      num_columns,
                                      {},
                                      std::nullopt,
                                      {}});

  // The specialised view of a fixed-width first key column: one entry per window, in one more
  // asynchronous copy.
  const auto storage     = storage_of(key_windows.front().column(0).type());
  const auto specialize  = current_kway_tuning().specialized_keys;
  const bool wanted_here = specialize >= 2 || (specialize == 1 && num_columns == 1);
  if (storage != key_storage::generic && wanted_here) {
    state->fixed_staging.reserve(key_windows.size());
    bool any_nullable = false;
    for (const auto& window : key_windows) {
      const auto& column = window.column(0);
      const auto* const first =
        column.head<std::uint8_t>() +
        static_cast<std::size_t>(column.offset()) * cudf::size_of(column.type());
      state->fixed_staging.push_back(
        fixed_key_input{first, column.nullable() ? column.null_mask() : nullptr, column.offset()});
      any_nullable = any_nullable || column.nullable();
    }
    state->fixed_inputs.emplace(cudf::detail::make_device_uvector_async(
      cudf::host_span<const fixed_key_input>{state->fixed_staging.data(),
                                             state->fixed_staging.size()},
      stream,
      mr));
    const bool descending = column_order.front() == cudf::order::DESCENDING;
    // A null orders first when nulls are BEFORE and the column ascends, or AFTER and it descends.
    const bool nulls_first = (null_precedence.front() == cudf::null_order::BEFORE) != descending;
    state->fixed =
      fixed_key_parts{storage, state->fixed_inputs->data(), descending, nulls_first, any_nullable};
  }
  return kway_key_comparator(std::move(state));
}

kway_key_comparator::kway_key_comparator(std::unique_ptr<impl> state) : _impl(std::move(state)) {}

kway_key_comparator::kway_key_comparator(kway_key_comparator&&) noexcept            = default;
kway_key_comparator& kway_key_comparator::operator=(kway_key_comparator&&) noexcept = default;
kway_key_comparator::~kway_key_comparator()                                         = default;

int32_t kway_key_comparator::num_inputs() const noexcept { return _impl->num_inputs; }

bool kway_key_comparator::specialized() const noexcept
{
  return _impl->fixed.storage != key_storage::generic;
}

fixed_key_parts fixed_key_parts_of(const kway_key_comparator& cmp) { return cmp._impl->fixed; }

kway_key_device_view device_view_of(const kway_key_comparator& cmp)
{
  const auto& state = *cmp._impl;
  return kway_key_device_view{state.columns,
                              state.column_order.data(),
                              state.null_precedence.data(),
                              state.num_inputs,
                              state.num_columns};
}

void compare_pairs_for_test(const kway_key_comparator& cmp,
                            cudf::device_span<const int32_t> ia,
                            cudf::device_span<const cudf::size_type> ra,
                            cudf::device_span<const int32_t> ib,
                            cudf::device_span<const cudf::size_type> rb,
                            cudf::device_span<uint8_t> out,
                            ::cuda::stream_ref stream)
{
  if (ia.size() != out.size() || ra.size() != out.size() || ib.size() != out.size() ||
      rb.size() != out.size()) {
    throw std::invalid_argument("compare_pairs_for_test: spans differ in size");
  }
  with_key_view(cmp, [&](auto view) {
    thrust::transform(
      rmm::exec_policy_nosync(stream),
      thrust::counting_iterator<std::size_t>(0),
      thrust::counting_iterator<std::size_t>(out.size()),
      out.begin(),
      less_pairs_fn<decltype(view)>{view, ia.data(), ra.data(), ib.data(), rb.data()});
  });
}

}  // namespace sirius::op::merge::detail
