// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "output/host_arrow_export.hpp"

#include "sirius/exception.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace sirius::output {
namespace {

using host_buffer = std::unique_ptr<void, decltype(&std::free)>;

host_buffer allocate_host(std::size_t bytes, const host_buffer_allocator& allocate)
{
  const auto size = std::max<std::size_t>(bytes, 1);
  host_buffer buffer(allocate ? allocate(size) : std::malloc(size), std::free);
  if (!buffer) throw std::bad_alloc{};
  return buffer;
}

host_buffer copy_to_host(const void* source,
                         std::size_t bytes,
                         ::cuda::stream_ref stream,
                         const host_buffer_allocator& allocate)
{
  auto buffer = allocate_host(bytes, allocate);
  if (!bytes) return buffer;
  CUDF_CUDA_TRY(cudaMemcpyAsync(buffer.get(), source, bytes, cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return buffer;
}

struct host_column {
  host_buffer validity{nullptr, std::free};
  host_buffer data{nullptr, std::free};
  host_buffer offsets{nullptr, std::free};
  std::array<const void*, 3> buffers{};
};

owned_arrow_array export_column(cudf::column_view column,
                                ::cuda::stream_ref stream,
                                const host_buffer_allocator& allocate)
{
  auto owned            = std::make_unique<host_column>();
  const auto rows       = static_cast<std::size_t>(column.size());
  const auto mask_bytes = (rows + 7) / 8;
  if (column.nullable() && column.null_count() != 0) {
    if (column.offset() == 0) {
      owned->validity = copy_to_host(column.null_mask(), mask_bytes, stream, allocate);
    } else {
      auto mask       = cudf::copy_bitmask(column, stream);
      owned->validity = copy_to_host(mask.data(), mask_bytes, stream, allocate);
    }
  }

  switch (column.type().id()) {
    case cudf::type_id::STRING: {
      owned->offsets = allocate_host((rows + 1) * sizeof(int32_t), allocate);
      auto* out      = static_cast<int32_t*>(owned->offsets.get());
      if (!rows) {
        out[0] = 0;
        break;
      }
      cudf::strings_column_view strings(column);
      const auto offsets  = strings.offsets();
      auto export_strings = [&]<class T>() {
        auto buffer = copy_to_host(
          offsets.data<T>() + column.offset(), (rows + 1) * sizeof(T), stream, allocate);
        const auto* values = static_cast<const T*>(buffer.get());
        const auto first   = values[0];
        const auto bytes   = values[rows] - first;
        if (bytes > std::numeric_limits<int32_t>::max())
          throw invalid_input_exception("String result batch exceeds Arrow UTF-8 offset range");
        for (std::size_t i = 0; i <= rows; ++i)
          out[i] = static_cast<int32_t>(values[i] - first);
        if (bytes)
          owned->data = copy_to_host(
            strings.chars_begin(stream) + first, static_cast<std::size_t>(bytes), stream, allocate);
      };
      if (offsets.type().id() == cudf::type_id::INT64)
        export_strings.template operator()<int64_t>();
      else
        export_strings.template operator()<int32_t>();
      break;
    }
    case cudf::type_id::TIMESTAMP_DAYS:
      owned->data =
        copy_to_host(column.data<cudf::timestamp_D>(), rows * sizeof(int32_t), stream, allocate);
      break;
    case cudf::type_id::INT32:
      owned->data = copy_to_host(column.data<int32_t>(), rows * sizeof(int32_t), stream, allocate);
      break;
    case cudf::type_id::INT64:
      owned->data = copy_to_host(column.data<int64_t>(), rows * sizeof(int64_t), stream, allocate);
      break;
    case cudf::type_id::FLOAT32:
      owned->data = copy_to_host(column.data<float>(), rows * sizeof(float), stream, allocate);
      break;
    case cudf::type_id::FLOAT64:
      owned->data = copy_to_host(column.data<double>(), rows * sizeof(double), stream, allocate);
      break;
    case cudf::type_id::BOOL8: {
      auto mask   = cudf::bools_to_mask(column, stream).first;
      owned->data = copy_to_host(mask->data(), mask_bytes, stream, allocate);
      break;
    }
    default: throw internal_exception("Unexpected type in host Arrow output");
  }

  const bool strings = column.type().id() == cudf::type_id::STRING;
  owned->buffers =
    strings
      ? std::array<const void*, 3>{owned->validity.get(), owned->offsets.get(), owned->data.get()}
      : std::array<const void*, 3>{owned->validity.get(), owned->data.get(), nullptr};
  auto result        = owned_arrow_array(new ArrowArray{});
  result->length     = column.size();
  result->null_count = column.null_count();
  result->n_buffers  = strings ? 3 : 2;
  result->buffers    = owned->buffers.data();
  result->release    = [](ArrowArray* array) {
    delete static_cast<host_column*>(array->private_data);
    *array = {};
  };
  result->private_data = owned.release();
  return result;
}

struct host_batch {
  std::vector<owned_arrow_array> arrays;
  std::vector<ArrowArray*> children;
  // The struct itself has no nulls. Each child supplies its own validity bitmap.
  std::array<const void*, 1> buffers{};
};

}  // namespace

owned_arrow_array export_host_arrow(const cudf::table_view& table,
                                    ::cuda::stream_ref stream,
                                    const host_buffer_allocator& allocate)
{
  auto batch = std::make_unique<host_batch>();
  batch->arrays.reserve(table.num_columns());
  batch->children.reserve(table.num_columns());
  for (auto column : table) {
    batch->arrays.push_back(export_column(column, stream, allocate));
    batch->children.push_back(batch->arrays.back().get());
  }
  auto result        = owned_arrow_array(new ArrowArray{});
  result->length     = table.num_rows();
  result->n_buffers  = batch->buffers.size();
  result->buffers    = batch->buffers.data();
  result->n_children = table.num_columns();
  result->children   = batch->children.data();
  result->release    = [](ArrowArray* array) {
    delete static_cast<host_batch*>(array->private_data);
    *array = {};
  };
  result->private_data = batch.release();
  return result;
}

}  // namespace sirius::output
