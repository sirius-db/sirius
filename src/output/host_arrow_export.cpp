// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "output/host_arrow_export.hpp"

#include "sirius/exception.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstdlib>
#include <new>
#include <vector>

namespace sirius::output {
namespace {

using host_buffer = std::unique_ptr<void, decltype(&std::free)>;

host_buffer copy_to_host(const void* source,
                         std::size_t bytes,
                         ::cuda::stream_ref stream,
                         const host_buffer_allocator& allocate)
{
  host_buffer buffer(allocate ? allocate(bytes) : std::malloc(bytes), std::free);
  if (!buffer) throw std::bad_alloc{};
  CUDF_CUDA_TRY(cudaMemcpyAsync(buffer.get(), source, bytes, cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return buffer;
}

struct host_column {
  host_buffer validity{nullptr, std::free};
  host_buffer data{nullptr, std::free};
  std::array<const void*, 2> buffers{};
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

  owned->buffers     = {owned->validity.get(), owned->data.get()};
  auto result        = owned_arrow_array(new ArrowArray{});
  result->length     = column.size();
  result->null_count = column.null_count();
  result->n_buffers  = owned->buffers.size();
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
