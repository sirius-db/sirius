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

#include "data/data_batch_utils.hpp"

#include "compression/simpatico_compressed_representation.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/column_metadata.hpp>

#include <cstdint>
#include <vector>

namespace sirius {

namespace {

/// Row count of the first column in @p columns, or `std::nullopt` when there are no columns.
std::optional<std::size_t> first_column_rows(
  std::vector<cucascade::memory::column_metadata> const& columns)
{
  if (columns.empty()) { return std::nullopt; }
  return static_cast<std::size_t>(columns.front().num_rows);
}

/// Bytes that widening every 32-bit STRING offset in @p column and below it to 64 bits adds.
std::size_t offset_widening_bytes(cudf::column_view const& column)
{
  if (column.type().id() == cudf::type_id::STRING) {
    if (column.num_children() == 0) { return 0; }
    auto const offsets = column.child(cudf::strings_column_view::offsets_column_index);
    return offsets.type().id() == cudf::type_id::INT32
             ? static_cast<std::size_t>(offsets.size()) *
                 (sizeof(std::int64_t) - sizeof(std::int32_t))
             : 0;
  }
  std::size_t bytes = 0;
  for (auto child = column.child_begin(); child != column.child_end(); ++child) {
    bytes = memory::saturating_add(bytes, offset_widening_bytes(*child));
  }
  return bytes;
}

/// As above, for a column of a host or disk table.
std::size_t offset_widening_bytes(cucascade::memory::column_metadata const& column)
{
  auto const is = [](cucascade::memory::column_metadata const& candidate, cudf::type_id type) {
    return candidate.type_id == static_cast<std::int32_t>(type);
  };
  if (is(column, cudf::type_id::STRING)) {
    if (column.children.empty()) { return 0; }
    auto const& offsets = column.children[cudf::strings_column_view::offsets_column_index];
    return is(offsets, cudf::type_id::INT32) ? static_cast<std::size_t>(offsets.num_rows) *
                                                 (sizeof(std::int64_t) - sizeof(std::int32_t))
                                             : 0;
  }
  std::size_t bytes = 0;
  for (auto const& child : column.children) {
    bytes = memory::saturating_add(bytes, offset_widening_bytes(child));
  }
  return bytes;
}

}  // namespace

std::optional<std::size_t> representation_num_rows(cucascade::idata_representation const& data)
{
  if (auto const* gpu = dynamic_cast<cucascade::gpu_table_representation const*>(&data)) {
    auto const view = gpu->get_table_view();
    if (view.num_columns() == 0) { return std::nullopt; }
    return static_cast<std::size_t>(view.num_rows());
  }
  if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&data)) {
    auto const& table = host->get_host_table();
    if (!table) { return std::nullopt; }
    return first_column_rows(table->columns);
  }
  if (auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(&data)) {
    return first_column_rows(disk->get_disk_table().columns);
  }
  if (auto const* compressed = dynamic_cast<simpatico_compressed_representation const*>(&data)) {
    return static_cast<std::size_t>(compressed->num_rows());
  }
  return std::nullopt;
}

batch_rows_and_bytes get_batch_rows_and_bytes(cucascade::data_batch const& batch)
{
  auto const read_only = batch.to_read_only();
  auto const* data     = read_only.get_data();
  if (data == nullptr) { return {}; }
  return {.rows  = representation_num_rows(*data),
          .bytes = data->get_uncompressed_data_size_in_bytes()};
}

std::size_t landed_size_in_bytes(cucascade::idata_representation const& data)
{
  auto bytes       = data.get_uncompressed_data_size_in_bytes();
  auto const widen = [&](auto const& columns) {
    for (auto const& column : columns) {
      bytes = memory::saturating_add(bytes, offset_widening_bytes(column));
    }
  };
  if (auto const* gpu = dynamic_cast<cucascade::gpu_table_representation const*>(&data)) {
    widen(gpu->get_table_view());
  } else if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&data)) {
    if (auto const& table = host->get_host_table()) { widen(table->columns); }
  } else if (auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(&data)) {
    widen(disk->get_disk_table().columns);
  }
  return bytes;
}

}  // namespace sirius
