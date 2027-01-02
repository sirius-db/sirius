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

#include "op/dynamic_filter/complete_build_inventory.hpp"

#include "compression/simpatico_compressed_representation.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"

#include <rmm/aligned.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sirius::op {

//===--------------------------------------------------------------------===//
// complete_build_inventory
//===--------------------------------------------------------------------===//
std::optional<complete_build_inventory> complete_build_inventory::try_create(
  std::vector<batch_entry> batches) noexcept
{
  if (batches.empty()) { return std::nullopt; }
  std::ranges::sort(batches, {}, &batch_entry::batch_id);
  std::size_t total_rows = 0;
  std::optional<std::uint64_t> previous;
  for (auto const& batch : batches) {
    if (previous == batch.batch_id || !std::in_range<std::size_t>(batch.rows) ||
        batch.rows > std::numeric_limits<std::size_t>::max() - total_rows) {
      return std::nullopt;
    }
    for (auto const& col : batch.columns) {
      if (col.null_count.has_value() && *col.null_count > batch.rows) { return std::nullopt; }
    }
    total_rows += static_cast<std::size_t>(batch.rows);
    previous = batch.batch_id;
  }
  return complete_build_inventory{std::move(batches), total_rows};
}

complete_build_inventory::complete_build_inventory(std::vector<batch_entry> batches,
                                                   std::size_t total_rows) noexcept
  : _batches(std::move(batches)), _total_rows(total_rows)
{
}

std::optional<std::size_t> complete_build_inventory::index_of(std::uint64_t batch_id) const noexcept
{
  auto const found = std::ranges::lower_bound(_batches, batch_id, {}, &batch_entry::batch_id);
  if (found == _batches.end() || found->batch_id != batch_id) { return std::nullopt; }
  return static_cast<std::size_t>(found - _batches.begin());
}

complete_build_inventory::batch_entry const* complete_build_inventory::find(
  std::uint64_t batch_id) const noexcept
{
  auto const idx = index_of(batch_id);
  return idx ? &_batches[*idx] : nullptr;
}

std::optional<cudf::data_type> complete_build_inventory::consistent_type_at(
  std::size_t ordinal) const noexcept
{
  if (_batches.empty()) { return std::nullopt; }
  auto const* first = _batches.front().column_at(ordinal);
  if (first == nullptr) { return std::nullopt; }
  auto const expected = first->type;
  for (std::size_t idx = 1; idx < _batches.size(); ++idx) {
    auto const* col = _batches[idx].column_at(ordinal);
    if (col == nullptr || col->type != expected) { return std::nullopt; }
  }
  return expected;
}

std::optional<std::uint64_t> complete_build_inventory::total_null_count_at(
  std::size_t ordinal) const noexcept
{
  if (_batches.empty()) { return std::nullopt; }
  std::uint64_t total = 0;
  for (auto const& batch : _batches) {
    auto const* col = batch.column_at(ordinal);
    if (col == nullptr || !col->null_count.has_value()) { return std::nullopt; }
    total += *col->null_count;
  }
  return total;
}

namespace {

//===--------------------------------------------------------------------===//
// build_arrival_ledger
//===--------------------------------------------------------------------===//

/**
 * @brief Holds a temporary nonblocking read lock on a plain GPU-tier @c cucascade::data_batch.
 */
struct gpu_table_read {
  cucascade::read_only_data_batch source;  ///< Temporary read lock keeping the representation valid
  cucascade::gpu_table_representation const* gpu{nullptr};  ///< Non-null plain GPU table view
};

using gpu_table_lock_result = std::variant<gpu_table_read, build_input_decline_reason>;

/**
 * @brief Nonblockingly locks @p batch and verifies that it holds a plain GPU table.
 *
 * @param[in] batch Arriving @c cucascade::data_batch to inspect
 * @return @c gpu_table_read on success, or the @c build_input_decline_reason classifying why
 *         @p batch could not be read as a plain GPU table
 */
[[nodiscard]] gpu_table_lock_result try_lock_gpu_table(cucascade::data_batch const& batch) noexcept
{
  try {
    auto source = batch.try_to_read_only();
    if (!source) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
    auto const* data = source->get_data();
    if (data == nullptr) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
    if (sirius::is_simpatico_compressed_representation(data)) {
      return build_input_decline_reason::COMPRESSED_ARRIVAL;
    }
    auto const* gpu = dynamic_cast<cucascade::gpu_table_representation const*>(data);
    if (gpu == nullptr || source->get_current_tier() != cucascade::memory::Tier::GPU) {
      return build_input_decline_reason::UNREADABLE_ARRIVAL;
    }
    return gpu_table_read{std::move(*source), gpu};
  } catch (std::exception const&) {
    return build_input_decline_reason::UNREADABLE_ARRIVAL;
  }
}

/**
 * @brief Reports whether @p batch is immediately proven to hold a readable zero-row plain GPU
 *        table.
 *
 * @param[in] batch Late @c cucascade::data_batch arriving after @c build_arrival_ledger::certify
 * @return @c true iff @p batch locks nonblockingly as a plain GPU table with zero rows, @c false
 *         otherwise
 */
[[nodiscard]] bool holds_zero_row_gpu_table(cucascade::data_batch const& batch) noexcept
{
  try {
    auto locked      = try_lock_gpu_table(batch);
    auto const* read = std::get_if<gpu_table_read>(&locked);
    return read != nullptr && read->gpu->get_table_view().num_rows() == 0;
  } catch (...) {
    return false;
  }
}

using inspect_outcome =
  std::variant<complete_build_inventory::batch_entry, build_input_decline_reason>;

/**
 * @brief Nonblockingly inspects @p batch and extracts owned metadata without launching GPU work.
 *
 * Acquires and releases temporary read ownership via @c try_lock_gpu_table before returning.
 *
 * @param[in] batch Arriving @c cucascade::data_batch to inspect
 * @return Owned @c complete_build_inventory::batch_entry on success, or the classifying
 *         @c build_input_decline_reason on failure
 */
[[nodiscard]] inspect_outcome inspect_arrival(cucascade::data_batch const& batch) noexcept
{
  try {
    auto locked = try_lock_gpu_table(batch);
    if (auto const* reason = std::get_if<build_input_decline_reason>(&locked)) { return *reason; }
    auto const& read    = std::get<gpu_table_read>(locked);
    auto const table    = read.gpu->get_table_view();
    auto const num_rows = table.num_rows();
    auto const num_cols = table.num_columns();
    if (num_rows < 0 || num_cols < 0) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }

    auto const rows = static_cast<std::uint64_t>(num_rows);
    std::vector<complete_build_inventory::column_fact> columns;
    columns.reserve(static_cast<std::size_t>(num_cols));
    for (cudf::size_type i = 0; i < num_cols; ++i) {
      auto const col = table.column(i);
      if (col.size() != num_rows) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
      auto const raw_nulls = col.null_count();
      std::optional<std::uint64_t> nulls;
      if (col.type().id() == cudf::type_id::EMPTY) {
        // cuDF EMPTY columns carry no null bitmask while reporting every row as null.
        if (raw_nulls != num_rows) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
        nulls = rows;
      } else if (!col.nullable()) {
        if (raw_nulls != 0) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
        nulls = 0;
      } else if (raw_nulls == cudf::size_type{-1}) {
        nulls = std::nullopt;
      } else if (raw_nulls >= 0) {
        auto const count = static_cast<std::uint64_t>(raw_nulls);
        if (count > rows) { return build_input_decline_reason::UNREADABLE_ARRIVAL; }
        nulls = count;
      } else {
        return build_input_decline_reason::UNREADABLE_ARRIVAL;
      }
      columns.push_back({col.type(), nulls});
    }
    return complete_build_inventory::batch_entry{batch.get_batch_id(), rows, std::move(columns)};
  } catch (std::exception const&) {
    return build_input_decline_reason::UNREADABLE_ARRIVAL;
  }
}

}  // namespace

void build_arrival_ledger::record(cucascade::data_batch& batch)
{
  std::scoped_lock lock(_mutex);
  if (_status == status::CERTIFIED) {
    // A late batch proven immediately to be a readable zero-row GPU table cannot add keys.
    if (holds_zero_row_gpu_table(batch)) { return; }
    throw std::logic_error(
      "[build_arrival_ledger::record] a FULL build input received a batch after its source "
      "pipeline finished");
  }
  if (_status != status::RECORDING) { return; }
  auto inspected = inspect_arrival(batch);
  if (auto const* reason = std::get_if<build_input_decline_reason>(&inspected)) {
    close_with(*reason);
    return;
  }
  try {
    _entries.push_back(std::move(std::get<complete_build_inventory::batch_entry>(inspected)));
  } catch (std::exception const&) {
    close_with(build_input_decline_reason::UNREADABLE_ARRIVAL);
  }
}

build_input_certification build_arrival_ledger::certify(certification facts) noexcept
{
  std::scoped_lock lock(_mutex);
  if (_status == status::CLOSED) {
    return build_input_certification::declined(
      _decline_reason.value_or(build_input_decline_reason::INCOMPLETE_INVENTORY));
  }
  if (_status == status::CERTIFIED) { return build_input_certification::already_certified(); }
  if (_entries.size() != facts.repository_batches) {
    close_with(build_input_decline_reason::INCOMPLETE_INVENTORY);
    return build_input_certification::declined(build_input_decline_reason::INCOMPLETE_INVENTORY);
  }
  auto inventory = complete_build_inventory::try_create(std::move(_entries));
  if (inventory) {
    _status = status::CERTIFIED;
    std::vector<complete_build_inventory::batch_entry>{}.swap(_entries);
    return build_input_certification::certified(std::move(*inventory));
  }
  close_with(build_input_decline_reason::INCOMPLETE_INVENTORY);
  return build_input_certification::declined(build_input_decline_reason::INCOMPLETE_INVENTORY);
}

void build_arrival_ledger::abandon() noexcept
{
  std::scoped_lock lock(_mutex);
  close_with(build_input_decline_reason::INCOMPLETE_INVENTORY);
}

void build_arrival_ledger::close_with(build_input_decline_reason reason) noexcept
{
  if (!_decline_reason) { _decline_reason = reason; }
  _status = status::CLOSED;
  std::vector<complete_build_inventory::batch_entry>{}.swap(_entries);
}

//===--------------------------------------------------------------------===//
// accumulated_bloom_geometry
//===--------------------------------------------------------------------===//
std::optional<detail::accumulated_bloom_geometry> detail::accumulated_bloom_geometry::try_create(
  std::size_t total_rows, std::size_t active_keys, std::uint64_t cap) noexcept
{
  auto constexpr alignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
  auto constexpr maximum   = std::numeric_limits<std::size_t>::max();
  if (active_keys == 0) { return std::nullopt; }
  auto const blocks = bloom_blocks_for(total_rows);
  if (blocks > maximum / bloom_bytes_per_block) { return std::nullopt; }
  auto const raw_bytes = blocks * bloom_bytes_per_block;
  if (raw_bytes > maximum - (alignment - 1)) { return std::nullopt; }
  auto const aligned_bytes = rmm::align_up(raw_bytes, alignment);
  if (active_keys > maximum / aligned_bytes) { return std::nullopt; }
  auto const arrays_bytes = aligned_bytes * active_keys;
  if (arrays_bytes > cap) { return std::nullopt; }
  auto const chunk_bytes =
    std::min(rmm::align_up(std::clamp(raw_bytes / 8,
                                      accumulated_bloom_geometry::k_min_transfer_chunk_bytes,
                                      accumulated_bloom_geometry::k_max_transfer_chunk_bytes),
                           alignment),
             aligned_bytes);
  return accumulated_bloom_geometry{blocks, raw_bytes, arrays_bytes, chunk_bytes};
}

}  // namespace sirius::op
