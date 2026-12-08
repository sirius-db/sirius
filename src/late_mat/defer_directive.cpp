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

#include "late_mat/defer_directive.hpp"

#include "helper/numeric_narrowing.hpp"

#include <algorithm>
#include <atomic>

namespace sirius::late_mat {

namespace {
std::atomic<std::uint64_t>& install_counter() noexcept
{
  static std::atomic<std::uint64_t> installed{0};
  return installed;
}

std::atomic<std::uint64_t> decode_reported_batches{0};
std::atomic<std::uint64_t> composed_batches{0};
}  // namespace

std::uint64_t deferrals_installed() noexcept
{
  return install_counter().load(std::memory_order_relaxed);
}

void note_deferral_installed() noexcept
{
  install_counter().fetch_add(1, std::memory_order_relaxed);
}

survivor_batch_counts survivor_batches() noexcept
{
  return {.decode_reported = decode_reported_batches.load(std::memory_order_relaxed),
          .composed        = composed_batches.load(std::memory_order_relaxed)};
}

void note_survivor_batch(bool composed) noexcept
{
  decode_reported_batches.fetch_add(1, std::memory_order_relaxed);
  if (composed) { composed_batches.fetch_add(1, std::memory_order_relaxed); }
}

bool deferred_scan_output::defers(std::size_t position) const noexcept
{
  return std::find(output_positions.begin(), output_positions.end(), position) !=
         output_positions.end();
}

bool port_materialize_directive::carries_substitutions(
  std::vector<cudf::data_type> const& schema) const
{
  if (empty() || schema.size() != expected_schema.size()) { return false; }
  auto const substituted = [&](std::vector<std::size_t> const& positions) {
    return std::all_of(positions.begin(), positions.end(), [&](std::size_t position) {
      return position < schema.size() && schema[position] == expected_schema[position];
    });
  };
  return substituted(output_positions) &&
         std::all_of(riders.begin(), riders.end(), [&](rider_bundle const& rider) {
           return substituted(rider.output_positions);
         });
}

bool port_materialize_directive::matches(std::vector<cudf::data_type> const& schema) const
{
  if (!carries_substitutions(schema)) { return false; }
  // A dictionary carrier is a hint: a batch may bring a carried column as its STRING values.
  return std::equal(
    schema.begin(),
    schema.end(),
    expected_schema.begin(),
    [](auto const& actual, auto const& want) {
      return actual == want || sirius::can_restore_to(actual, want) ||
             (want.id() == cudf::type_id::DICTIONARY32 && actual.id() == cudf::type_id::STRING);
    });
}

bool port_materialize_directive::valid() const
{
  if (empty()) { return false; }
  if (output_positions.size() != origins.size()) { return false; }
  if (output_positions.size() != restored_types.size()) { return false; }
  if (std::find(output_positions.begin(), output_positions.end(), rowid_at) ==
      output_positions.end()) {
    return false;
  }

  // Every position any bundle claims, so no two bundles can restore the same
  // column — the second write would silently win, with values from the wrong
  // pinned table.
  std::vector<std::size_t> claimed;
  claimed.reserve(output_positions.size());

  for (std::size_t i = 0; i < output_positions.size(); ++i) {
    auto const pos = output_positions[i];
    if (pos >= expected_schema.size()) { return false; }
    // Ascending and distinct, so a position cannot be restored twice.
    if (i > 0 && pos <= output_positions[i - 1]) { return false; }
    // The schema has to carry what the scan side substituted, or the two halves
    // disagree about what is riding where.
    auto const want = (pos == rowid_at) ? rowid_type : kPlaceholderType;
    if (expected_schema[pos].id() != want) { return false; }
    if (!origins[i].has_origin()) { return false; }
    claimed.push_back(pos);
  }

  for (auto const& rider : riders) {
    if (rider.output_positions.empty()) { return false; }
    if (rider.output_positions.size() != rider.origins.size()) { return false; }
    if (rider.output_positions.size() != rider.restored_types.size()) { return false; }
    if (std::find(rider.output_positions.begin(), rider.output_positions.end(), rider.rowid_at) ==
        rider.output_positions.end()) {
      return false;
    }
    for (std::size_t i = 0; i < rider.output_positions.size(); ++i) {
      auto const pos = rider.output_positions[i];
      if (pos >= expected_schema.size()) { return false; }
      if (i > 0 && pos <= rider.output_positions[i - 1]) { return false; }
      if (std::find(claimed.begin(), claimed.end(), pos) != claimed.end()) { return false; }
      auto const want = (pos == rider.rowid_at) ? rider.rowid_type : kPlaceholderType;
      if (expected_schema[pos].id() != want) { return false; }
      if (!rider.origins[i].has_origin()) { return false; }
      claimed.push_back(pos);
    }
  }
  return true;
}

bool defer_pair::valid() const
{
  // The halves speak different coordinate systems by design, so what has to
  // agree is the SIZE of the bundle, not the positions themselves.
  return !scan.empty() && port.valid() &&
         scan.output_positions.size() == port.output_positions.size();
}

defer_pair make_defer_pair(std::vector<cudf::data_type> const& scan_schema,
                           std::vector<std::size_t> const& scan_positions,
                           std::vector<cudf::data_type> const& port_schema,
                           std::vector<std::size_t> const& port_positions,
                           std::vector<column_origin> const& origins,
                           cudf::type_id rowid_type)
{
  defer_pair pair;
  if (rowid_type != kRowidType && rowid_type != kNarrowRowidType) { return pair; }
  pair.scan.rowid_type = rowid_type;
  pair.port.rowid_type = rowid_type;
  if (scan_positions.empty() || scan_positions.size() != origins.size() ||
      scan_positions.size() != port_positions.size()) {
    return pair;
  }

  /// One deferred column, carrying both of its coordinates. The scan side
  /// arrives ascending (the walk reports lifetimes in output order); the port
  /// side may be in any order, so it is sorted below rather than assumed.
  struct deferred_column {
    std::size_t port_position;
    cudf::data_type restored;
    column_origin origin;
  };
  std::vector<deferred_column> columns;
  columns.reserve(scan_positions.size());

  auto scan_substituted = scan_schema;
  for (std::size_t i = 0; i < scan_positions.size(); ++i) {
    auto const scan_position = scan_positions[i];
    auto const port_position = port_positions[i];
    if (scan_position >= scan_schema.size() || port_position >= port_schema.size()) { return {}; }
    if (i > 0 && scan_position <= scan_positions[i - 1]) { return {}; }
    // A pin may STORE a column narrowed, so the scan carries the narrow carrier
    // while the port is declared to hold the type the planner restores it to.
    // A deferred dictionary carrier materializes as its STRING values.
    if (port_schema[port_position] != scan_schema[scan_position] &&
        !sirius::can_restore_to(scan_schema[scan_position], port_schema[port_position]) &&
        !sirius::is_dictionary_carrier_of(scan_schema[scan_position], port_schema[port_position])) {
      return {};
    }
    // The rowid rides at the FIRST deferred scan position; the rest become
    // placeholders, which exist only to keep the arity and the positions after
    // them where they were.
    scan_substituted[scan_position] = cudf::data_type{(i == 0) ? rowid_type : kPlaceholderType};
    // The PORT's type: what the far end hands back is what its consumer was
    // planned against.
    columns.push_back(deferred_column{port_position, port_schema[port_position], origins[i]});
  }

  // Where the rowid ends up at the port is wherever THAT column travelled to —
  // not the front of the bundle, which the ride may have reordered.
  pair.port.rowid_at    = columns.front().port_position;
  auto port_substituted = port_schema;
  for (auto const& column : columns) {
    port_substituted[column.port_position] =
      cudf::data_type{(column.port_position == pair.port.rowid_at) ? rowid_type : kPlaceholderType};
  }

  std::sort(columns.begin(), columns.end(), [](auto const& lhs, auto const& rhs) {
    return lhs.port_position < rhs.port_position;
  });
  for (auto& column : columns) {
    pair.port.output_positions.push_back(column.port_position);
    pair.port.restored_types.push_back(column.restored);
    pair.port.origins.push_back(std::move(column.origin));
  }

  pair.scan.output_positions = scan_positions;
  pair.port.expected_schema  = std::move(port_substituted);
  // Built, then checked — so a caller cannot install a pair that only looks
  // right because the builder was trusted.
  if (!pair.valid()) { return {}; }
  return pair;
}

}  // namespace sirius::late_mat
