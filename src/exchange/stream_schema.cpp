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

#include "exchange/stream_schema.hpp"

#include "exchange/wire.hpp"
#include "helper/logical_type.hpp"
#include "sirius/exception.hpp"

#include <cudf/table/table_view.hpp>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <string>

namespace sirius::exchange {
namespace {

cudf::data_type carrier(cucascade::memory::column_metadata const& column)
{
  auto const id = static_cast<cudf::type_id>(column.type_id);
  return column.scale ? cudf::data_type{id, column.scale} : cudf::data_type{id};
}

std::size_t describe_type(std::string& data, cudf::data_type type)
{
  auto const tag   = wire_type_tag(type.id());
  auto const scale = type.scale();
  data.append(reinterpret_cast<char const*>(&tag), sizeof(tag));
  data.append(reinterpret_cast<char const*>(&scale), sizeof(scale));
  using id = cudf::type_id;
  switch (type.id()) {
    case id::STRING: return 16;  // Offsets can widen between batches.
    case id::DECIMAL32:
    case id::DECIMAL64:
    case id::DECIMAL128: return 14;
    default: return 8;
  }
}

}  // namespace

stream_schema describe_stream(worker_t world,
                              std::span<cudf::data_type const> columns,
                              std::span<logical_type const> logical,
                              std::span<std::optional<cudf::data_type> const> alternatives,
                              std::optional<worker_t> target,
                              bool ordered)
{
  static_assert(std::endian::native == std::endian::little);
  if (!world || (target && *target >= world) || columns.empty() ||
      (!logical.empty() && logical.size() != columns.size()) ||
      (!alternatives.empty() && alternatives.size() != columns.size())) {
    throw invalid_input_exception("exchange: invalid static stream declaration");
  }
  // Length-prefixed SQL names include DECIMAL precision and scale. Sirius logical_type
  // carries no NOT NULL constraint. Batch masks and actual null counts are not schema.
  std::string data{"SXC2"};
  data.push_back(ordered);
  auto const receiver = target.value_or(UINT32_MAX);
  data.append(reinterpret_cast<char const*>(&receiver), sizeof(receiver));
  std::size_t max_header = 24;
  for (std::size_t i = 0; i < columns.size(); ++i) {
    auto const name = logical.empty() ? std::string{} : logical[i].to_string();
    if (name.size() > UINT8_MAX) { throw invalid_input_exception("exchange: type name too long"); }
    data.push_back(static_cast<char>(name.size()));
    data += name;
    data.push_back(2);  // Unknown nullability, as in the compact header.
    auto size      = describe_type(data, columns[i]);
    bool const alt = !alternatives.empty() && alternatives[i].has_value();
    data.push_back(alt);
    if (alt) { size = std::max(size, describe_type(data, *alternatives[i])); }
    max_header += size;
  }
  auto const digest = XXH3_128bits(data.data(), data.size());
  XXH128_canonical_t canonical;
  XXH128_canonicalFromHash(&canonical, digest);
  stream_binding binding{target ? 1u : world, {}};
  std::memcpy(binding.schema.data(), canonical.digest, binding.schema.size());
  return {binding,
          target,
          {columns.begin(), columns.end()},
          {alternatives.begin(), alternatives.end()},
          max_header,
          ordered};
}

bool stream_schema::accepts(std::size_t index, cudf::data_type type) const
{
  return columns[index] == type || (!alternatives.empty() && alternatives[index] == type);
}

bool stream_schema::accepts(batch_header const& header) const
{
  if (columns.size() != header.columns.size()) { return false; }
  for (std::size_t i = 0; i < columns.size(); ++i) {
    auto const& c = header.columns[i];
    if (!accepts(i, carrier(c))) { return false; }
  }
  return true;
}

namespace {
void check(bool ok, stream_id stream)
{
  if (!ok) { throw invalid_input_exception("exchange: binding mismatch on stream {}", stream); }
}
}  // namespace

void stream_schemas::declare(stream_id stream, worker_t self, stream_schema schema)
{
  check(has_plan(schema.binding), stream);
  std::lock_guard lock{_mutex};
  auto [it, added] = _entries.try_emplace(stream);
  auto& e          = it->second;
  check(added || e.binding == schema.binding, stream);
  check(!e.received || !schema.target || self == *schema.target, stream);
  check(!e.positioned || schema.ordered, stream);
  if (e.declared) { return; }
  if (!e.first.empty()) {
    check(e.first.size() == schema.columns.size(), stream);
    for (std::size_t i = 0; i < e.first.size(); ++i) {
      check(schema.accepts(i, e.first[i]) && (!e.second[i] || schema.accepts(i, *e.second[i])),
            stream);
    }
    _early_columns -= e.first.size();
    decltype(e.first){}.swap(e.first);
    decltype(e.second){}.swap(e.second);
  }
  e.binding = schema.binding;
  e.declared.emplace(std::move(schema));
}

stream_binding stream_schemas::outgoing(
  stream_id stream, worker_t to, worker_t world, batch_header const* header, bool positioned)
{
  std::lock_guard lock{_mutex};
  auto const it = _entries.find(stream);
  // Low-level transport users have no SQL plan. Reserve the zero digest for
  // that API. It cannot satisfy a planned declaration, even for an empty EOS.
  if (it == _entries.end() || !it->second.declared) { return {world, {}}; }
  auto const& schema = *it->second.declared;
  check((!positioned || schema.ordered) && (!schema.target || *schema.target == to) &&
          (!header || schema.accepts(*header)),
        stream);
  return schema.binding;
}

void stream_schemas::check_local(stream_id stream, cudf::table_view const& table)
{
  std::lock_guard lock{_mutex};
  auto const it = _entries.find(stream);
  check(it != _entries.end() && it->second.declared.has_value(), stream);
  auto const& schema = *it->second.declared;
  check(schema.columns.size() == static_cast<std::size_t>(table.num_columns()), stream);
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    check(schema.accepts(i, table.column(i).type()), stream);
  }
}

void stream_schemas::completed(stream_id stream, worker_t from)
{
  std::lock_guard lock{_mutex};
  auto const it = _entries.find(stream);
  if (it == _entries.end() || !has_plan(it->second.binding)) { return; }
  auto& done = it->second.completed;
  if (from >= done.size()) { done.resize(std::size_t{from} + 1); }
  done[from] = true;
}

void stream_schemas::observe(stream_id stream,
                             worker_t from,
                             worker_t self,
                             stream_binding binding,
                             batch_header const* header,
                             bool positioned)
{
  std::lock_guard lock{_mutex};
  // Limit state from streams arriving before the plan. Do not allocate from
  // the numeric stream id or a remote column count before decoding the header.
  if (_entries.size() >= (1u << 20) && !_entries.contains(stream)) {
    throw invalid_input_exception("exchange: too many pending stream bindings");
  }
  auto [it, added] = _entries.try_emplace(stream);
  auto& e          = it->second;
  if (added) { e.binding = binding; }
  check(e.binding == binding, stream);
  if (from < e.completed.size() && e.completed[from]) {
    throw invalid_input_exception(
      "exchange: worker {} sent a notification after end of stream {}", from, stream);
  }
  e.received = true;
  if (e.declared) {
    auto const& schema = *e.declared;
    check((!positioned || schema.ordered) && (!schema.target || self == *schema.target) &&
            (!header || schema.accepts(*header)),
          stream);
    return;
  }
  // A continuation can precede both the header and the local plan. An ordered
  // gather may still use send order when its input supplies no positions.
  e.positioned |= positioned;
  if (!header || !has_plan(binding)) { return; }
  auto const n = header->columns.size();
  if (e.first.empty()) {
    if (n > (1u << 20) - _early_columns) {
      throw invalid_input_exception("exchange: too many columns before stream declaration");
    }
    e.first.reserve(n);
    e.second.resize(n);
    for (auto const& column : header->columns) {
      e.first.push_back(carrier(column));
    }
    _early_columns += n;
    return;
  }
  check(e.first.size() == n, stream);
  for (std::size_t i = 0; i < n; ++i) {
    auto const type = carrier(header->columns[i]);
    if (e.first[i] == type) { continue; }
    check(!e.second[i] || *e.second[i] == type, stream);
    e.second[i] = type;
  }
}

void stream_schemas::retire(distributed_query_id first, distributed_query_id last)
{
  std::lock_guard lock{_mutex};
  _retired.emplace_back(first, last);
}

void stream_schemas::reap(std::function<bool(stream_id)> const& discard)
{
  std::vector<stream_id> candidates;
  {
    std::lock_guard lock{_mutex};
    for (auto [first, last] : _retired) {
      auto it = _entries.lower_bound(make_stream_id(first, 0));
      while (it != _entries.end() && query_of(it->first) <= last) {
        candidates.push_back(it++->first);
      }
    }
    _retired.clear();
  }
  // Retirement keeps already attached receivers live. Never call back into
  // the registry while holding the schema or send-queue mutex.
  for (auto id : candidates) {
    if (discard && !discard(id)) { continue; }
    std::lock_guard lock{_mutex};
    if (auto node = _entries.extract(id)) { _early_columns -= node.mapped().first.size(); }
  }
}
}  // namespace sirius::exchange
