/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */

#include "op/scan/lake/lake_position_reader.hpp"

#include "op/scan/lake/lake_position_compact.hpp"
#include "op/scan/lake/lake_position_deletes.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <parquet_types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>

namespace sirius::op::scan::lake::position_reader {
namespace {
namespace sm = scan_manager;
namespace pq = duckdb_parquet;
using compact::cursor;
using compact::record;

[[noreturn]] void fail(reason why, char const* what)
{
  throw lake_scan_error(why, phase::preparation, what);
}

[[noreturn]] void wrong_schema()
{
  fail(reason::lake_position_file_schema, "invalid position delete fields");
}

buffer storage(sm::charged_block const& block)
{
  return {reinterpret_cast<std::uint8_t*>(block.data()), block.size()};
}

bool matches(record const& element, bool path)
{
  if (!element.has(1) || element.number(1) != (path ? pq::Type::BYTE_ARRAY : pq::Type::INT64))
    return false;
  if (element.has(6) &&
      element.number(6) != (path ? pq::ConvertedType::UTF8 : pq::ConvertedType::INT_64))
    return false;
  if (!element.has(10)) return !path || element.has(6);
  auto const logical = element.child(10);
  if (logical.size() != 1) return false;
  if (path) return logical.has(1) && logical.child(1).size() == 0;
  if (!logical.has(10)) return false;
  auto const integer = logical.child(10);
  return integer.get(1, compact::byte).octet() == 64 && integer.boolean(2);
}

void check_schema(cursor schema, footer& result, workspace& work)
{
  constexpr std::int32_t path_id = 2147483546, position_id = 2147483545;
  auto const count = schema.count(compact::structure);
  if (!count) corrupt();
  record const root(schema);
  if (root.has(1) || !root.has(4) || !root.has(5)) corrupt();
  auto const children = root.natural(5);
  auto const pool     = work.scratch(count * sizeof(std::int32_t));
  auto* ids           = reinterpret_cast<std::int32_t*>(pool.data());
  auto* end           = ids;
  auto const fields   = schema;
  std::uint32_t top = 0, pending = 0;
  for (std::uint32_t i = 1; i < count; ++i) {
    record const element(schema);
    auto const name = element.get(4, compact::binary).text();
    auto const id   = element.has(9) ? element.number(9) : 0;
    if (id > 0) std::construct_at(end++, id);
    auto const nested = element.has(5) ? element.natural(5) : 0;
    if (pending) {
      --pending;
    } else {
      ++top;
      if (id <= 0) wrong_schema();
      if (id == path_id || id == position_id) {
        auto const repetition = element.number(3);
        if (name.empty() || nested ||
            (repetition != pq::FieldRepetitionType::REQUIRED &&
             repetition != pq::FieldRepetitionType::OPTIONAL) ||
            !matches(element, id == path_id))
          wrong_schema();
        (id == path_id ? result.path : result.position) = {
          name, result.leaves, repetition == pq::FieldRepetitionType::OPTIONAL};
      }
    }
    if (pending > count - i - 1 || nested > count - i - 1 - pending) corrupt();
    pending += nested;
    if (element.has(1) == (nested != 0)) corrupt();
    if (!nested) ++result.leaves;
  }
  if (pending || top != children) corrupt();
  std::sort(ids, end);
  if (std::adjacent_find(ids, end) != end || result.path.name.empty() ||
      result.position.name.empty() || result.path.name == result.position.name)
    wrong_schema();

  // Check each selected spelling against *all* original root children, including ones
  // preceding the selected id. A nested name is not an alias for a root field.
  auto names       = fields;
  unsigned matches = 0;
  for (std::uint32_t i = 1; i < count; ++i) {
    record const element(names);
    if (pending) {
      --pending;
    } else {
      auto const name = element.get(4, compact::binary).text();
      if (name == result.path.name || name == result.position.name) ++matches;
    }
    if (element.has(5)) pending += element.natural(5);
  }
  if (matches != 2) wrong_schema();
}

column_chunk chunk(
  record const& column, field const& selected, int type, std::uint32_t rows, std::uint64_t end)
{
  if (column.has(8) || column.has(9) ||
      (column.has(1) && !column.get(1, compact::binary).text().empty()))
    unsupported_encoding();
  auto const meta = column.child(3);
  auto names      = meta.get(3, compact::list);
  if (meta.number(1) != type || names.count(compact::binary) != 1 || names.text() != selected.name)
    wrong_schema();
  if (meta.extent(5) != rows || !meta.get(2, compact::list).count(compact::i32)) corrupt();
  auto const data    = meta.extent(9);
  auto const start   = meta.has(11) ? meta.extent(11) : data;
  auto const encoded = meta.extent(7);
  auto const plain   = meta.extent(6);
  if (start < 4 || start > end || encoded > end - start || data < start || data > start + encoded ||
      (rows && (data >= start + encoded || plain == 0)))
    corrupt();
  return {start, data, encoded, plain, meta.number(4), selected.optional};
}
}  // namespace

workspace::workspace(preparation_environment const& environment,
                     preparation_options const& options,
                     std::size_t files)
  : _environment(environment),
    _observer(options.observer.get()),
    _stop(options.stop),
    _limit(options.limits.host_work_bytes),
    _quantum(0)
{
  if (!environment.provider || !environment.host_space)
    fail(reason::lake_internal, "no host space for the position reader");
  _quantum = environment.provider->allocation_granularity(*environment.host_space);
  if (!_quantum) fail(reason::lake_internal, "invalid host allocation granularity");
  if (!files) return;
  if (files > _limit / sizeof(slot))
    fail(reason::lake_position_budget, "the sidecar directory exceeds the host work limit");
  _catalog = acquire(files * sizeof(slot), false);
  _slots   = {reinterpret_cast<slot*>(_catalog.data()), files};
  std::uninitialized_value_construct_n(_slots.data(), files);
  _unused = storage(_catalog).subspan(_slots.size_bytes());
}

void workspace::observe() const noexcept
{
  if (!_observer) return;
  _observer->live_work_bytes.store(_live, std::memory_order_relaxed);
  auto& peak = _observer->peak_work_bytes;
  auto prior = peak.load(std::memory_order_relaxed);
  while (prior < _live && !peak.compare_exchange_weak(prior, _live)) {}
}

workspace::~workspace()
{
  std::destroy_n(_slots.data(), _slots.size());
  _catalog.release();
  _scratch.release();
  _expanded.release();
  _live = 0;
  observe();
}

sm::charged_block workspace::acquire(std::size_t size, bool decoding)
{
  auto const units = 1 + (size - 1) / _quantum;
  if (units > (_limit - _live) / _quantum)
    fail(decoding ? reason::lake_reservation_denied : reason::lake_position_budget,
         "the position reader exceeds the host work limit");
  auto const charge = units * _quantum;
  sm::preparation_ledger ledger(*_environment.provider);
  sm::scan_envelope envelope;
  envelope.qualified = true;
  envelope.units.push_back({{charge}, 0});
  auto const grant = ledger.admit(std::span(&envelope, 1), *_environment.host_space);
  if (!grant.deferred || grant.c_obtained != charge)
    fail(reason::lake_reservation_denied, "no host reservation for the position reader");
  auto permit = ledger.try_acquire_unit({0, 0}, 0);
  if (!permit) fail(reason::lake_internal, "no position reader permit");
  // A multi-block workspace uses the whole grant for one pinned extent, not pool neighbours.
  auto block = ledger.allocator(permit).allocate_workspace(charge);
  if (reinterpret_cast<std::uintptr_t>(block.data()) % alignof(std::max_align_t))
    fail(reason::lake_internal, "misaligned position reader backing");
  _live += ledger.charged_bytes(permit);
  observe();
  return block;
}

buffer workspace::resize(sm::charged_block& block, std::size_t size, bool decoding)
{
  if (block.size() < size) {
    _live -= block.size();
    block.release();
    observe();
    block = acquire(size, decoding);
  }
  return storage(block).first(size);
}

buffer workspace::scratch(std::size_t size) { return resize(_scratch, size, false); }
buffer workspace::expanded(std::size_t size) { return resize(_expanded, size, true); }

void workspace::read(cucascade::io::datasource& source,
                     std::size_t offset,
                     buffer destination,
                     std::atomic<std::uint64_t>* attempts)
{
  try {
    // Use the exact buffered read, not the cache or a block-aligned async read:
    // a trailer probe must not fetch any of the still unadmitted footer body.
    auto const io = source.io_ctx();
    while (!destination.empty()) {
      if (_stop.stop_requested()) fail(reason::lake_cancelled, "position reader stopped");
      auto const n = std::min<std::size_t>(destination.size(), 1U << 20);
      if (attempts) attempts->fetch_add(1, std::memory_order_relaxed);
      if (io->host_read_io(source.get_io_object(), offset, n, destination.data()) != n)
        fail(reason::lake_io, "a read of a sidecar was short");
      offset += n;
      destination = destination.subspan(n);
    }
  } catch (lake_scan_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (cucascade::io::object_changed_error const&) {
    fail(reason::lake_object_changed, "a sidecar changed while it was read");
  } catch (cucascade::io::credential_error const&) {
    fail(reason::lake_credentials, "the store refused the credentials of a sidecar");
  } catch (std::exception const&) {
    fail(reason::lake_io, "a read of a sidecar failed");
  }
}

void workspace::read_payload(cucascade::io::datasource& source, std::size_t offset, buffer data)
{
  read(source, offset, data, _observer ? &_observer->payload_reads : nullptr);
}

footer& workspace::read_footer(cucascade::io::datasource& source, std::uint64_t limit)
{
  std::array<std::uint8_t, 4> head;
  std::array<std::uint8_t, 8> tail;
  auto const size = source.size();
  if (size < 12) fail(reason::lake_position_file_format, "a sidecar is not Parquet");
  read(source, 0, head, nullptr);
  read(source, size - 8, tail, nullptr);
  if (std::memcmp(head.data(), "PAR1", 4) || std::memcmp(tail.data() + 4, "PAR1", 4))
    fail(reason::lake_position_file_format, "a sidecar is not Parquet");
  std::uint32_t length = 0;
  for (unsigned i = 0; i < 4; ++i)
    length |= std::uint32_t{tail[i]} << (8 * i);
  if (!length || length > size - 12) corrupt();
  if (length > limit) fail(reason::lake_position_budget, "the sidecar footer is too large");
  if (_used == _slots.size()) fail(reason::lake_internal, "unexpected sidecar");
  auto& entry = _slots[_used++];
  // Pack small bodies into the already charged block without moving earlier views.
  if (_unused.size() < length) {
    entry.backing = acquire(length, false);
    _unused       = storage(entry.backing);
  }
  auto const body = _unused.first(length);
  _unused         = _unused.subspan(length);
  auto& result    = entry.view;
  result.body_end = size - 8 - length;
  read(source, result.body_end, body, _observer ? &_observer->footer_reads : nullptr);
  cursor input{body};
  record const file(input);
  if (file.has(8) || file.has(9)) unsupported_encoding();
  if (!input.input.empty() || !file.natural(1)) corrupt();
  check_schema(file.get(2, compact::list), result, *this);
  result.rows      = file.extent(3);
  auto groups      = file.get(4, compact::list);
  result.remaining = groups.count(compact::structure);
  result.groups    = groups.input;
  return result;
}

row_group footer::next()
{
  if (!remaining) corrupt();
  cursor source{groups};
  record const group(source);
  groups = source.input;
  --remaining;
  auto const count = group.extent(3);
  if (count >= std::numeric_limits<std::int32_t>::max()) corrupt();
  row_group result{};
  result.rows  = static_cast<std::uint32_t>(count);
  auto columns = group.get(1, compact::list);
  if (columns.count(compact::structure) != leaves) corrupt();
  for (std::uint32_t i = 0; i < leaves; ++i) {
    record const column(columns);
    if (i == path.leaf)
      result.path = chunk(column, path, pq::Type::BYTE_ARRAY, result.rows, body_end);
    if (i == position.leaf)
      result.position = chunk(column, position, pq::Type::INT64, result.rows, body_end);
  }
  if (result.path.start < result.position.start + result.position.encoded &&
      result.position.start < result.path.start + result.path.encoded)
    corrupt();
  return result;
}
}  // namespace sirius::op::scan::lake::position_reader
