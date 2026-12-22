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

#include "op/scan/lake/lake_scan_request.hpp"

#include "op/scan/lake/lake_scan_limits.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace sirius::op::scan::lake {

namespace {

[[noreturn]] void refuse(reason why, char const* what)
{
  throw lake_scan_error(why, phase::construction, what);
}

void bound(std::size_t value, std::size_t limit, char const* what)
{
  if (value > limit) refuse(reason::lake_structural_limit, what);
}

void text(std::string const& value, bool required, char const* what)
{
  if ((required && value.empty()) || value.find('\0') != std::string::npos)
    refuse(reason::lake_invalid_field, what);
}

template <typename E>
void known(E value, E last, char const* what)
{
  if (static_cast<std::uint8_t>(value) > static_cast<std::uint8_t>(last))
    refuse(reason::lake_invalid_field, what);
}

/// Every tag of the type and of its children names an enumerator. Says nothing about whether
/// the type is read.
void known_type(sirius::logical_type const& type)
{
  for (auto const* node = &type;; node = &node->array_child()) {
    known(node->id(), sirius::type_id::DECIMAL, "unknown column type");
    if (!node->has_child()) return;
  }
}

void version_bound(std::optional<object_version> const& version)
{
  if (version) bound(version->value.size(), lake_limits::max_name_bytes, "version value too long");
}

void version_fields(std::optional<object_version> const& version)
{
  if (!version) return;
  known(version->kind, version_kind::object_version_id, "unknown version kind");
  text(version->value, true, "version value is empty or holds a NUL");
}

/// Sorted, with adjacent ranges merged. Throws lake_invalid_range.
std::vector<byte_range> normalized(std::vector<byte_range> const& ranges, std::uint64_t size)
{
  if (ranges.empty()) refuse(reason::lake_invalid_range, "range list is empty");
  auto sorted = ranges;
  std::sort(sorted.begin(), sorted.end(), [](byte_range const& a, byte_range const& b) {
    return a.start < b.start;
  });
  std::vector<byte_range> merged;
  merged.reserve(sorted.size());
  std::uint64_t previous_end = 0;
  for (auto const& range : sorted) {
    if (range.length == 0) refuse(reason::lake_invalid_range, "range has no bytes");
    if (range.length > std::numeric_limits<std::uint64_t>::max() - range.start)
      refuse(reason::lake_invalid_range, "range end overflows");
    auto const end = range.start + range.length;
    if (end > size) refuse(reason::lake_invalid_range, "range ends beyond the declared size");
    if (!merged.empty() && range.start < previous_end)
      refuse(reason::lake_invalid_range, "ranges overlap");
    if (!merged.empty() && range.start == previous_end) {
      merged.back().length += range.length;
    } else {
      merged.push_back(range);
    }
    previous_end = end;
  }
  merged.shrink_to_fit();
  return merged;
}

/// Adds sizes; a sum beyond 64 bits is a structural refusal.
struct counting_sink {
  std::uint64_t total = 0;
  void add(std::uint64_t n)
  {
    if (n > std::numeric_limits<std::uint64_t>::max() - total)
      refuse(reason::lake_structural_limit, "declaration size overflows");
    total += n;
  }
  void u8(std::uint8_t) { add(1); }
  void u32(std::uint32_t) { add(4); }
  void u64(std::uint64_t) { add(8); }
  void bytes(std::string_view value)
  {
    add(4);
    add(value.size());
  }
};

struct saturating_sink {
  std::uint64_t total = 0;
  void add(std::uint64_t n) noexcept
  {
    if (n > std::numeric_limits<std::uint64_t>::max() - total) {
      total = std::numeric_limits<std::uint64_t>::max();
    } else {
      total += n;
    }
  }
};

struct byte_sink {
  std::vector<std::byte> out;
  void raw(void const* data, std::size_t n)
  {
    auto const* first = static_cast<std::byte const*>(data);
    out.insert(out.end(), first, first + n);
  }
  void u8(std::uint8_t v) { raw(&v, 1); }
  void u32(std::uint32_t v)
  {
    std::uint8_t b[4];
    for (int i = 0; i < 4; ++i)
      b[i] = static_cast<std::uint8_t>(v >> (8 * i));
    raw(b, 4);
  }
  void u64(std::uint64_t v)
  {
    std::uint8_t b[8];
    for (int i = 0; i < 8; ++i)
      b[i] = static_cast<std::uint8_t>(v >> (8 * i));
    raw(b, 8);
  }
  void bytes(std::string_view value)
  {
    u32(static_cast<std::uint32_t>(value.size()));
    raw(value.data(), value.size());
  }
};

constexpr std::uint8_t identity_format = 1;

template <typename Sink>
void put_type(Sink& sink, sirius::logical_type const& type)
{
  for (auto const* node = &type;; node = &node->array_child()) {
    sink.u8(static_cast<std::uint8_t>(node->id()));
    sink.u8(node->decimal_precision());
    sink.u8(node->decimal_scale());
    sink.u32(node->array_size());
    sink.u8(node->has_child() ? 1 : 0);
    if (!node->has_child()) return;
  }
}

/// The storage a retained type keeps outside its own object: each child node, with an upper
/// bound for the block that owns it.
std::uint64_t child_bytes(sirius::logical_type const& type) noexcept
{
  constexpr std::uint64_t owner_bytes = 4 * sizeof(void*);
  std::uint64_t bytes                 = 0;
  for (auto const* node = &type; node->has_child(); node = &node->array_child())
    bytes += sizeof(sirius::logical_type) + owner_bytes;
  return bytes;
}

/// A string's buffer with its terminator. A short string keeps it inside its own object and is
/// charged for it twice.
std::uint64_t text_bytes(std::string const& text) noexcept { return text.capacity() + 1; }

/// What a request keeps is charged by capacity, the vectors' unused elements included.
template <typename Sink>
void add_retained_bytes(Sink& retained,
                        header const& head,
                        std::vector<column> const& columns,
                        std::vector<delete_file> const& deletes,
                        std::vector<data_file> const& files,
                        std::uint64_t identity_bytes)
{
  retained.add(sizeof(request));
  retained.add(text_bytes(head.selector));
  retained.add(text_bytes(head.label));
  retained.add(columns.capacity() * sizeof(lake::column));
  for (auto const& column : columns) {
    retained.add(text_bytes(column.name));
    retained.add(child_bytes(column.type));
  }
  retained.add(deletes.capacity() * sizeof(delete_file));
  for (auto const& file : deletes) {
    retained.add(text_bytes(file.location));
    if (file.version) retained.add(text_bytes(file.version->value));
  }
  retained.add(files.capacity() * sizeof(data_file));
  for (auto const& file : files) {
    retained.add(text_bytes(file.location));
    retained.add(text_bytes(file.delete_key));
    if (file.version) retained.add(text_bytes(file.version->value));
    if (file.ranges) retained.add(file.ranges->capacity() * sizeof(byte_range));
    retained.add(file.deletes.capacity() * sizeof(std::uint32_t));
  }
  retained.add(identity_bytes);
}

template <typename Sink>
void put_version(Sink& sink, std::optional<object_version> const& version)
{
  sink.u8(version ? 1 : 0);
  if (!version) return;
  sink.u8(static_cast<std::uint8_t>(version->kind));
  sink.bytes(version->value);
}

template <typename Sink>
void put_delete(Sink& sink, delete_file const& file)
{
  sink.u8(static_cast<std::uint8_t>(file.kind));
  sink.bytes(file.location);
  sink.u64(file.size);
  put_version(sink, file.version);
}

/// `references` holds the file's delete indices as they are to be written.
template <typename Sink>
void put_file(Sink& sink, data_file const& file, std::span<std::uint32_t const> references)
{
  sink.bytes(file.location);
  sink.u64(file.size);
  put_version(sink, file.version);
  sink.u8(file.ranges ? 1 : 0);
  if (file.ranges) {
    sink.u32(static_cast<std::uint32_t>(file.ranges->size()));
    for (auto const& range : *file.ranges) {
      sink.u64(range.start);
      sink.u64(range.length);
    }
  }
  auto const key = effective_delete_key(file);
  sink.u8(key == file.location ? 0 : 1);
  if (key != file.location) sink.bytes(key);
  sink.u8(static_cast<std::uint8_t>(file.visibility));
  sink.u32(static_cast<std::uint32_t>(references.size()));
  for (auto const index : references)
    sink.u32(index);
}

template <typename Sink>
void put_prefix(Sink& sink, header const& head, std::span<column const> columns)
{
  sink.u8(identity_format);
  sink.u32(head.version);
  sink.u8(static_cast<std::uint8_t>(head.profile));
  sink.u32(head.profile_version);
  sink.u8(static_cast<std::uint8_t>(head.format));
  sink.bytes(head.selector);
  sink.u32(static_cast<std::uint32_t>(columns.size()));
  for (auto const& column : columns) {
    sink.bytes(column.name);
    put_type(sink, column.type);
    sink.u8(column.nullable ? 1 : 0);
    sink.u32(static_cast<std::uint32_t>(column.field_id));
    sink.u8(static_cast<std::uint8_t>(column.missing));
  }
}

}  // namespace

std::string_view effective_delete_key(data_file const& file) noexcept
{
  return file.delete_key.empty() ? std::string_view{file.location}
                                 : std::string_view{file.delete_key};
}

std::vector<std::byte> canonical_identity(request const& request)
{
  auto const deletes = request.delete_files();
  auto const files   = request.files();
  // The delete table is written once, sorted by location; a file refers to it by rank. Files
  // are written sorted by location. Locations are unique in a built request.
  std::vector<std::uint32_t> delete_order(deletes.size());
  std::iota(delete_order.begin(), delete_order.end(), std::uint32_t{0});
  std::sort(delete_order.begin(), delete_order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return deletes[a].location < deletes[b].location;
  });
  std::vector<std::uint32_t> rank(deletes.size());
  for (std::uint32_t position = 0; position < delete_order.size(); ++position)
    rank[delete_order[position]] = position;
  std::vector<std::uint32_t> file_order(files.size());
  std::iota(file_order.begin(), file_order.end(), std::uint32_t{0});
  std::sort(file_order.begin(), file_order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return files[a].location < files[b].location;
  });

  byte_sink sink;
  sink.out.reserve(request.identity_bytes());
  put_prefix(sink, request.header(), request.columns());
  sink.u32(static_cast<std::uint32_t>(deletes.size()));
  for (auto const index : delete_order)
    put_delete(sink, deletes[index]);
  sink.u32(static_cast<std::uint32_t>(files.size()));
  std::vector<std::uint32_t> references;
  for (auto const index : file_order) {
    auto const& file = files[index];
    references.clear();
    for (auto const reference : file.deletes)
      references.push_back(rank[reference]);
    std::sort(references.begin(), references.end());
    put_file(sink, file, references);
  }
  return std::move(sink.out);
}

std::shared_ptr<request const> copy_request(request const& source)
{
  auto head    = source._header;
  auto columns = source._columns;
  auto files   = source._files;
  auto deletes = source._deletes;
  saturating_sink retained;
  add_retained_bytes(retained, head, columns, deletes, files, source._identity_bytes);
  return std::make_shared<request const>(request(std::move(head),
                                                 std::move(columns),
                                                 std::move(files),
                                                 std::move(deletes),
                                                 source._identity_bytes,
                                                 retained.total));
}

void request_builder::set_header(lake::header&& header)
{
  bound(header.selector.size(), lake_limits::max_name_bytes, "selector too long");
  bound(header.label.size(), lake_limits::max_label_bytes, "label too long");
  text(header.selector, false, "selector holds a NUL");
  text(header.label, false, "label holds a NUL");
  known(header.profile, profile::iceberg, "unknown profile");
  known(header.format, file_format::parquet, "unknown file format");
  // Copied, as every accepted argument is: a moved buffer would stay reachable through any
  // reference its caller still holds, and a built request must not change.
  auto copy = header;
  _header   = std::move(copy);
}

void request_builder::add_column(column&& column)
{
  bound(_columns.size() + 1, lake_limits::max_columns, "too many columns");
  bound(column.name.size(), lake_limits::max_name_bytes, "column name too long");
  text(column.name, true, "column name is empty or holds a NUL");
  known(column.missing, missing_policy::null_if_absent, "unknown missing policy");
  known_type(column.type);
  _columns.push_back(column);
}

std::uint32_t request_builder::add_delete_file(delete_file&& file)
{
  bound(_deletes.size() + 1, lake_limits::max_delete_files, "too many delete files");
  bound(file.location.size(), lake_limits::max_location_bytes, "delete location too long");
  version_bound(file.version);
  text(file.location, true, "delete location is empty or holds a NUL");
  if (file.size == 0) refuse(reason::lake_invalid_field, "delete file size is zero");
  known(file.kind, delete_kind::deletion_vector, "unknown delete kind");
  version_fields(file.version);
  _deletes.push_back(file);
  return static_cast<std::uint32_t>(_deletes.size() - 1);
}

void request_builder::add_file(data_file&& file)
{
  bound(_files.size() + 1, lake_limits::max_files, "too many files");
  bound(file.location.size(), lake_limits::max_location_bytes, "location too long");
  bound(file.delete_key.size(), lake_limits::max_location_bytes, "delete key too long");
  version_bound(file.version);
  if (file.ranges) bound(file.ranges->size(), lake_limits::max_ranges_per_file, "too many ranges");
  bound(file.deletes.size(), lake_limits::max_references_per_file, "too many delete references");
  text(file.location, true, "location is empty or holds a NUL");
  text(file.delete_key, false, "delete key holds a NUL");
  if (file.size == 0) refuse(reason::lake_invalid_field, "file size is zero");
  known(file.visibility, visibility::listed, "unknown visibility");
  version_fields(file.version);
  data_file copy;
  copy.location   = file.location;
  copy.size       = file.size;
  copy.version    = file.version;
  copy.row_count  = file.row_count;
  copy.delete_key = file.delete_key;
  copy.visibility = file.visibility;
  copy.deletes    = file.deletes;
  if (file.ranges) copy.ranges = normalized(*file.ranges, file.size);
  _files.push_back(std::move(copy));
}

request request_builder::build() &&
{
  auto const iceberg = _header.profile == profile::iceberg;

  if (_columns.empty()) refuse(reason::lake_invalid_schema, "no column");
  std::unordered_set<std::string_view> names;
  std::unordered_set<std::int32_t> ids;
  for (auto const& column : _columns) {
    if (!names.insert(column.name).second)
      refuse(reason::lake_invalid_schema, "column name is repeated");
    if (iceberg) {
      if (column.field_id <= 0 || !ids.insert(column.field_id).second)
        refuse(reason::lake_invalid_schema, "field id is missing, not positive or repeated");
    } else if (column.field_id != 0) {
      refuse(reason::lake_invalid_schema, "field id on a profile that has none");
    }
    if (column.missing == missing_policy::null_if_absent && !column.nullable)
      refuse(reason::lake_invalid_schema, "null_if_absent on a column that is not nullable");
  }

  std::unordered_set<std::string_view> delete_locations;
  for (auto const& file : _deletes)
    if (!delete_locations.insert(file.location).second)
      refuse(reason::lake_duplicate_file, "delete file location is repeated");

  std::unordered_set<std::string_view> locations;
  std::unordered_set<std::string_view> keys;
  std::vector<bool> referenced(_deletes.size(), false);
  std::vector<std::uint32_t> seen;
  for (auto const& file : _files) {
    if (!locations.insert(file.location).second)
      refuse(reason::lake_duplicate_file, "data file location is repeated");
    if (!keys.insert(effective_delete_key(file)).second)
      refuse(reason::lake_duplicate_file, "delete key is repeated");
    seen.assign(file.deletes.begin(), file.deletes.end());
    std::sort(seen.begin(), seen.end());
    if (std::adjacent_find(seen.begin(), seen.end()) != seen.end())
      refuse(reason::lake_invalid_reference, "a delete file is referenced twice by one file");
    for (auto const index : file.deletes) {
      if (index >= _deletes.size())
        refuse(reason::lake_invalid_reference, "delete reference outside the list");
      referenced[index] = true;
    }
    if (iceberg) {
      if (file.visibility == visibility::not_declared)
        refuse(reason::lake_invalid_visibility, "file without a declared delete state");
      if (file.visibility == visibility::listed && file.deletes.empty())
        refuse(reason::lake_invalid_visibility, "listed without a delete reference");
      if (file.visibility == visibility::proved_empty && !file.deletes.empty())
        refuse(reason::lake_invalid_visibility, "proved empty with a delete reference");
    } else if (file.visibility != visibility::not_declared || !file.deletes.empty()) {
      refuse(reason::lake_invalid_visibility, "delete state on a profile that has none");
    }
  }
  if (!iceberg && !_deletes.empty())
    refuse(reason::lake_invalid_visibility, "delete file on a profile that has none");
  if (std::find(referenced.begin(), referenced.end(), false) != referenced.end())
    refuse(reason::lake_invalid_reference, "a delete file no data file references");

  // The identity's size does not depend on its order, so it is summed without sorting.
  counting_sink identity;
  put_prefix(identity, _header, _columns);
  identity.u32(0);
  for (auto const& file : _deletes)
    put_delete(identity, file);
  identity.u32(0);
  for (auto const& file : _files)
    put_file(identity, file, file.deletes);

  counting_sink retained;
  add_retained_bytes(retained, _header, _columns, _deletes, _files, identity.total);

  return request(std::move(_header),
                 std::move(_columns),
                 std::move(_files),
                 std::move(_deletes),
                 identity.total,
                 retained.total);
}

}  // namespace sirius::op::scan::lake
