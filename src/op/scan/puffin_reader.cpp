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

#include "op/scan/puffin_reader.hpp"

#include "io/path_utils.hpp"
#include "op/scan/iceberg_delete_set.hpp"
#include "op/scan/puffin_io.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_errors.hpp>
#include <log/logging.hpp>

// Vendored by DuckDB core and already on this target's include path; duckdb_static bundles its
// objects, so reading the Puffin footer costs no new dependency.
#include "yyjson.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

// The readers below memcpy into the target type, so a big-endian host would decode garbage.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "puffin_reader decodes little-endian fields by direct memcpy");

namespace sirius::op::scan {

namespace {

class local_puffin_source final : public puffin_byte_source {
 public:
  explicit local_puffin_source(std::string_view path)
    : file_(std::string(path), std::ios::binary), path_(path)
  {
    if (file_) {
      file_.seekg(0, std::ios::end);
      size_ = static_cast<std::streamoff>(file_.tellg());
      file_.seekg(0);
    }
  }
  bool seek(std::streamoff offset) override
  {
    file_.clear();
    file_.seekg(offset);
    if (file_.bad()) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    "[puffin] Cannot seek local file: " + path_);
    }
    return static_cast<bool>(file_);
  }
  bool read(std::span<std::byte> destination) override
  {
    file_.read(reinterpret_cast<char*>(destination.data()),
               static_cast<std::streamsize>(destination.size()));
    if (file_.bad()) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    "[puffin] Cannot read local file: " + path_);
    }
    return static_cast<bool>(file_);
  }
  [[nodiscard]] std::streamoff size() const override { return size_; }
  explicit operator bool() const noexcept { return static_cast<bool>(file_); }

 private:
  std::ifstream file_;
  std::string path_;
  std::streamoff size_{-1};
};

class datasource_puffin_source final : public puffin_byte_source {
 public:
  explicit datasource_puffin_source(std::unique_ptr<cucascade::io::datasource> source)
    : source_(std::move(source))
  {
  }
  bool seek(std::streamoff offset) override
  {
    if (offset < 0 || static_cast<std::uint64_t>(offset) > source_->size()) return false;
    offset_ = offset;
    return true;
  }
  bool read(std::span<std::byte> destination) override
  {
    return read_at_offset(destination.size(), [&] {
      return source_->host_read(static_cast<std::size_t>(offset_),
                                destination.size(),
                                reinterpret_cast<std::uint8_t*>(destination.data()));
    });
  }
  bool readv(std::span<std::span<std::byte> const> destinations) override
  {
    if (destinations.size() == 1) return read(destinations.front());
    std::size_t total = 0;
    for (auto destination : destinations)
      total += destination.size();
    return read_at_offset(total, [&] {
      // Submit all destination blocks in one datasource call.
      std::vector<cucascade::io::slice> slices;
      slices.reserve(destinations.size());
      auto offset = static_cast<std::size_t>(offset_);
      for (auto destination : destinations) {
        if (destination.empty()) continue;
        slices.emplace_back(
          offset, destination.size(), reinterpret_cast<std::uint8_t*>(destination.data()));
        offset += destination.size();
      }
      return slices.empty() ? std::size_t{0} : source_->host_read_ranges_async(slices).get();
    });
  }
  [[nodiscard]] std::streamoff size() const override
  {
    return static_cast<std::streamoff>(source_->size());
  }

 private:
  // Bounds-check @p bytes at the cursor, run @p io and advance past a complete read.
  template <typename Io>
  bool read_at_offset(std::size_t bytes, Io&& io)
  {
    auto const size = source_->size();
    if (offset_ < 0 || static_cast<std::uint64_t>(offset_) > size ||
        bytes > size - static_cast<std::uint64_t>(offset_))
      return false;
    std::size_t read;
    try {
      read = io();
    } catch (transparent::classified_execution_error const&) {
      throw;
    } catch (duckdb::InterruptException const&) {
      throw;
    } catch (cucascade::io::object_changed_error const&) {
      // Preserve the typed version failure until the charged scan wrapper,
      // which records it and classifies the terminal outcome.
      throw;
    } catch (std::bad_alloc const&) {
      throw;
    } catch (std::system_error const& error) {
      if (error.code() == std::errc::operation_canceled) throw;
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    } catch (std::exception const& error) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    }
    if (read != bytes) return false;
    offset_ += static_cast<std::streamoff>(read);
    return true;
  }
  std::unique_ptr<cucascade::io::datasource> source_;
  std::streamoff offset_ = 0;
};

uint32_t read_u32_le(const uint8_t* p)
{
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

int64_t read_i64_le(const uint8_t* p)
{
  int64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

int32_t read_i32_le(const uint8_t* p)
{
  int32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

uint32_t read_u32_be(const uint8_t* p)
{
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

// CRC-32, same polynomial as DuckDB's iceberg extension.
uint32_t crc32_table[256];
std::once_flag crc32_init_flag;

void init_crc32_table()
{
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int j = 0; j < 8; ++j) {
      c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    crc32_table[i] = c;
  }
}

// Blob bytes as the reader holds them: one buffer on the eager path, charged blocks that need
// not be adjacent on the deferred one.
using byte_blocks = block_span<uint8_t const>;

/// Bytes [offset, offset + size) as one range: in place when a single block holds them, else
/// copied into @p scratch, which must have room for them.
uint8_t const* contiguous(byte_blocks bytes, size_t offset, size_t size, std::span<uint8_t> scratch)
{
  auto const first = bytes.run(offset);
  if (first.size() >= size) return first.data();
  for (size_t copied = 0; copied < size;) {
    auto const part = bytes.run(offset + copied);
    auto const n    = std::min(part.size(), size - copied);
    std::memcpy(scratch.data() + copied, part.data(), n);
    copied += n;
  }
  return scratch.data();
}

uint32_t compute_crc32(byte_blocks bytes, size_t offset, size_t length)
{
  std::call_once(crc32_init_flag, init_crc32_table);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t done = 0; done < length;) {
    auto run = bytes.run(offset + done);
    run      = run.first(std::min(run.size(), length - done));
    for (auto byte : run) {
      crc = crc32_table[(crc ^ byte) & 0xFF] ^ (crc >> 8);
    }
    done += run.size();
  }
  return crc ^ 0xFFFFFFFFu;
}

/// CRoaring's `roaring_bitmap_portable_deserialize_size`, which needs one buffer, restated over
/// blocks: the serialized size of the bitmap at @p start, or 0 when @p len bytes do not hold one.
size_t portable_roaring_size(byte_blocks bytes, size_t start, size_t len)
{
  auto u16 = [&](size_t at) {
    return static_cast<uint16_t>(bytes[start + at] | (bytes[start + at + 1] << 8));
  };
  auto u32    = [&](size_t at) { return uint32_t(u16(at)) | (uint32_t(u16(at + 2)) << 16); };
  size_t size = 4;
  if (size > len) return 0;
  auto const cookie = u32(0);
  bool const runs   = (cookie & 0xffff) == 12347;
  if (!runs && cookie != 12346) return 0;
  uint32_t containers = (cookie >> 16) + 1;
  if (!runs) {
    size += 4;
    if (size > len) return 0;
    containers = u32(4);
    if (containers > 65536) return 0;
  }
  auto const run_bits = size;
  if (runs) size += (containers + 7) / 8;
  if (size > len) return 0;
  auto const headers = size;
  size += static_cast<size_t>(containers) * 4;
  if (size > len) return 0;
  if (!runs || containers >= 4) size += static_cast<size_t>(containers) * 4;
  if (size > len) return 0;
  for (uint32_t i = 0; i < containers; ++i) {
    if (runs && (bytes[start + run_bits + i / 8] & (1u << (i % 8)))) {
      size += 2;
      if (size > len) return 0;
      size += static_cast<size_t>(u16(size - 2)) * 4;
    } else {
      auto const cardinality = uint32_t(u16(headers + i * 4 + 2)) + 1;
      size += cardinality > 4096 ? 8192 : static_cast<size_t>(cardinality) * 2;
    }
    if (size > len) return 0;
  }
  return size;
}

class deletion_vector_expansion_limit : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Walk one 32-bit portable-Roaring bitmap, validating its containers before
/// materializing values through @p emit. Both eager and charged readers use this
/// walker so they share the same format and corruption checks.
template <typename Emit>
size_t walk_roaring32(byte_blocks bytes, size_t start, size_t len, size_t max_out, Emit&& emit)
{
  auto const consumed = portable_roaring_size(bytes, start, len);
  if (!consumed)
    throw std::runtime_error("roaring: no valid portable-Roaring bitmap in the remaining " +
                             std::to_string(len) +
                             " bytes; the deletion vector is truncated or corrupt");
  auto fail = [](char const* reason) {
    throw std::runtime_error(std::string("roaring: inconsistent bitmap in the deletion vector: ") +
                             reason);
  };
  auto u16 = [](uint8_t const* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
  };
  auto u16_at = [&](size_t at) { return static_cast<uint16_t>(bytes[at] | (bytes[at + 1] << 8)); };
  auto const end = start + consumed;
  auto p         = start;
  // The run bitmap and the headers are read in place by offset. Everything taken as a range
  // is at most one container body, so a body that straddles two blocks fits here.
  std::array<uint8_t, 8192> scratch;
  auto skip = [&](size_t size) {
    if (size > end - p) fail("container exceeds bitmap bounds");
    auto const at = p;
    p += size;
    return at;
  };
  auto take           = [&](size_t size) { return contiguous(bytes, skip(size), size, scratch); };
  auto cookie         = read_u32_le(take(4));
  bool runs           = (cookie & 0xffff) == 12347;
  uint32_t containers = runs ? (cookie >> 16) + 1 : read_u32_le(take(4));
  auto const run_bits = runs ? skip((containers + 7) / 8) : 0;
  auto const headers  = skip(static_cast<size_t>(containers) * 4);
  if (!runs || containers >= 4) skip(static_cast<size_t>(containers) * 4);
  auto const payload = p;

  for (uint32_t i = 1; i < containers; ++i)
    if (u16_at(headers + i * 4) <= u16_at(headers + (i - 1) * 4))
      fail("keys not strictly increasing");

  auto walk = [&](bool materialize) {
    p            = payload;
    size_t total = 0;
    for (uint32_t i = 0; i < containers; ++i) {
      auto key         = u16_at(headers + i * 4);
      auto cardinality = uint32_t(u16_at(headers + i * 4 + 2)) + 1;
      auto append      = [&](uint32_t low) {
        if (total >= max_out) fail("decoded positions exceed the declared budget");
        emit((uint32_t(key) << 16) | low);
        ++total;
      };
      if (runs && (bytes[run_bits + i / 8] & (1u << (i % 8)))) {
        auto n = u16(take(2));
        if (!n) fail("zero run count");
        uint32_t previous_end = 0;
        for (uint32_t j = 0; j < n; ++j) {
          auto const* run = take(4);
          uint32_t first = u16(run), end = first + u16(run + 2) + 1;
          if (end > 65536) fail("run start + length too large");
          if (first < previous_end) fail("run start less than last end");
          if (first == previous_end && previous_end)
            fail("run start equal to last end, should have combined");
          previous_end = end;
          if (materialize)
            for (uint32_t v = first; v < end; ++v)
              append(v);
          else
            total += end - first;
        }
      } else if (cardinality <= 4096) {
        auto const* values = take(cardinality * 2);
        for (uint32_t j = 0; j < cardinality; ++j) {
          auto value = u16(values + j * 2);
          if (j && value <= u16(values + (j - 1) * 2))
            fail("array elements not strictly increasing");
          if (materialize) append(value);
        }
        if (!materialize) total += cardinality;
      } else {
        auto const* words = take(8192);
        uint32_t actual   = 0;
        for (uint32_t j = 0; j < 1024; ++j) {
          uint64_t word;
          std::memcpy(&word, words + j * 8, 8);
          actual += std::popcount(word);
          if (materialize)
            while (word) {
              append(j * 64 + std::countr_zero(word));
              word &= word - 1;
            }
        }
        if (actual != cardinality) fail("cardinality is incorrect");
        if (!materialize) total += actual;
      }
    }
    return total;
  };

  auto const cardinality = walk(false);
  if (cardinality > max_out)
    throw deletion_vector_expansion_limit(
      "roaring: decoded positions exceed the configured limit of " + std::to_string(max_out));
  walk(true);
  return consumed;
}

size_t deserialize_roaring32(
  byte_blocks bytes, size_t start, size_t len, std::vector<uint32_t>& out, size_t max_out)
{
  auto const base = out.size();
  if (base > max_out)
    throw std::runtime_error("roaring: decoded positions exceed the declared budget");
  auto const consumed = walk_roaring32(
    bytes, start, len, max_out - base, [&](uint32_t value) { out.push_back(value); });
  return consumed;
}

size_t decode_roaring_charged(byte_blocks bytes,
                              size_t start,
                              size_t len,
                              int64_t high,
                              block_span<int64_t> output,
                              size_t& count)
{
  auto next = output.begin() + static_cast<std::ptrdiff_t>(count);
  auto const consumed =
    walk_roaring32(bytes, start, len, output.size() - count, [&](uint32_t value) {
      *next = high | value;
      ++next;
      ++count;
    });
  return consumed;
}

using YyjsonDoc =
  std::unique_ptr<duckdb_yyjson::yyjson_doc, decltype(&duckdb_yyjson::yyjson_doc_free)>;

/// Puffin properties are a string->string map, so numbers arrive quoted.
std::string_view property_or_empty(duckdb_yyjson::yyjson_val* properties, char const* key)
{
  if (properties == nullptr) { return {}; }
  auto* val       = duckdb_yyjson::yyjson_obj_get(properties, key);
  auto const* str = duckdb_yyjson::yyjson_get_str(val);
  return str == nullptr ? std::string_view{} : std::string_view{str};
}

// Shared JSON parser; provider-specific descriptor checks are separate.
YyjsonDoc parse_footer_json(std::span<char> payload_bytes,
                            std::string const& path,
                            duckdb_yyjson::yyjson_alc* pool)
{
  auto* payload   = payload_bytes.data();
  auto const size = payload_bytes.size();
  duckdb_yyjson::yyjson_read_err parse_error{};
  YyjsonDoc doc(duckdb_yyjson::yyjson_read_opts(payload, size, 0, pool, &parse_error),
                &duckdb_yyjson::yyjson_doc_free);
  if (!doc) {
    if (pool && parse_error.code == duckdb_yyjson::YYJSON_READ_ERROR_MEMORY_ALLOCATION)
      throw sirius::scan_manager::preparation_resource_error("Puffin JSON pool exhausted", true);
    throw std::runtime_error("[puffin] Footer of " + path + " is not valid JSON");
  }

  return doc;
}

// Iceberg descriptor profile. The structural reader does not grant these checks.
template <typename Ref>
void validate_iceberg_descriptor(YyjsonDoc const& doc, Ref const& ref)
{
  auto* blobs =
    duckdb_yyjson::yyjson_obj_get(duckdb_yyjson::yyjson_doc_get_root(doc.get()), "blobs");
  if (blobs == nullptr || !duckdb_yyjson::yyjson_is_arr(blobs)) {
    throw std::runtime_error("[puffin] Footer of " + ref.puffin_path + " has no 'blobs' array");
  }

  duckdb_yyjson::yyjson_val* descriptor = nullptr;
  size_t idx                            = 0;
  size_t max                            = 0;
  duckdb_yyjson::yyjson_val* blob       = nullptr;
  yyjson_arr_foreach(blobs, idx, max, blob)
  {
    auto* offset = duckdb_yyjson::yyjson_obj_get(blob, "offset");
    if (offset != nullptr && duckdb_yyjson::yyjson_is_int(offset) &&
        duckdb_yyjson::yyjson_get_sint(offset) == ref.content_offset) {
      descriptor = blob;
      break;
    }
  }
  if (descriptor == nullptr) {
    throw std::runtime_error("[puffin] No blob at offset " + std::to_string(ref.content_offset) +
                             " in the footer of " + ref.puffin_path +
                             "; the manifest entry points into the middle of the file");
  }

  auto const required_sint = [&](char const* field) -> int64_t {
    auto* value = duckdb_yyjson::yyjson_obj_get(descriptor, field);
    if (value == nullptr || !duckdb_yyjson::yyjson_is_int(value)) {
      throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                               " has no integer '" + field + "'");
    }
    return duckdb_yyjson::yyjson_get_sint(value);
  };

  auto const require = [&ref](char const* what, std::string_view got, std::string_view want) {
    if (got != want) {
      throw std::runtime_error("[puffin] Blob at offset " + std::to_string(ref.content_offset) +
                               " in " + ref.puffin_path + " has " + what + " '" + std::string(got) +
                               "', but its manifest entry requires '" + std::string(want) + "'");
    }
  };

  auto const* type =
    duckdb_yyjson::yyjson_get_str(duckdb_yyjson::yyjson_obj_get(descriptor, "type"));
  require(
    "type", type == nullptr ? std::string_view{} : std::string_view{type}, "deletion-vector-v1");

  auto const length = required_sint("length");
  if (length != ref.content_size_in_bytes) {
    throw std::runtime_error("[puffin] Blob at offset " + std::to_string(ref.content_offset) +
                             " in " + ref.puffin_path + " is " + std::to_string(length) +
                             " bytes, but its manifest entry records " +
                             std::to_string(ref.content_size_in_bytes));
  }

  // "Snapshot ID and sequence number are not known at the time the Puffin file is created", so the
  // spec fixes both at -1. A real value means the file was not written as a deletion vector.
  for (auto const* field : {"snapshot-id", "sequence-number"}) {
    auto const value = required_sint(field);
    if (value != -1) {
      throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path + " has " + field +
                               "=" + std::to_string(value) +
                               ", but deletion-vector-v1 fixes it at -1");
    }
  }

  // Required for every blob. Puffin constrains it to a list of field ids; a deletion vector puts
  // no meaning in the contents, but a descriptor that spells it as anything other than an array of
  // integers is not a Puffin blob descriptor and should not be read as one.
  auto* fields = duckdb_yyjson::yyjson_obj_get(descriptor, "fields");
  if (fields == nullptr) {
    throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path + " has no 'fields'");
  }
  if (!duckdb_yyjson::yyjson_is_arr(fields)) {
    throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                             " spells 'fields' as something other than a JSON array");
  }
  size_t const n_fields = duckdb_yyjson::yyjson_arr_size(fields);
  for (size_t i = 0; i < n_fields; ++i) {
    if (!duckdb_yyjson::yyjson_is_int(duckdb_yyjson::yyjson_arr_get(fields, i))) {
      throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                               " has a non-integer element at 'fields'[" + std::to_string(i) + "]");
    }
  }

  // An explicit JSON null is how some writers spell "absent", so only a real codec is a problem.
  auto* codec = duckdb_yyjson::yyjson_obj_get(descriptor, "compression-codec");
  if (codec != nullptr && !duckdb_yyjson::yyjson_is_null(codec)) {
    throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                             " sets compression-codec, but deletion-vector-v1 is never compressed");
  }

  auto* properties      = duckdb_yyjson::yyjson_obj_get(descriptor, "properties");
  auto const referenced = property_or_empty(properties, "referenced-data-file");
  if (referenced.empty()) {
    throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                             " has no referenced-data-file property");
  }
  // Compare on the bare path: the manifest and the footer are free to disagree about the URI
  // scheme, and rejecting on `file://` alone would refuse tables that are entirely well formed.
  require("referenced-data-file",
          referenced.starts_with("file://") ? referenced.substr(7) : referenced,
          std::string_view(ref.referenced_data_file).starts_with("file://")
            ? std::string_view(ref.referenced_data_file).substr(7)
            : std::string_view(ref.referenced_data_file));

  auto const cardinality = property_or_empty(properties, "cardinality");
  if (cardinality.empty()) {
    throw std::runtime_error("[puffin] Blob descriptor in " + ref.puffin_path +
                             " has no cardinality property");
  }
  if (cardinality != std::to_string(ref.record_count)) {
    throw std::runtime_error("[puffin] Blob at offset " + std::to_string(ref.content_offset) +
                             " in " + ref.puffin_path + " declares cardinality " +
                             std::string(cardinality) + ", but its manifest entry records " +
                             std::to_string(ref.record_count));
  }
}

/// Bounds discovered from a Puffin footer tail and its leading footer magic.
struct puffin_footer_bounds {
  std::streamoff start;
  std::size_t payload_size;
};

bool read_puffin_bytes(puffin_byte_source& source,
                       std::span<std::byte> destination,
                       std::string_view path)
{
  try {
    return source.read(destination);
  } catch (sirius::transparent::classified_execution_error const&) {
    throw;
  } catch (cucascade::io::object_changed_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    // Allocation failures are resource failures, not reader I/O failures.
    throw;
  } catch (std::system_error const& error) {
    if (error.code() == std::errc::operation_canceled) throw;
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot read " + std::string(path) + ": " + error.what());
  } catch (std::exception const& error) {
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot read " + std::string(path) + ": " + error.what());
  }
}

puffin_footer_bounds read_footer_bounds(puffin_byte_source& f,
                                        std::streamoff file_size,
                                        std::string const& path,
                                        char const (&puffin_magic)[4],
                                        bool strict_flags = false)
{
  static constexpr std::streamoff kFooterTail = 12;
  if (file_size < kFooterTail + 8) {
    throw std::runtime_error("[puffin] File too small to hold a footer: " + path);
  }
  if (!f.seek(file_size - kFooterTail))
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot seek to footer tail of " + path);
  uint8_t tail[kFooterTail];
  if (!read_puffin_bytes(f, std::as_writable_bytes(std::span{tail}), "footer tail of " + path))
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot read footer tail of " + path);
  auto const payload_size = static_cast<int32_t>(read_u32_le(tail));
  if (payload_size < 0 || static_cast<std::streamoff>(payload_size) + kFooterTail + 4 > file_size)
    throw std::runtime_error("[puffin] Footer payload size " + std::to_string(payload_size) +
                             " does not fit in " + path);
  if ((tail[4] & 0x01u) != 0)
    throw std::runtime_error("[puffin] Footer of " + path +
                             " is compressed, so its blob descriptors cannot be checked");
  if (strict_flags && (tail[4] || tail[5] || tail[6] || tail[7]))
    throw std::runtime_error("[puffin] Unsupported footer flags in " + path);
  auto const footer_start = file_size - kFooterTail - payload_size - 4;
  if (!f.seek(footer_start))
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot seek to footer magic of " + path);
  char magic[4];
  if (!read_puffin_bytes(f, std::as_writable_bytes(std::span{magic}), "footer magic of " + path))
    throw std::runtime_error("[puffin] Missing footer magic in " + path);
  if (std::memcmp(magic, puffin_magic, 4) != 0)
    throw std::runtime_error("[puffin] Missing footer magic in " + path);
  return {footer_start, static_cast<std::size_t>(payload_size)};
}

struct parsed_puffin_footer {
  scan_manager::charged_block backing;
  std::string legacy_payload;
  YyjsonDoc document{nullptr, &duckdb_yyjson::yyjson_doc_free};
};

// Same bounded text/parser allocation for legacy Iceberg and neutral metadata.
parsed_puffin_footer read_footer_document(puffin_byte_source& source,
                                          puffin_footer_bounds bounds,
                                          std::string const& path,
                                          scan_manager::charging_allocator* allocator,
                                          bool retained = false)
{
  parsed_puffin_footer result;
  auto const size = bounds.payload_size;
  duckdb_yyjson::yyjson_alc pool;
  char* payload;
  if (allocator) {
    auto const text_bytes   = (size + 15) / 16 * 16;
    auto const parser_bytes = duckdb_yyjson::yyjson_read_max_memory_usage(size, 0);
    if (!parser_bytes || parser_bytes > std::numeric_limits<size_t>::max() - text_bytes)
      throw scan_manager::preparation_resource_error("Puffin JSON envelope overflow", true);
    result.backing = retained ? allocator->allocate_retained(text_bytes + parser_bytes)
                              : allocator->allocate(text_bytes + parser_bytes);
    payload        = reinterpret_cast<char*>(result.backing.data());
    if (!duckdb_yyjson::yyjson_alc_pool_init(&pool, payload + text_bytes, parser_bytes))
      throw scan_manager::preparation_resource_error("Puffin JSON pool initialization failed",
                                                     false);
  } else {
    result.legacy_payload.resize(size);
    payload = result.legacy_payload.data();
  }
  if (!read_puffin_bytes(
        source, std::as_writable_bytes(std::span{payload, size}), "footer payload of " + path))
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot read footer payload of " + path);
  result.document = parse_footer_json({payload, size}, path, allocator ? &pool : nullptr);
  return result;
}

template <typename Ref>
std::streamoff validate_footer_descriptor(puffin_byte_source& source,
                                          std::streamoff file_size,
                                          Ref const& ref,
                                          char const (&puffin_magic)[4],
                                          scan_manager::charging_allocator* allocator = nullptr)
{
  auto const bounds = read_footer_bounds(source, file_size, ref.puffin_path, puffin_magic);
  auto footer       = read_footer_document(source, bounds, ref.puffin_path, allocator);
  validate_iceberg_descriptor(footer.document, ref);
  return bounds.start;
}

}  // anonymous namespace

namespace {
struct decoded_positions {
  std::vector<int64_t> legacy;
  sirius::scan_manager::charged_blocks backing;
  size_t count = 0;
  // The charged positions decoded so far.
  block_span<int64_t> charged() const { return {backing.blocks(), backing.block_size(), count}; }
};
// Shared DV payload parser. The caller bounds the input span and expansion.
// Table-specific descriptor and cardinality checks belong to the reader wrapper.
decoded_positions parse_deletion_vector_blob(byte_blocks blob,
                                             std::string const& puffin_path,
                                             size_t max_positions,
                                             sirius::scan_manager::charging_allocator* allocator,
                                             bool count_only    = false,
                                             bool exact_payload = false)
{
  // deletion-vector-v1: [4B BE combined_length][4B magic][roaring_vector][4B BE CRC-32]
  auto const blob_size = blob.size();
  if (blob_size < 12) {
    throw std::runtime_error("[puffin] Blob too small (" + std::to_string(blob_size) +
                             " bytes) to be a deletion-vector-v1");
  }

  // Fixed-width fields may straddle two blocks.
  std::array<uint8_t, 8> scratch;
  auto field = [&](size_t offset, size_t size) { return contiguous(blob, offset, size, scratch); };
  size_t p   = 0;

  uint32_t combined_length = read_u32_be(field(p, 4));
  p += 4;

  static constexpr uint8_t DV_MAGIC[4] = {0xD1, 0xD3, 0x39, 0x64};
  if (std::memcmp(field(p, 4), DV_MAGIC, 4) != 0) {
    throw std::runtime_error("[puffin] Deletion vector magic mismatch in " + puffin_path);
  }

  size_t const checksummed_start = p;
  p += 4;  // skip magic

  // combined_length covers magic + roaring_vector; the CRC follows it.
  //
  // Not redundant with the `roaring_len < 8` check below: that one runs on `checksummed_len - 4`,
  // which WRAPS for lengths 0..3 and sails past it.
  size_t checksummed_len = combined_length;
  if (checksummed_len < 12) {
    throw std::runtime_error("[puffin] combined_length=" + std::to_string(combined_length) +
                             " is too short to hold a deletion vector's magic and bitmap count");
  }
  if (4 + checksummed_len + 4 > blob_size) {
    throw std::runtime_error(
      "[puffin] Blob size mismatch: combined_length=" + std::to_string(combined_length) +
      " blob_size=" + std::to_string(blob_size));
  }

  if (exact_payload && 4 + checksummed_len + 4 != blob_size)
    throw std::runtime_error("[puffin] Trailing bytes after deletion-vector-v1 payload");

  uint32_t stored_crc   = read_u32_be(field(checksummed_start + checksummed_len, 4));
  uint32_t computed_crc = compute_crc32(blob, checksummed_start, checksummed_len);
  if (stored_crc != computed_crc) {
    throw std::runtime_error("[puffin] CRC-32 mismatch in " + puffin_path +
                             ": stored=" + std::to_string(stored_crc) +
                             " computed=" + std::to_string(computed_crc));
  }

  // Parse the 64-bit Roaring vector.
  // Layout: [8B LE num_bitmaps] { [4B LE key] [32-bit Roaring bitmap] } × N
  size_t roaring_len = checksummed_len - 4;  // minus magic
  if (roaring_len < 8) { throw std::runtime_error("[puffin] Roaring vector too small"); }

  int64_t num_bitmaps = read_i64_le(field(p, 8));
  p += 8;
  roaring_len -= 8;

  // Negative would skip the loop and return an empty list, i.e. "no deleted rows". CRC-covered
  // already, so this is defence in depth.
  if (num_bitmaps < 0) {
    throw std::runtime_error("[puffin] Negative bitmap count (" + std::to_string(num_bitmaps) +
                             ") in " + puffin_path);
  }

  decoded_positions result;
  auto& positions = result.legacy;
  block_span<int64_t> output;
  if (allocator && max_positions) {
    result.backing = allocator->allocate_retained_blocks(max_positions * sizeof(int64_t));
    output         = {result.backing.blocks(), result.backing.block_size(), max_positions};
  }

  for (int64_t bm = 0; bm < num_bitmaps; ++bm) {
    if (roaring_len < 4) { throw std::runtime_error("[puffin] Truncated bitmap key"); }
    int32_t key = read_i32_le(field(p, 4));
    p += 4;
    roaring_len -= 4;

    // A negative key widens to [0x80000000, 0xffffffff] and the shift then sets bit 63, so every
    // position assembled under it is negative. positional_delete_filter binary-searches a sorted
    // list against non-negative row offsets, so those entries match nothing and their deletes are
    // silently dropped -- and the record_count check cannot see it, because the COUNT is right.
    // Puffin positions are non-negative 64-bit, so such a key is out of range by construction.
    if (key < 0) {
      throw std::runtime_error("[puffin] Bitmap key " + std::to_string(key) + " in " + puffin_path +
                               " has bit 31 set, which would encode a row position at or above "
                               "2^63; deletion-vector positions are non-negative");
    }

    int64_t high = static_cast<int64_t>(static_cast<uint32_t>(key)) << 32;

    size_t consumed;
    if (count_only) {
      consumed = walk_roaring32(
        blob, p, roaring_len, max_positions - result.count, [&](uint32_t) { ++result.count; });
    } else if (allocator) {
      consumed = decode_roaring_charged(blob, p, roaring_len, high, output, result.count);
    } else {
      std::vector<uint32_t> low_positions;
      // Shared across bitmaps, so a blob cannot beat the ceiling by splitting across keys.
      size_t const budget = max_positions - positions.size();
      consumed            = deserialize_roaring32(blob, p, roaring_len, low_positions, budget);
      for (uint32_t low : low_positions)
        positions.push_back(high | static_cast<int64_t>(low));
    }
    p += consumed;
    roaring_len -= consumed;
  }

  if (exact_payload && roaring_len != 0)
    throw std::runtime_error("[puffin] Unconsumed bytes inside deletion-vector bitmap");
  if (count_only) return result;

  if (allocator) {
    // Puffin orders the bitmaps by key and each decodes in order, so only a file that breaks
    // that order has anything to sort. Such a file pays for it: a sort over blocks costs
    // several times one over a buffer.
    auto const decoded = result.charged();
    if (!std::is_sorted(decoded.begin(), decoded.end())) std::sort(decoded.begin(), decoded.end());
  } else {
    std::sort(positions.begin(), positions.end());
    result.count = positions.size();
  }

  SIRIUS_LOG_INFO(
    "[puffin] Read deletion vector from '{}': {} deleted position(s).", puffin_path, result.count);

  return result;
}

// Drop repeated positions from sorted charged output.
void deduplicate(decoded_positions& decoded)
{
  auto const values = decoded.charged();
  decoded.count = static_cast<size_t>(std::unique(values.begin(), values.end()) - values.begin());
}

std::streamoff read_puffin_container_magic(puffin_byte_source& source, std::string const& path)
{
  static constexpr char kPuffinMagic[4] = {'P', 'F', 'A', '1'};
  char magic[4];
  if (!source.seek(0) ||
      !read_puffin_bytes(
        source, std::as_writable_bytes(std::span{magic}), "leading magic of " + path) ||
      std::memcmp(magic, kPuffinMagic, 4) != 0)
    throw std::runtime_error("[puffin] Not a Puffin file (bad leading magic): " + path);
  auto const file_size = source.size();
  if (file_size < 4 || !source.seek(file_size - 4) ||
      !read_puffin_bytes(
        source, std::as_writable_bytes(std::span{magic}), "trailing magic of " + path) ||
      std::memcmp(magic, kPuffinMagic, 4) != 0)
    throw std::runtime_error("[puffin] Not a Puffin file (bad trailing magic): " + path);
  return file_size;
}

template <typename Ref>
std::streamoff validate_puffin_container(puffin_byte_source& source,
                                         Ref const& ref,
                                         scan_manager::charging_allocator* allocator)
{
  static constexpr char kPuffinMagic[4] = {'P', 'F', 'A', '1'};
  auto const file_size                  = read_puffin_container_magic(source, ref.puffin_path);
  if (allocator && (ref.file_size_in_bytes < 0 || file_size > ref.file_size_in_bytes))
    throw scan_manager::preparation_resource_error(
      "Puffin container exceeds the lowering-time envelope", true);
  return validate_footer_descriptor(source, file_size, ref, kPuffinMagic, allocator);
}

template <typename Ref>
decoded_positions read_deletion_vector_impl(Ref const& ref,
                                            sirius::scan_manager::charging_allocator* allocator,
                                            puffin_byte_source* supplied_source = nullptr)
{
  auto const& puffin_path          = ref.puffin_path;
  auto const content_offset        = ref.content_offset;
  auto const content_size_in_bytes = ref.content_size_in_bytes;
  auto const record_count          = ref.record_count;

  if (content_offset < 0 || content_size_in_bytes <= 0) {
    throw std::runtime_error(
      "[puffin] Invalid offset/size: offset=" + std::to_string(content_offset) +
      " size=" + std::to_string(content_size_in_bytes));
  }

  // Bound the decode BEFORE opening the file, and on a constant rather than on anything the table
  // wrote. `record_count` is a required manifest field; absent, both cardinality cross-checks
  // below are vacuous and the expansion is unbounded.
  if (record_count < 0) {
    throw std::runtime_error(
      "[puffin] Manifest entry for the deletion vector at offset " +
      std::to_string(content_offset) + " in " + puffin_path +
      " carries no record_count, so neither its footer cardinality nor its decoded position count "
      "can be checked against anything, and nothing bounds how far the blob may expand");
  }
  if (record_count > kMaxDeletionVectorPositions) {
    throw std::runtime_error(
      "[puffin] Deletion vector at offset " + std::to_string(content_offset) + " in " +
      puffin_path + " declares " + std::to_string(record_count) + " deleted positions, above the " +
      std::to_string(kMaxDeletionVectorPositions) + " this reader will materialize while planning");
  }

  std::string_view local_view(puffin_path);
  if (local_view.starts_with("file://")) local_view.remove_prefix(7);
  std::unique_ptr<local_puffin_source> local_source;
  if (supplied_source == nullptr) local_source = std::make_unique<local_puffin_source>(local_view);
  auto* source = supplied_source ? supplied_source : local_source.get();
  if (source == nullptr || (supplied_source == nullptr && !*local_source)) {
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot open file: " + std::string(local_view) +
        (local_view == puffin_path ? "" : " (from '" + puffin_path + "')"));
  }

  auto const footer_start = validate_puffin_container(*source, ref, allocator);

  // The blob must lie entirely between the leading magic and the footer. Both bounds are compared
  // by SUBTRACTION against a length the file actually has: `content_offset + content_size` is a
  // sum of two manifest-supplied numbers and can wrap, and a descriptor that merely agrees with
  // the manifest proves nothing about the file -- a few-KB Puffin whose manifest and footer both
  // declare a 40 GiB blob would otherwise allocate 40 GiB here and fail on the read afterwards.
  static constexpr std::streamoff kLeadingMagic = 4;
  if (content_offset < kLeadingMagic || content_offset > footer_start ||
      content_size_in_bytes > footer_start - content_offset) {
    throw std::runtime_error("[puffin] Deletion vector at offset " +
                             std::to_string(content_offset) + " size " +
                             std::to_string(content_size_in_bytes) +
                             " does not fit between the leading magic and the "
                             "footer (which starts at " +
                             std::to_string(footer_start) + ") of " + puffin_path);
  }

  if (!source->seek(content_offset)) {
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Cannot seek to offset " + std::to_string(content_offset) + " in " + puffin_path);
  }

  std::vector<uint8_t> legacy_blob;
  sirius::scan_manager::charged_blocks charged_blob;
  block_span<uint8_t> blob;
  if (allocator) {
    charged_blob = allocator->allocate_blocks(content_size_in_bytes);
    blob         = {
      charged_blob.blocks(), charged_blob.block_size(), static_cast<size_t>(content_size_in_bytes)};
  } else {
    legacy_blob.resize(content_size_in_bytes);
    blob = legacy_blob;
  }
  std::vector<std::span<std::byte>> destinations;
  for (size_t offset = 0; offset < blob.size(); offset += destinations.back().size())
    destinations.push_back(std::as_writable_bytes(blob.run(offset)));
  if (!source->readv(destinations)) {
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      "[puffin] Failed to read " + std::to_string(content_size_in_bytes) + " bytes from " +
        puffin_path);
  }

  return parse_deletion_vector_blob(
    blob, ref.puffin_path, static_cast<size_t>(ref.record_count), allocator);
}
}  // namespace

namespace {
using json_value = duckdb_yyjson::yyjson_val;
std::string_view json_string(json_value* value)
{
  return {duckdb_yyjson::yyjson_get_str(value), duckdb_yyjson::yyjson_get_len(value)};
}
json_value* json_member(json_value* object, std::string_view key)
{
  return duckdb_yyjson::yyjson_obj_getn(object, key.empty() ? "" : key.data(), key.size());
}
void validate_metadata_object(json_value* object)
{
  if (!duckdb_yyjson::yyjson_is_obj(object))
    throw std::runtime_error("[puffin] Metadata entry is not an object");
  if (duckdb_yyjson::yyjson_obj_size(object) > 128)
    throw scan_manager::preparation_resource_error("Puffin metadata object exceeds key limit",
                                                   true);
  size_t index, count;
  json_value *key, *value;
  yyjson_obj_foreach(object, index, count, key, value)
  {
    if (json_member(object, json_string(key)) != value)
      throw std::runtime_error("[puffin] Duplicate metadata key");
  }
}
void validate_properties(json_value* properties)
{
  if (!properties) return;
  validate_metadata_object(properties);
  size_t index, count;
  json_value *key, *value;
  yyjson_obj_foreach(properties, index, count, key, value)
  {
    if (!duckdb_yyjson::yyjson_is_str(value))
      throw std::runtime_error("[puffin] Property is not a string");
  }
}
int64_t metadata_integer(json_value* value)
{
  if (!duckdb_yyjson::yyjson_is_int(value) ||
      (duckdb_yyjson::yyjson_is_uint(value) &&
       duckdb_yyjson::yyjson_get_uint(value) > static_cast<uint64_t>(INT64_MAX)))
    throw std::runtime_error("[puffin] Metadata integer is missing or out of range");
  return duckdb_yyjson::yyjson_get_sint(value);
}
std::optional<std::string_view> metadata_property(json_value* properties, std::string_view name)
{
  auto* value = json_member(properties, name);
  if (!value) return std::nullopt;
  return json_string(value);
}
void validate_container_metadata(json_value* root, int64_t footer_start, size_t max_blobs)
{
  validate_metadata_object(root);
  validate_properties(json_member(root, "properties"));
  auto* blobs = json_member(root, "blobs");
  if (!duckdb_yyjson::yyjson_is_arr(blobs))
    throw std::runtime_error("[puffin] Footer has no blobs array");
  auto count = duckdb_yyjson::yyjson_arr_size(blobs);
  if (count > max_blobs)
    throw scan_manager::preparation_resource_error("Puffin metadata exceeds blob limit", true);
  size_t i, blob_count;
  json_value* blob;
  yyjson_arr_foreach(blobs, i, blob_count, blob)
  {
    validate_metadata_object(blob);
    if (!duckdb_yyjson::yyjson_is_str(json_member(blob, "type")))
      throw std::runtime_error("[puffin] Blob has no string type");
    auto offset = metadata_integer(json_member(blob, "offset"));
    auto length = metadata_integer(json_member(blob, "length"));
    if (offset < 4 || offset > footer_start || length < 0 || length > footer_start - offset)
      throw std::runtime_error("[puffin] Blob lies outside the container data section");
    (void)metadata_integer(json_member(blob, "snapshot-id"));
    (void)metadata_integer(json_member(blob, "sequence-number"));
    auto* fields = json_member(blob, "fields");
    if (!duckdb_yyjson::yyjson_is_arr(fields))
      throw std::runtime_error("[puffin] Blob fields is not an integer array");
    if (duckdb_yyjson::yyjson_arr_size(fields) > 4096)
      throw scan_manager::preparation_resource_error("Puffin field list exceeds limit", true);
    for (size_t j = 0; j < duckdb_yyjson::yyjson_arr_size(fields); ++j)
      (void)metadata_integer(duckdb_yyjson::yyjson_arr_get(fields, j));
    auto* codec = json_member(blob, "compression-codec");
    if (codec && !duckdb_yyjson::yyjson_is_null(codec) && !duckdb_yyjson::yyjson_is_str(codec))
      throw std::runtime_error("[puffin] Blob compression codec is not a string or null");
    validate_properties(json_member(blob, "properties"));
    // No auxiliary uncharged interval inventory. The descriptor count is bounded.
    size_t j, previous_count;
    json_value* other;
    yyjson_arr_foreach(blobs, j, previous_count, other)
    {
      if (j == i) break;
      auto other_offset = metadata_integer(json_member(other, "offset"));
      auto other_length = metadata_integer(json_member(other, "length"));
      if (offset == other_offset ||
          (offset < other_offset + other_length && other_offset < offset + length))
        throw std::runtime_error("[puffin] Blob descriptors overlap or repeat an offset");
    }
  }
}
}  // namespace

struct puffin_container_metadata::impl {
  parsed_puffin_footer footer;
  int64_t size, start;
  json_value* root() const { return duckdb_yyjson::yyjson_doc_get_root(footer.document.get()); }
  json_value* blobs() const { return json_member(root(), "blobs"); }
  json_value* blob(size_t index) const
  {
    if (index >= duckdb_yyjson::yyjson_arr_size(blobs()))
      throw std::out_of_range("Puffin blob index");
    return duckdb_yyjson::yyjson_arr_get(blobs(), index);
  }
};
puffin_container_metadata::puffin_container_metadata(std::unique_ptr<impl> value)
  : impl_(std::move(value))
{
}
puffin_container_metadata::~puffin_container_metadata() = default;
size_t puffin_container_metadata::blob_count() const
{
  return duckdb_yyjson::yyjson_arr_size(impl_->blobs());
}
puffin_blob_metadata puffin_container_metadata::blob(size_t index) const
{
  auto* value = impl_->blob(index);
  auto* codec = json_member(value, "compression-codec");
  return {json_string(json_member(value, "type")),
          metadata_integer(json_member(value, "offset")),
          metadata_integer(json_member(value, "length")),
          metadata_integer(json_member(value, "snapshot-id")),
          metadata_integer(json_member(value, "sequence-number")),
          codec && duckdb_yyjson::yyjson_is_str(codec)
            ? std::optional<std::string_view>{json_string(codec)}
            : std::nullopt};
}
size_t puffin_container_metadata::field_count(size_t index) const
{
  return duckdb_yyjson::yyjson_arr_size(json_member(impl_->blob(index), "fields"));
}
int64_t puffin_container_metadata::field(size_t blob_index, size_t field_index) const
{
  auto* fields = json_member(impl_->blob(blob_index), "fields");
  if (field_index >= duckdb_yyjson::yyjson_arr_size(fields))
    throw std::out_of_range("Puffin field index");
  return metadata_integer(duckdb_yyjson::yyjson_arr_get(fields, field_index));
}
std::optional<std::string_view> puffin_container_metadata::property(size_t index,
                                                                    std::string_view name) const
{
  return metadata_property(json_member(impl_->blob(index), "properties"), name);
}
std::optional<std::string_view> puffin_container_metadata::file_property(
  std::string_view name) const
{
  return metadata_property(json_member(impl_->root(), "properties"), name);
}
int64_t puffin_container_metadata::file_size() const { return impl_->size; }
int64_t puffin_container_metadata::footer_start() const { return impl_->start; }
std::shared_ptr<puffin_container_metadata const> read_puffin_metadata(
  puffin_byte_source& source,
  scan_manager::charging_allocator& allocator,
  puffin_metadata_limits limits)
{
  if (limits.max_footer_bytes > 8ULL * 1024 * 1024 || limits.max_blobs > 4096)
    throw std::invalid_argument("Puffin metadata limits exceed independent ceilings");
  static constexpr char magic[4] = {'P', 'F', 'A', '1'};
  std::string const label        = "container";
  auto size                      = read_puffin_container_magic(source, label);
  auto bounds                    = read_footer_bounds(source, size, label, magic, true);
  if (bounds.payload_size > limits.max_footer_bytes)
    throw scan_manager::preparation_resource_error("Puffin footer exceeds byte limit", true);
  auto data    = std::make_unique<puffin_container_metadata::impl>();
  data->size   = size;
  data->start  = bounds.start;
  data->footer = read_footer_document(source, bounds, label, &allocator, true);
  validate_container_metadata(data->root(), data->start, limits.max_blobs);
  return std::shared_ptr<puffin_container_metadata const>(
    new puffin_container_metadata(std::move(data)));
}

decoded_delete_positions::decoded_delete_positions(scan_manager::charged_blocks backing,
                                                   size_t count)
  : backing_(std::move(backing)), positions_(backing_.blocks(), backing_.block_size(), count)
{
}

std::shared_ptr<decoded_delete_positions const> decode_deletion_vector_payload(
  std::span<uint8_t const> payload,
  scan_manager::charging_allocator& allocator,
  deletion_vector_decode_limits limits)
{
  if (limits.max_payload_bytes > kMaxDeletionVectorPayloadBytes ||
      limits.max_positions > static_cast<size_t>(kMaxDeletionVectorPositions))
    throw std::invalid_argument("Deletion vector decode limits exceed the independent ceiling");
  if (payload.size() > limits.max_payload_bytes)
    throw scan_manager::preparation_resource_error("Deletion vector payload exceeds byte limit",
                                                   true);
  // Validate/count without materializing, then reserve the actual encoded count.
  // No guessed catalog cardinality or max-sized allocation is required for bare blobs.
  size_t count;
  try {
    count =
      parse_deletion_vector_blob(payload, "payload", limits.max_positions, nullptr, true, true)
        .count;
  } catch (deletion_vector_expansion_limit const& error) {
    throw scan_manager::preparation_resource_error(error.what(), true);
  }
  auto decoded = parse_deletion_vector_blob(payload, "payload", count, &allocator, false, true);
  deduplicate(decoded);
  return std::shared_ptr<decoded_delete_positions const>(
    new decoded_delete_positions(std::move(decoded.backing), decoded.count));
}

std::vector<int64_t> read_deletion_vector(DeletionVectorRef const& ref)
{
  return read_deletion_vector_impl(ref, nullptr).legacy;
}

opened_puffin_source open_puffin_source(std::string const& path,
                                        io::ioctx_resolver const& resolve,
                                        scan_manager::preparation_stop_token stop)
{
  auto check_stop = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  check_stop();
  auto context = resolve(path);
  check_stop();
  if (!context) throw std::runtime_error("[puffin] No I/O context: " + path);
  auto datasource = sirius::io::open_datasource(context, path, cucascade::io::open_hint::generic);
  check_stop();
  if (!datasource) throw std::runtime_error("[puffin] No datasource: " + path);
  auto identity = datasource->get_io_object().identity_cache_key();
  return {make_puffin_byte_source(std::move(datasource)), std::move(identity)};
}

std::unique_ptr<puffin_byte_source> make_puffin_byte_source(
  std::unique_ptr<cucascade::io::datasource> source)
{
  if (!source) return nullptr;
  return std::make_unique<datasource_puffin_source>(std::move(source));
}

std::vector<int64_t> read_deletion_vector(DeletionVectorRef const& ref, puffin_byte_source& source)
{
  return read_deletion_vector_impl(ref, nullptr, &source).legacy;
}

namespace {
template <typename Ref>
void check_count(Ref const& ref, size_t count)
{
  if (count != static_cast<size_t>(ref.record_count))
    throw std::runtime_error("[iceberg] Deletion vector for data file '" +
                             ref.referenced_data_file + "' in '" + ref.puffin_path + "' decoded " +
                             std::to_string(count) + " positions, but its manifest entry records " +
                             std::to_string(ref.record_count) + "; the blob at offset " +
                             std::to_string(ref.content_offset) +
                             " is not the one this entry describes");
}
template <typename Ref>
decoded_positions read_charged_checked(Ref const& ref,
                                       sirius::scan_manager::charging_allocator& allocator,
                                       scan_contract_id contract,
                                       puffin_byte_source* source = nullptr)
{
  try {
    auto result = read_deletion_vector_impl(ref, &allocator, source);
    check_count(ref, result.count);
    return result;
  } catch (sirius::transparent::classified_execution_error const&) {
    throw;
  } catch (cucascade::io::object_changed_error const&) {
    // Preserve the typed version failure until the charged scan wrapper.
    throw;
  } catch (std::system_error const& error) {
    // Preserve cancellation; other system errors are reader I/O failures.
    if (error.code() == std::errc::operation_canceled) throw;
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io, error.what());
  } catch (std::runtime_error const& error) {
    throw unsupported_physical_input(
      contract, ref.puffin_path, verdict_reason::iceberg_delete_corrupt, error.what());
  }
}
}  // namespace
std::shared_ptr<iceberg_delete_set const> read_deletion_vector_charged(
  DeletionVectorRef const& ref, sirius::scan_manager::charging_allocator& allocator)
{
  auto result = read_charged_checked(ref, allocator, 0);
  // Repeated high keys are permitted by the legacy reader. Deduplicate only after
  // checking the encoded count, so the immutable result has set semantics.
  deduplicate(result);
  return std::make_shared<iceberg_delete_set const>(
    ref.referenced_data_file, std::move(result.backing), result.count, 1);
}

std::shared_ptr<iceberg_delete_set const> read_deletion_vector_charged(
  DeletionVectorRefView const& ref,
  sirius::scan_manager::charging_allocator& allocator,
  std::string_view canonical_path,
  std::shared_ptr<void const> path_owner,
  scan_contract_id contract)
{
  auto result = read_charged_checked(ref, allocator, contract);
  deduplicate(result);
  return std::make_shared<iceberg_delete_set const>(
    canonical_path, std::move(result.backing), result.count, 1, std::move(path_owner));
}

std::shared_ptr<iceberg_delete_set const> read_deletion_vector_charged(
  DeletionVectorRefView const& ref,
  sirius::scan_manager::charging_allocator& allocator,
  std::string_view canonical_path,
  std::shared_ptr<void const> path_owner,
  scan_contract_id contract,
  puffin_byte_source& source)
{
  auto result = read_charged_checked(ref, allocator, contract, &source);
  deduplicate(result);
  return std::make_shared<iceberg_delete_set const>(
    canonical_path, std::move(result.backing), result.count, 1, std::move(path_owner));
}

}  // namespace sirius::op::scan
