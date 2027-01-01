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

#include "ducklake/dv_visibility.hpp"

#include "io/path_utils.hpp"
#include "op/scan/puffin_io.hpp"

#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/uri_parser.hpp>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <system_error>

namespace sirius::ducklake {
namespace scan = op::scan;
namespace sm   = scan_manager;
namespace {
char const* parquet_dependency_error(unit_descriptor const& unit, dependency_scope scope)
{
  if (unit.kind != unit_kind::parquet) return "DuckLake Parquet reader requires a Parquet unit";
  auto gate = assess_local_scope(unit);
  for (auto reason : gate.reasons) {
    switch (reason) {
      case unit_gate_reason::remote_data:
        if (scope == dependency_scope::s3_deletes &&
            cucascade::io::parse(unit.input.path).scheme == "s3")
          break;
        return "DuckLake remote data is outside the local scan profile";
      case unit_gate_reason::remote_delete:
        if (scope == dependency_scope::s3_deletes &&
            (unit.deletes == delete_format::puffin || unit.deletes == delete_format::parquet) &&
            cucascade::io::parse(unit.delete_path).scheme == "s3")
          break;
        return "DuckLake remote deletes are outside the local scan profile";
      case unit_gate_reason::invalid_locator: return "DuckLake data or delete locator is invalid";
      case unit_gate_reason::encrypted_data:
        return "DuckLake encrypted data is outside the local scan profile";
      case unit_gate_reason::encrypted_delete:
        return "DuckLake encrypted deletes are outside the local scan profile";
      case unit_gate_reason::invalid_snapshot_range:
        return "DuckLake data snapshot range is invalid";
      case unit_gate_reason::unknown_delete_format:
        return "DuckLake delete format or locator is inconsistent";
      case unit_gate_reason::parquet_delete_semantics_required:
      case unit_gate_reason::dv_metadata_required: break;
      default: return "DuckLake unit scope is unsupported";
    }
  }
  if (unit.mapping_id)
    return "DuckLake external field mappings are outside the supported scan profile";
  return nullptr;
}
}  // namespace
bool parquet_unit_dependencies_supported(unit_descriptor const& unit, dependency_scope scope)
{
  return !parquet_dependency_error(unit, scope);
}
void validate_parquet_unit_dependencies(unit_descriptor const& unit, dependency_scope scope)
{
  if (auto error = parquet_dependency_error(unit, scope)) throw std::invalid_argument(error);
}
sm::unit_envelope puffin_visibility_envelope(uint64_t file_bytes)
{
  // Footer/parser storage overlaps the inline copy, prior union, decoded blob and new union.
  constexpr auto positions = dv_max_positions * sizeof(int64_t);
  auto footer              = 14 * std::min<uint64_t>(file_bytes, dv_max_footer_bytes) + 512;
  return {{file_bytes}, footer, {positions, positions, positions, positions}};
}
sm::unit_envelope parquet_unit_envelope(unit_descriptor const& unit, dependency_scope scope)
{
  validate_parquet_unit_dependencies(unit, scope);
  if (unit.inline_delete_count > dv_max_positions)
    throw sm::preparation_resource_error("DuckLake inline delete positions exceed limit", true);
  if (unit.deletes == delete_format::none) {
    if (!unit.inline_delete_count) return {{1}, 0};
    auto bytes = unit.inline_delete_count * sizeof(uint64_t);
    return {{1}, bytes, {bytes}};
  }
  if (!unit.delete_file_size || unit.delete_file_size > dv_max_file_bytes)
    throw sm::preparation_resource_error("DuckLake delete file exceeds the bounded profile", true);
  if (unit.deletes == delete_format::parquet) {
    constexpr auto positions = dv_max_positions * sizeof(int64_t);
    return {{1}, positions, {unit.inline_delete_count * sizeof(uint64_t), positions}};
  }
  return puffin_visibility_envelope(unit.delete_file_size);
}
namespace {
void check_stop(sm::preparation_stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
}
void read_exact(scan::puffin_byte_source& source,
                int64_t offset,
                std::span<std::byte> bytes,
                sm::preparation_stop_token stop)
{
  check_stop(stop);
  if (!source.seek(offset) || !source.read(bytes))
    throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                  "DuckLake DV range could not be read");
  check_stop(stop);
}
uint64_t cardinality(std::string_view value)
{
  uint64_t result = 0;
  auto parsed     = std::from_chars(value.data(), value.data() + value.size(), result);
  if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
    throw std::runtime_error("DuckLake DV cardinality is not a nonnegative integer");
  return result;
}
}  // namespace
std::shared_ptr<dv_visibility const> prepare_dv_visibility(unit_descriptor const& unit,
                                                           int64_t file_rows,
                                                           std::string data_identity,
                                                           scan::puffin_byte_source& source,
                                                           sm::charging_allocator& allocator,
                                                           sm::preparation_stop_token stop,
                                                           std::string delete_identity,
                                                           dependency_scope scope)
{
  (void)parquet_unit_envelope(unit, scope);
  if (unit.deletes != delete_format::puffin || file_rows < 0 || data_identity.empty())
    throw std::invalid_argument("DuckLake DV requires original data evidence");
  check_stop(stop);
  if (source.size() < 8 || static_cast<uint64_t>(source.size()) != unit.delete_file_size)
    throw cucascade::io::descriptor_mismatch_error("DuckLake DV object size differs from binding");
  std::array<std::byte, 4> magic;
  read_exact(source, 0, magic, stop);
  bool container = std::memcmp(magic.data(), "PFA1", 4) == 0;
  std::shared_ptr<scan::puffin_container_metadata const> metadata;
  size_t blobs = 1;
  // Bounded by the parser limit; no uncharged per-position state.
  std::array<size_t, dv_max_blobs> order{};
  std::array<std::optional<uint64_t>, dv_max_blobs> snapshot_ids{};
  size_t snapshot_blobs = 0;
  if (container) {
    metadata = scan::read_puffin_metadata(source, allocator, {dv_max_footer_bytes, dv_max_blobs});
    if (unit.delete_footer_size &&
        *unit.delete_footer_size != static_cast<uint64_t>(source.size() - metadata->footer_start()))
      throw std::runtime_error("DuckLake DV footer size differs from binding");
    blobs = 0;
    for (size_t i = 0; i < metadata->blob_count(); ++i) {
      auto blob = metadata->blob(i);
      if (blob.type != "deletion-vector-v1") continue;
      order[blobs++] = i;
      if (blob.compression_codec || blob.snapshot_id != -1 || blob.sequence_number != -1)
        throw std::runtime_error("DuckLake DV blob profile is unqualified");
      if (auto value = metadata->property(i, "ducklake-snapshot-id")) {
        uint64_t snapshot = 0;
        auto parsed       = std::from_chars(value->data(), value->data() + value->size(), snapshot);
        if (value->empty() || parsed.ec != std::errc{} ||
            parsed.ptr != value->data() + value->size())
          throw std::runtime_error("DuckLake DV snapshot is not a nonnegative integer");
        snapshot_ids[i] = snapshot;
        ++snapshot_blobs;
      }
      if (auto path = metadata->property(i, "referenced-data-file"))
        if (io::strip_file_scheme(std::string(*path)) != io::strip_file_scheme(unit.input.path))
          throw std::runtime_error("DuckLake DV referenced data file differs from original unit");
    }
    if (!blobs) throw std::runtime_error("DuckLake container has no relevant deletion vectors");
    if (snapshot_blobs && snapshot_blobs != blobs)
      throw std::runtime_error("DuckLake DV mixes blobs with and without snapshots");
    if (snapshot_blobs)
      std::sort(order.begin(), order.begin() + blobs, [&](size_t a, size_t b) {
        return *snapshot_ids[a] < *snapshot_ids[b];
      });
  } else if (unit.delete_footer_size && *unit.delete_footer_size)
    throw std::runtime_error("DuckLake container magic is missing");
  auto result             = std::make_shared<dv_visibility>();
  result->data_identity   = std::move(data_identity);
  result->delete_identity = std::move(delete_identity);
  size_t cumulative       = 0;
  for (size_t n = 0; n < blobs; ++n) {
    auto i         = order[n];
    int64_t offset = 0, length = source.size();
    if (metadata) {
      auto blob = metadata->blob(i);
      if (blob.type != "deletion-vector-v1") continue;
      offset = blob.offset;
      length = blob.length;
    }
    if (length <= 0 || static_cast<uint64_t>(length) > dv_max_file_bytes)
      throw sm::preparation_resource_error("DuckLake DV blob exceeds byte limit", true);
    auto payload = allocator.allocate(length);
    read_exact(source, offset, {payload.data(), static_cast<size_t>(length)}, stop);
    auto decoded = scan::decode_deletion_vector_payload(
      {reinterpret_cast<uint8_t const*>(payload.data()), static_cast<size_t>(length)},
      allocator,
      {dv_max_file_bytes, dv_max_positions});
    auto positions = decoded->positions();
    if (!positions.empty() && positions.back() >= file_rows)
      throw std::runtime_error("DuckLake DV position exceeds original file row domain");
    if (metadata)
      if (auto declared = metadata->property(i, "cardinality"))
        if (cardinality(*declared) != positions.size())
          throw std::runtime_error("DuckLake DV declared cardinality differs from decoded count");
    if (positions.size() > dv_max_positions - cumulative)
      throw sm::preparation_resource_error("DuckLake DV aggregate positions exceed limit", true);
    cumulative += positions.size();
    ++result->validated_blobs;
    check_stop(stop);
    // SCAN_TABLE supplies no parser bounds. Future payloads still undergo
    // CRC, cardinality, row-domain and resource validation above.
    // Union of eligible blobs preserves earliest-delete semantics for this
    // mode. Local deletes suppress the committed snapshot filter.
    if (snapshot_ids[i] && !unit.transaction_local_delete && *snapshot_ids[i] > unit.bound_snapshot)
      continue;
    if (result->positions.empty()) {
      result->decoded   = std::move(decoded);
      result->positions = result->decoded->positions();
    } else if (!positions.empty()) {
      auto merged    = allocator.allocate_retained((result->positions.size() + positions.size()) *
                                                sizeof(int64_t));
      auto* output   = reinterpret_cast<int64_t*>(merged.data());
      auto* end      = std::set_union(result->positions.begin(),
                                 result->positions.end(),
                                 positions.begin(),
                                 positions.end(),
                                 output);
      auto count     = static_cast<size_t>(end - output);
      result->merged = std::move(merged);
      result->decoded.reset();
      result->positions = std::span<int64_t const>{output, count};
    }
  }
  if (result->validated_blobs != blobs)
    throw std::logic_error("DuckLake DV validation coverage incomplete");
  return result;
}
void validate_delete_position(int64_t position, int64_t& previous)
{
  if (position < 0 || position <= previous)
    throw std::runtime_error(
      "DuckLake Parquet delete positions must be nonnegative and strictly increasing");
  previous = position;
}
void parquet_delete_accumulator::append(std::optional<int64_t> position,
                                        std::optional<int64_t> snapshot)
{
  stage(validated_, position, snapshot);
  consume_staged(validated_);
}
void parquet_delete_accumulator::stage(size_t offset,
                                       std::optional<int64_t> position,
                                       std::optional<int64_t> snapshot) const
{
  if (!position) throw std::runtime_error("DuckLake Parquet delete position cannot be NULL");
  if (*position < 0)
    throw std::runtime_error(
      "DuckLake Parquet delete positions must be nonnegative and strictly increasing");
  if (offset >= output_.size())
    throw std::runtime_error("DuckLake Parquet deletes exceed footer coverage");
  if (embedded_ && (!snapshot || *snapshot < 0))
    throw std::runtime_error("DuckLake Parquet delete snapshot must be nonnegative and non-NULL");
  // Use the sign bit to mark future deletes within the existing position budget.
  bool visible    = !embedded_ || local_ || static_cast<uint64_t>(*snapshot) <= snapshot_;
  output_[offset] = visible ? *position : ~*position;
}
void parquet_delete_accumulator::consume_staged(size_t offset)
{
  auto value = output_[offset];
  validate_delete_position(value < 0 ? ~value : value, previous_);
  ++validated_;
  if (value >= 0) output_[effective_++] = value;
}
std::shared_ptr<dv_visibility const> bind_parquet_visibility(
  std::shared_ptr<dv_visibility const> source, std::string data_identity, int64_t file_rows)
{
  if (!source || !source->parquet_validated || source->delete_identity.empty() ||
      data_identity.empty() || file_rows < 0)
    throw std::invalid_argument("DuckLake Parquet deletes lack validated file evidence");
  if (source->last_validated_position >= file_rows ||
      (!source->positions.empty() && source->positions.back() >= file_rows))
    throw std::runtime_error("DuckLake Parquet delete position exceeds original file row domain");
  auto result                     = std::make_shared<dv_visibility>();
  result->data_identity           = std::move(data_identity);
  result->delete_identity         = source->delete_identity;
  result->parquet_validated       = true;
  result->last_validated_position = source->last_validated_position;
  result->positions               = source->positions;
  result->predecessor             = std::move(source);
  return result;
}
std::shared_ptr<dv_visibility const> combine_inline_visibility(
  std::shared_ptr<dv_visibility const> base,
  std::span<uint64_t const> inlined,
  int64_t file_rows,
  sm::charging_allocator& allocator)
{
  if (!base || file_rows < 0)
    throw std::invalid_argument("DuckLake visibility lacks original rows");
  if (base->positions.size() > dv_max_positions ||
      inlined.size() > dv_max_positions - base->positions.size())
    throw sm::preparation_resource_error("DuckLake combined delete positions exceed limit", true);
  for (size_t i = 0; i < inlined.size(); ++i)
    if (inlined[i] >= static_cast<uint64_t>(file_rows) || (i && inlined[i] <= inlined[i - 1]))
      throw std::runtime_error(
        "DuckLake inline delete positions are outside the ordered file domain");
  auto result               = std::make_shared<dv_visibility>();
  result->data_identity     = base->data_identity;
  result->delete_identity   = base->delete_identity;
  result->validated_blobs   = base->validated_blobs;
  result->parquet_validated = base->parquet_validated;
  result->inline_count      = inlined.size();
  auto count                = base->positions.size() + inlined.size();
  if (count) {
    result->merged = allocator.allocate_retained(count * sizeof(int64_t));
    auto* out      = reinterpret_cast<int64_t*>(result->merged.data());
    auto* end      = std::set_union(
      base->positions.begin(), base->positions.end(), inlined.begin(), inlined.end(), out);
    result->positions = std::span<int64_t const>{out, static_cast<size_t>(end - out)};
  }
  return result;
}
std::shared_ptr<dv_visibility const> read_dv_visibility(unit_descriptor const& unit,
                                                        int64_t file_rows,
                                                        std::string data_identity,
                                                        io::ioctx_resolver const& resolve,
                                                        sm::charging_allocator& allocator,
                                                        sm::preparation_stop_token stop)
{
  check_stop(stop);
  scan::opened_puffin_source opened;
  try {
    opened = scan::open_puffin_source(unit.delete_path, resolve, stop);
  } catch (transparent::classified_execution_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::system_error const& e) {
    if (e.code() == std::errc::operation_canceled) throw;
    throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                  e.what());
  } catch (std::exception const& e) {
    throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                  e.what());
  }
  return prepare_dv_visibility(unit,
                               file_rows,
                               std::move(data_identity),
                               *opened.source,
                               allocator,
                               stop,
                               std::move(opened.identity),
                               dependency_scope::s3_deletes);
}
}  // namespace sirius::ducklake
