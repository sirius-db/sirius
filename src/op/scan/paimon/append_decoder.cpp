// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
//
// Paimon Parquet preparation and GPU decode pipeline:
//   1. Bounded footer verification, schema/field-ID checking, and physical
//      row-lineage construction (`prepare_reserved`).
//   2. Fixed and descriptor-packed adaptive `preparation_source` reservation,
//      prefix shortening, and one-shot scheduled handoff (`make_source`).
//   3. Stream-retired GPU Parquet materialization and mapped constant/null
//      column assembly (`decode` / `decode_scheduled`).
#include "op/scan/paimon/append_decoder.hpp"

#include "io/path_utils.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/key_range_pruning.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/paimon/field_mapping.hpp"

#include <cudf/ast/ast_operator.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>

#include <deque>
#include <unordered_map>
#include <variant>
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/merge_admission.hpp"
#endif
#include "op/scan/parquet_metadata.hpp"
#include "sirius/exception.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/composite_scan_driver.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#endif

#include <cudf/version_config.hpp>

#include <cucascade/io/uring/uring_reactor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <system_error>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
namespace {
namespace pq = cudf::io::parquet;
using ns     = std::chrono::nanoseconds;
int64_t now_ns()
{
  return std::chrono::duration_cast<ns>(std::chrono::steady_clock::now().time_since_epoch())
    .count();
}
void check_stop(scan_manager::preparation_stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
}

void check_field(pq::SchemaElement const& column, field const& f)
{
  auto const& logical = column.logical_type;
  auto const& legacy  = column.converted_type;
  if (f.signed_byte) {
    if (column.type != pq::Type::INT32 || column.field_id != f.id ||
        legacy != pq::ConvertedType::INT_8 || !logical ||
        logical->type != pq::LogicalType::INTEGER || !logical->int_type ||
        logical->int_type->bitWidth != 8 || !logical->int_type->isSigned)
      throw std::invalid_argument("Expected signed Paimon row kind");
    return;
  }
  // Maximum decimal precision of a signed 5, 6, 7 or 8 byte Parquet value.
  bool const fixed = f.precision && column.type == pq::Type::FIXED_LEN_BYTE_ARRAY &&
                     column.type_length >= 5 && column.type_length <= 8 &&
                     f.precision <= ((8 * column.type_length - 1) * 30103 / 100000);
  if ((!fixed && column.type != pq::Type::INT64) || (column.field_id && column.field_id != f.id))
    throw std::invalid_argument("Paimon field ID or physical type mismatch");
  if (f.precision == 0) {
    if ((legacy && *legacy != pq::ConvertedType::INT_64) ||
        (logical && (logical->type != pq::LogicalType::INTEGER || !logical->int_type ||
                     logical->int_type->bitWidth != 64 || !logical->int_type->isSigned)))
      throw std::invalid_argument("Expected signed BIGINT");
  } else if ((!logical && !legacy) ||
             (logical && (logical->type != pq::LogicalType::DECIMAL || !logical->decimal_type ||
                          logical->precision() != f.precision || logical->scale() != f.scale)) ||
             (legacy &&
              (*legacy != pq::ConvertedType::DECIMAL || column.decimal_precision != f.precision ||
               column.decimal_scale != f.scale))) {
    throw std::invalid_argument("Paimon decimal annotation mismatch");
  }
}

void check_schema(parquet_metadata const& proof, append_split const& split, file const& input)
{
  auto const& crypto = proof.encryption_evidence;
  auto const& schema = proof.file_metadata()->schema;
  if (!crypto.complete || crypto.footer_encrypted || crypto.columns_encrypted ||
      schema.size() < 2 || schema[0].num_children != static_cast<int>(schema.size() - 1))
    throw std::invalid_argument("Expected flat plaintext Paimon Parquet");
  // Writers may retain all partition columns or omit them. Validate any
  // retained columns too, but never read them as part of the data projection.
  auto columns = split.fields.size();
  if (!split.partition.empty() && schema.size() - 1 == columns - split.partition.size())
    columns -= split.partition.size();
  // Only the unchanged binding has an authoritative complete field list.
  // Historical readers must check the SDK's writer fields instead.
  bool const historical = input.schema_id != split.schema_id;
  // The pinned Paimon C++ writer (cf6f98e9) stores the key once, in the value row. Only the
  // validated unpartitioned MERGE projection can omit Java's extra _KEY_<name> column.
  bool const cpp_merge = !historical && split.admission == append_split::eligibility::merge &&
                         split.partition.empty() && input.mapping.size() == 4 && schema.size() == 5;
  if (!historical && !cpp_merge &&
      (!split.partition.empty() || split.binding == append_split::mapping::same_schema_names ||
       split.admission != append_split::eligibility::independent_append) &&
      columns != schema.size() - 1)
    throw std::invalid_argument("Expected the complete Paimon schema");
  // A complete same-schema match can be unnumbered. If IDs are present,
  // require them on every column and check each against its name in check_field.
  bool const require_ids =
    split.binding == append_split::mapping::field_ids || schema[1].field_id.has_value();
  std::unordered_set<int32_t> ids;
  std::unordered_set<std::string_view> names;
  for (std::size_t i = 1; i < schema.size(); ++i) {
    auto const& column = schema[i];
    if (column.field_id.has_value() != require_ids ||
        (column.field_id && !ids.insert(*column.field_id).second) ||
        !names.insert(column.name).second || column.num_children != 0 ||
        column.repetition_type == pq::FieldRepetitionType::REPEATED)
      throw std::invalid_argument("Ambiguous or nested Paimon Parquet schema");
  }
  if (cpp_merge) {
    // Physical order is sequence, kind, key, value. Both system columns
    // are optional on disk but remain required in the decoded projection.
    if (proof.original_required_fields.size() != schema.size() ||
        proof.original_logical_annotations.size() != schema.size() ||
        !proof.original_logical_annotations[2])
      throw std::invalid_argument("Incomplete Paimon C++ writer schema");
    size_t i = 1;
    for (auto slot : {1, 2, 0, 3}) {
      auto const& f = split.fields[slot];
      auto const& c = schema[i];
      if (c.name != f.name || bool(proof.original_required_fields[i]) != (slot == 0) ||
          (slot != 0 && c.repetition_type != pq::FieldRepetitionType::OPTIONAL))
        throw std::invalid_argument("Unexpected Paimon C++ writer layout");
      check_field(c, f);
      ++i;
    }
    return;
  }
  auto verify = [&](field const& f) {
    auto it = std::find_if(
      schema.begin() + 1, schema.end(), [&](auto const& c) { return c.name == f.name; });
    if (it == schema.end()) throw std::invalid_argument("Missing Paimon column");
    check_field(*it, f);
    auto idx = static_cast<std::size_t>(it - schema.begin());
    if (idx >= proof.original_required_fields.size() ||
        bool(proof.original_required_fields[idx]) == f.nullable)
      throw std::invalid_argument("Paimon nullability mismatch");
  };
  if (historical) {
    for (auto const& m : input.mapping)
      if (auto writer = std::get_if<field>(&m.from)) verify(*writer);
  } else {
    for (auto const& f : split.fields) {
      if (columns < split.fields.size() && std::any_of(
                                             split.partition.begin(),
                                             split.partition.end(),
                                             [&](auto const& p) { return p.field_id == f.id; }))
        continue;
      verify(f);
    }
  }
}

uint64_t check_footer_size(cucascade::io::datasource& source, file const& f, uint64_t limit)
{
  uint8_t tail[8];
  if (source.size() != static_cast<std::size_t>(f.file_size) ||
      source.host_read(f.file_size - 8, 8, tail) != 8 || std::memcmp(tail + 4, "PAR1", 4))
    throw std::runtime_error("Paimon file size or trailer mismatch");
  uint32_t bytes{};
  std::memcpy(&bytes, tail, 4);
  if (!bytes || bytes > f.file_size - 12) throw std::runtime_error("Invalid Parquet footer extent");
  if (bytes > limit) throw std::length_error("Paimon footer exceeds grant");
  return bytes;
}
}  // namespace

prepared_group::prepared_group(group_owner owner, std::vector<fadvise_entry> hints)
  : group_owner(std::move(owner)), scan_info(std::move(hints))
{
}
// Bulk reads allocate one device buffer per projected chunk. File bytes cover
// their payload but not necessarily each allocation's alignment. Use only the
// uncommitted part of this group's workspace until retirement. The retained
// output check still uses the original cap, even if the read route changes.
uint64_t prepared_group::read_buffer_limit() const
{
  if (aligned_chunks <= charge.compressed_bytes) return buffer_limit;
  auto const decode = charge.decode_bytes();
  if (buffer_limit > decode || projected_chunks > decode - buffer_limit)
    throw std::length_error("Invalid Paimon read budget");
  return buffer_limit + std::min(aligned_chunks - charge.compressed_bytes,
                                 decode - buffer_limit - projected_chunks);
}

static void account_chunk(uint64_t& aligned, int64_t bytes)
{
  if (bytes <= 0 || rounded_device_bytes(bytes) > UINT64_MAX - aligned)
    throw std::length_error("Invalid Paimon compressed chunk size");
  aligned += rounded_device_bytes(bytes);
}

uint64_t prepared_group::file_rows(size_t i) const
{
  auto const& src = sources.at(i);
  if (src.row_group_indices.size() == src.metadata->row_groups.size())
    return src.metadata->num_rows;
  uint64_t rows = 0;
  for (auto index : src.row_group_indices)
    rows += src.metadata->row_groups.at(index).num_rows;
  return rows;
}

std::size_t prepared_group::estimated_bytes() const noexcept
{
  auto const columns    = split->projection_count.value_or(split->fields.size());
  auto const partitions = charge.partition_bytes / partition_column_bytes(charge.rows);
  return charge.rows * (8 * (columns + partitions) -
                        (split->admission == append_split::eligibility::merge ? 7 : 0));
}

namespace {
std::vector<cudf::size_type> all_groups(pq::FileMetaData const& metadata)
{
  std::vector<cudf::size_type> all(metadata.row_groups.size());
  std::iota(all.begin(), all.end(), 0);
  return all;
}

// Bind through the verified physical read, never through a target name
// (a retired writer column may still have that name).
std::optional<key_range_selection> select_groups(append_split const& split,
                                                 append_range range,
                                                 std::span<size_t const> order,
                                                 pq::FileMetaData const& metadata,
                                                 cudf::io::parquet_reader_options const& options)
{
  if (split.admission != append_split::eligibility::independent_append || range.min > range.max ||
      std::ranges::find(split.partition, range.field_id, &partition_value::field_id) !=
        split.partition.end())
    return {};
  auto fields = split.projection();
  auto width  = split.mapped_append() ? order.size() : fields.size();
  for (size_t i = 0; i < width; ++i) {
    auto const& f = fields[order.empty() ? i : order[i]];
    if (f.id != range.field_id || f.precision || f.signed_byte) continue;
    key_range_column key{i, cudf::type_id::INT64, {range.min, range.max}};
    return row_groups_within_key_ranges(
      metadata, all_groups(metadata), std::span{&key, 1}, options.get_column_names(), width);
  }
  return {};
}

// Map logical field_id -> 0-based physical Parquet leaf chunk index for INT64-stored columns.
std::unordered_map<int32_t, size_t> build_physical_chunk_map(pq::FileMetaData const& metadata,
                                                             append_split const& split,
                                                             file const& f)
{
  std::unordered_map<int32_t, size_t> out;
  auto const& schema = metadata.schema;
  auto register_col  = [&](int32_t id, std::string const& writer_name) {
    for (size_t i = 1; i < schema.size(); ++i) {
      if (schema[i].name == writer_name) {
        if (schema[i].type == pq::Type::INT64) out.emplace(id, i - 1);
        return;
      }
    }
  };
  if (!f.mapping.empty()) {
    for (auto const& m : f.mapping)
      if (auto const* writer = std::get_if<field>(&m.from)) register_col(m.target.id, writer->name);
  } else {
    // Unmapped splits place partition keys last. Their values come from
    // the descriptor, even if the writer stored columns with those names.
    auto const data_fields = split.fields.size() - split.partition.size();
    for (auto const& col : std::span{split.fields}.first(data_fields))
      register_col(col.id, col.name);
  }
  return out;
}

bool row_group_may_match(filter_node const& node,
                         pq::FileMetaData const& metadata,
                         pq::RowGroup const& rg,
                         std::unordered_map<int32_t, size_t> const& chunk_map)
{
  using op = filter_node::op;
  if (node.operation == op::and_op) {
    return std::ranges::all_of(node.children, [&](auto const& child) {
      return row_group_may_match(child, metadata, rg, chunk_map);
    });
  }
  if (node.operation == op::or_op) {
    return std::ranges::any_of(node.children, [&](auto const& child) {
      return row_group_may_match(child, metadata, rg, chunk_map);
    });
  }
  auto const it = chunk_map.find(node.field_id);
  if (it == chunk_map.end() || it->second >= rg.columns.size()) return true;
  auto const chunk_idx = it->second;
  auto const& col      = rg.columns[chunk_idx].meta_data;
  if (col.type != pq::Type::INT64) return true;
  auto const& stats = col.statistics;
  if (node.operation == op::is_null) {
    return !(stats.null_count.has_value() && *stats.null_count == 0);
  }
  if (node.operation == op::is_not_null) {
    return !(stats.null_count.has_value() && *stats.null_count == col.num_values);
  }
  // If every value in this chunk is NULL, no SQL value comparison can evaluate to TRUE.
  if (stats.null_count.has_value() && *stats.null_count == col.num_values) return false;
  auto const bounds = chunk_bounds(metadata, rg, chunk_idx);
  if (!bounds) return true;
  auto const low  = bounds->low;
  auto const high = bounds->high;
  switch (node.operation) {
    case op::equal: {
      auto const v = node.literals.front().unscaled;
      return low <= v && v <= high;
    }
    case op::not_equal: {
      auto const v = node.literals.front().unscaled;
      return !(low == v && high == v);
    }
    case op::less_than: return low < node.literals.front().unscaled;
    case op::less_or_equal: return low <= node.literals.front().unscaled;
    case op::greater_than: return high > node.literals.front().unscaled;
    case op::greater_or_equal: return high >= node.literals.front().unscaled;
    case op::in_list:
      return std::ranges::any_of(node.literals, [low, high](auto const& l) {
        return low <= l.unscaled && l.unscaled <= high;
      });
    case op::not_in_list:
      if (low != high) return true;
      return std::ranges::none_of(node.literals,
                                  [low](auto const& l) { return l.unscaled == low; });
    default: return true;
  }
}

std::unique_ptr<prepared_group> prepare_reserved(group_owner owner,
                                                 std::size_t first_file,
                                                 scan_contract_id contract,
                                                 group_limits limits,
                                                 group_size charge,
                                                 io::ioctx_resolver const& resolve,
                                                 scan_manager::preparation_stop_token stop,
                                                 bool packed                       = false,
                                                 read_layout const* layout         = nullptr,
                                                 std::optional<append_range> range = {})
{
  check_stop(stop);
  auto const granted_host   = charge.host_bytes;
  auto const granted_device = charge.device_bytes;
  auto const& split         = owner.split;
  auto const files          = std::span<file const>{split->files}.subspan(first_file);
  auto domain               = std::make_shared<lineage_domain>();
  std::vector<std::string> names;
  auto const& mapping = files.front().mapping;
  std::vector<size_t> order;
  if (mapping.empty()) {
    for (auto const& f : split->projection())
      names.push_back(f.name);
  }
  auto options = cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build();
  if (!names.empty()) options.set_column_names(names);
  // Bound the sum across all projected chunks, files and row groups.
  // This is a footer admission check; during GPU execution, cuDF's transient
  // scratch on the default resource is bounded by the stream-attached task
  // reservation (`paimon_scan_floor`), while `decoded_group::device` bounds
  // explicit bulk-read and retained output buffers (`buffer_limit`).
  auto workspace_left = limits.workspace_bytes;
  std::vector<parquet_source> sources;
  std::vector<scan_info::fadvise_entry> hints;
  sources.reserve(charge.files);
  hints.reserve(charge.files);
  std::vector<file_timing> timings;
  if (auto trace = std::getenv("SIRIUS_PAIMON_TRACE"); trace && *trace)
    timings.resize(charge.files);
  auto const attempted = charge.files;
  auto const dv        = split->admission == append_split::eligibility::raw_dv;
  size_t keep = 0, runs_before = 0, opened = 0, fds = 0;
  uint64_t footers = 0, accepted_footers = 0, accepted_chunks = 0;
  uint64_t aligned_chunks = 0, accepted_aligned = 0;
  char const* shrink = "none";
  open_pressure pressure;
  auto shorten = [&](char const* reason) {
    shrink = reason;
    hints.resize(keep);
    sources.resize(keep);
    domain->files.resize(keep);
    domain->file_runs.resize(runs_before);
    aligned_chunks = accepted_aligned;
    footers        = accepted_footers;
    charge         = next_group(files.first(keep), split->projection().size(), limits, dv);
    workspace_left = limits.workspace_bytes - accepted_chunks;
  };
  for (auto const& f : files.first(charge.files)) {
    // A partial first descriptor can stand alone. Later descriptors
    // must roll back in full so the packed DV reader sees whole inputs.
    if (!dv || !layout || layout->can_cut(first_file, first_file + sources.size())) {
      keep             = sources.size();
      runs_before      = domain->file_runs.size();
      accepted_aligned = aligned_chunks;
      accepted_footers = footers;
      accepted_chunks  = limits.workspace_bytes - workspace_left;
    }
    check_stop(stop);
    auto* t    = timings.empty() ? nullptr : &timings[sources.size()];
    auto start = t ? now_ns() : 0;
    auto ctx   = resolve(f.path);
    auto& src  = sources.emplace_back();
    auto open  = [&] {
      check_stop(stop);
      src.datasource =
        io::open_datasource(ctx, f.path, cucascade::io::open_hint::parquet_footer_probe);
    };
    if (!open_with_pressure(open, layout && keep != 0, pressure)) {
      check_stop(stop);
      shorten("fd");
      break;
    }
    if (!src.datasource) throw std::runtime_error("Cannot open Paimon file");
    check_stop(stop);
    if (t) t->open = now_ns() - start;
    ++opened;
    if (limits.handle_share) {
      // Both local cuFile and uring use uring_reactor::create_io_object:
      // retained buffered descriptor plus a possible direct descriptor.
      auto local = dynamic_cast<cucascade::io::uring::local_io_object const*>(
        &src.datasource->get_io_object());
      if (!local || local->fd() < 0) throw std::runtime_error("Unaccounted Paimon datasource");
      fds += 1 + (local->fd_direct() >= 0);
      if (fds > limits.handle_share) throw std::length_error("Paimon handle budget exceeded");
    }
    auto identity = src.datasource->get_io_object().identity_cache_key();
    if (t) start = now_ns();
    auto extent = check_footer_size(*src.datasource, f, footer_allowance(f, limits));
    if (t) t->trailer = now_ns() - start;
    footers += extent;
    check_stop(stop);
    parquet_footer_timing timing;
    auto proof = resolve_parquet_metadata_with_identity(*src.datasource,
                                                        contract,
                                                        f.path,
                                                        options,
                                                        nullptr,
                                                        stop.token(),
                                                        t ? &timing : nullptr,
                                                        static_cast<std::size_t>(extent));
    if (t) {
      t->loads = timing.loads;
      t->fetch = std::chrono::duration_cast<ns>(timing.fetch).count();
      t->parse = std::chrono::duration_cast<ns>(timing.parse).count();
      start    = now_ns();
    }
    check_stop(stop);
    if (proof.identity != src.datasource->get_io_object().identity_cache_key() ||
        proof.identity != identity || proof.artifact->footer_byte_len() != extent)
      throw std::runtime_error("Paimon footer identity or extent changed");
    check_schema(*proof.artifact, *split, f);
    src.metadata = proof.artifact->file_metadata();
    if (!mapping.empty()) {
      auto footer = std::span{src.metadata->schema}.subspan(1);
      auto slots  = decode_order(
        f.mapping,
        footer,
        split->binding == append_split::mapping::field_ids || footer.front().field_id.has_value());
      if (sources.size() == 1) {
        order = std::move(slots);
        for (auto slot : order)
          names.push_back(std::get<field>(mapping[slot].from).name);
        if (!names.empty()) options.set_column_names(names);
      }
    }
    bool const can_split = packed && keep != 0;
    bool fits = !can_split || (src.metadata->schema == sources.front().metadata->schema &&
                               f.pushdown_filter == files.front().pushdown_filter);
    if (t) {
      t->schema = now_ns() - start;
      start     = now_ns();
    }
    if (!fits) {
      shorten("schema");
      break;
    }
    // uring discards hints to keep prefetch from pinning descriptors. For our flat,
    // case-sensitive projection, check the same ranges while walking the chunks.
    auto const uring   = src.datasource->io_ctx()->type() == cucascade::io::io_context_type::uring;
    auto const& leaves = src.metadata->schema.front().children_idx;
    bool direct        = uring && CUDF_VERSION_EQ(26, 12, 0) &&
                  options.is_enabled_case_sensitive_names() &&
                  leaves.size() == src.metadata->schema.size() - 1;
    // Projected chunks must fit between the leading PAR1 and the verified footer.
    constexpr int64_t data_begin = 4;
    auto const data_end          = f.file_size - 8 - static_cast<int64_t>(extent);
    auto const payload_bytes     = data_end - data_begin;
    int64_t remaining            = payload_bytes;
    int64_t offset               = 0;
    if (std::cmp_greater(src.metadata->row_groups.size(), f.row_count))
      throw std::runtime_error("Invalid Paimon row group count");
    auto const selected =
      range ? select_groups(*split, *range, order, *src.metadata, options) : std::nullopt;
    bool const allow_filter_prune =
      f.pushdown_filter.has_value() && split->admission != append_split::eligibility::merge;
    auto const chunk_map = allow_filter_prune ? build_physical_chunk_map(*src.metadata, *split, f)
                                              : std::unordered_map<int32_t, size_t>{};
    // The schema is shared by every row group in a file. Cache membership
    // only when more than one pass will use it.
    std::vector<uint8_t> projected;
    if (src.metadata->row_groups.size() > 1 && names.size() > 1) {
      projected.reserve(src.metadata->schema.size() - 1);
      for (size_t i = 1; i < src.metadata->schema.size(); ++i)
        projected.push_back(std::ranges::find(names, src.metadata->schema[i].name) != names.end());
    }
    size_t selected_cursor = 0;
    cudf::size_type index  = 0;
    for (auto const& rg : src.metadata->row_groups) {
      bool const in_range = !selected || (selected_cursor < selected->row_groups.size() &&
                                          selected->row_groups[selected_cursor] == index);
      if (selected && in_range) ++selected_cursor;
      bool const read =
        in_range && (!allow_filter_prune ||
                     row_group_may_match(*f.pushdown_filter, *src.metadata, rg, chunk_map));
      check_stop(stop);
      // This decoder requires a nonempty lineage run for each row group.
      if (rg.num_rows <= 0 || rg.num_rows > f.row_count - offset ||
          rg.columns.size() != src.metadata->schema.size() - 1)
        throw std::runtime_error("Invalid Paimon row group");
      for (std::size_t i = 0; i < rg.columns.size(); ++i) {
        auto const& col   = rg.columns[i].meta_data;
        auto const& field = src.metadata->schema[i + 1];
        if (!rg.columns[i].file_path.empty() ||
            (col.codec != pq::Compression::ZSTD && col.codec != pq::Compression::SNAPPY &&
             col.codec != pq::Compression::UNCOMPRESSED) ||
            col.type != field.type || col.num_values != rg.num_rows ||
            col.path_in_schema.size() != 1 || col.path_in_schema.front() != field.name)
          throw std::invalid_argument("Unsupported Paimon column chunk");
        // cuDF resolves paths through the root and finds chunks by schema index.
        if (direct)
          direct = std::cmp_equal(leaves[i], i + 1) && field.parent_idx == 0 &&
                   field.children_idx.empty() && rg.columns[i].schema_idx == leaves[i];
        if (projected.empty() ? std::ranges::find(names, field.name) != names.end()
                              : projected[i]) {
          if (direct) {
            // cuDF 26.12 get_input_column_chunk_byte_ranges treats zero as no dictionary.
            // Leave unusual or invalid metadata to the reader after group admission.
            auto const start = col.dictionary_page_offset != 0
                                 ? std::min(col.data_page_offset, col.dictionary_page_offset)
                                 : col.data_page_offset;
            auto const size  = col.total_compressed_size;
            direct =
              start >= data_begin && size > 0 && size <= remaining && start <= data_end - size;
            if (direct) remaining -= size;
          }
          if (col.total_uncompressed_size <= 0)
            throw std::invalid_argument("Invalid Paimon uncompressed chunk size");
          auto const bytes = static_cast<uint64_t>(col.total_uncompressed_size);
          // Even after a workspace cut, finish validating the descriptor
          // and every chunk. Corruption must not turn into a pressure retry.
          if (read && fits) {
            fits = admit_chunk(bytes, workspace_left, can_split);
            account_chunk(aligned_chunks, col.total_compressed_size);
          }
        }
      }
      if (read) {
        src.row_group_indices.push_back(index);
        if (dv) {
          if (!domain->file_runs.empty() && domain->file_runs.back().file == domain->files.size() &&
              domain->file_runs.back().first + domain->file_runs.back().count == offset) {
            domain->file_runs.back().count += rg.num_rows;
          } else {
            domain->file_runs.push_back({domain->files.size(), offset, rg.num_rows});
          }
        } else {
          domain->file_runs.push_back({domain->files.size(), offset, rg.num_rows});
        }
      }
      ++index;
      offset += rg.num_rows;
    }
    if (offset != f.row_count || src.metadata->num_rows != offset)
      throw std::runtime_error("Paimon row count mismatch");
    if (t) t->row_groups = now_ns() - start;
    if (!fits) {
      shorten("workspace");
      break;
    }
    domain->files.push_back({f.path, offset});
    if (names.empty() || (direct && remaining < payload_bytes)) {
      hints.push_back({src.datasource, {}});
      continue;
    }
    // Keep the original whole-file range checks even for skipped chunks.
    // The direct path above already checked them during the footer walk.
    bool const pruned = src.row_group_indices.size() != src.metadata->row_groups.size();
    auto ranges   = pruned ? column_chunk_ranges(*src.metadata, options, all_groups(*src.metadata))
                           : column_chunk_ranges(*src.metadata, options, src.row_group_indices);
    uint64_t left = payload_bytes;
    for (auto const& range : ranges) {
      if (range.offset() < data_begin || range.offset() > uint64_t(data_end) ||
          range.size() > uint64_t(data_end) - range.offset() || range.size() > left)
        throw std::runtime_error("Paimon byte range outside file");
      left -= range.size();
    }
    if (ranges.empty()) throw std::runtime_error("Missing Paimon column ranges");
    if (uring) {
      ranges.clear();
    } else if (pruned) {
      ranges = column_chunk_ranges(*src.metadata, options, src.row_group_indices);
      if (!src.row_group_indices.empty() && ranges.empty())
        throw std::runtime_error("Missing Paimon column ranges");
      // A DV selection may change after the mask read. As for uring, let
      // begin_fetch derive ranges from the final indices in that case.
      if (dv) ranges.clear();
    }
    hints.push_back({src.datasource, std::move(ranges)});
  }
  require_same_parquet_schema(sources);
  check_stop(stop);
  // Retain the local grant until the local sources unwind, including if
  // allocation or construction of scan_info throws.
  auto result = std::make_unique<prepared_group>(group_owner{owner.lease, std::move(owner.split)},
                                                 std::move(hints));
  result->set_contract_payload(contract, {}, {});
  if (!timings.empty()) {
    timings.resize(charge.files);
    result->timings = std::move(timings);
  }
  result->first_file       = first_file;
  result->granted_host     = granted_host;
  result->granted_device   = granted_device;
  result->charge           = charge;
  result->attempted_files  = attempted;
  result->open_sources     = opened;
  result->open_fds         = fds;
  result->footer_bytes     = footers;
  result->projected_chunks = limits.workspace_bytes - workspace_left;
  result->fd_errno         = pressure.error;
  result->fd_retries       = pressure.retries;
  result->shrink           = shrink;
  result->aligned_chunks   = aligned_chunks;
  result->buffer_limit     = charge.decode_bytes() - limits.workspace_bytes;
  result->sources          = std::move(sources);
  result->options          = std::move(options);
  result->order            = std::move(order);
  result->positions        = row_lineage{row_position_state::identity, std::move(domain)};
  for (size_t i = 0; i < result->sources.size(); ++i) {
    result->row_groups += result->sources[i].row_group_indices.size();
    result->selected_rows += result->file_rows(i);
  }
  result->positions.validate(result->selected_rows);
  return result;
}

#ifdef SIRIUS_PAIMON_DV
// The SDK returned full-file masks. Gaps can cost more run descriptors than
// the rows they save. Resolve this before publishing the scheduled input.
void fit_dv_selection(prepared_group& g,
                      uint64_t workspace,
                      scan_manager::preparation_stop_token stop)
{
  auto const& charge = g.charge;
  auto const runs    = g.positions.domain()->file_runs.size();
  if (runs <= charge.files) return;
  auto const budget = charge.reduction_bytes - charge.delivery_bytes;
  if (dv_mask_bound(charge.bitmap_bytes, runs, g.selected_rows) <= budget) return;

  // Only ambiguous selections need the exact hit windows. The upload and
  // BOOL8 column are separate allocations, even when their logical sum fits.
  auto const bytes =
    measure_deletion_masks(g.positions, g.selected_rows, g.deletions, stop.token());
  if (!bytes.device) return;
  auto const upload = rounded_device_bytes(bytes.device - g.selected_rows);
  if (upload + rounded_device_bytes(g.selected_rows) <= budget) return;

  // Only optional statistics pruning applies to RAW DV. Restore the admitted
  // files, not any shortened tail. Keep their masks, grant and residual filter.
  auto full         = std::make_shared<lineage_domain>();
  full->files       = g.positions.domain()->files;
  auto const& names = g.options.get_column_names().value();
  auto left         = workspace;
  g.row_groups      = 0;
  g.aligned_chunks  = 0;
  for (size_t i = 0; i < g.sources.size(); ++i) {
    auto& src = g.sources[i];
    for (auto const& rg : src.metadata->row_groups) {
      check_stop(stop);
      for (auto const& col : rg.columns) {
        if (std::ranges::find(names, col.meta_data.path_in_schema.front()) != names.end()) {
          admit_chunk(col.meta_data.total_uncompressed_size, left, false);
          account_chunk(g.aligned_chunks, col.meta_data.total_compressed_size);
        }
      }
    }
    src.row_group_indices = all_groups(*src.metadata);
    g.row_groups += src.row_group_indices.size();
    full->file_runs.push_back({i, 0, full->files[i].rows});
  }
  g.projected_chunks = workspace - left;
  g.selected_rows    = charge.rows;
  g.positions        = row_lineage{row_position_state::identity, std::move(full)};
  g.positions.validate(g.selected_rows);
}
#endif

// A scheduled input never lends a datasource to speculative readahead.
// Forward the whole prepared group once, keeping the scheduler's byte
// estimates stable even after the task has taken the files and grant.
class scheduled_group final : public scan_info {
 public:
  explicit scheduled_group(std::unique_ptr<prepared_group> value)
    : host_(value->preparation_bytes()),
      decoded_(value->estimated_bytes()),
      identity_{value->generation,
                value->contract_id(),
                value->split->split_index,
                value->first_file,
                value->charge.files,
                value->unit,
                value->selected_rows,
                value->split->snapshot_id,
                value->split->admission == append_split::eligibility::raw_dv,
                value->split->admission == append_split::eligibility::merge,
                value->charge.device_bytes},
      value_(std::move(value))
  {
    set_contract_payload(identity_.contract, {}, {});
  }
  bool matches(scan_contract_id contract, uint64_t generation) const
  {
    return generation == identity_.scan_id && contract == identity_.contract &&
           contract_id() == contract && certificates().empty() && dependencies().empty();
  }
  size_t preparation_bytes() const noexcept override { return host_; }
  size_t estimated_bytes() const noexcept override { return decoded_; }
  std::unique_ptr<prepared_group> take() const
  {
    if (taken_.test_and_set()) throw std::logic_error("Paimon group already consumed");
    return std::move(value_);
  }
  bool consumed() const noexcept { return taken_.test(); }
  append_group_identity identity() const noexcept { return identity_; }
  void publish_raw_decoded_rows(cudf::size_type rows) const noexcept
  {
    raw_decoded_rows_.store(rows, std::memory_order_release);
  }
  std::optional<uint64_t> take_raw_decoded_rows() const noexcept
  {
    auto rows = raw_decoded_rows_.exchange(-1, std::memory_order_acquire);
    if (rows < 0) return std::nullopt;
    return static_cast<uint64_t>(rows);
  }

 private:
  size_t host_, decoded_;
  const append_group_identity identity_;
  mutable std::atomic_flag taken_{};
  // take() admits a single producer. A negative count is never a valid cuDF row count.
  mutable std::atomic<cudf::size_type> raw_decoded_rows_{-1};
  mutable std::unique_ptr<prepared_group> value_;
};

class append_coalescer final : public batch_coalescer {
 public:
  explicit append_coalescer(size_t bytes) : bytes_(bytes) {}
  bool asynchronous_preparation() const noexcept override { return true; }
  size_t target_batch_bytes() const noexcept override { return bytes_; }
  cursor_step advance(scan_info& input, size_t&, size_t) override
  {
    auto prepared = dynamic_cast<scheduled_group&>(input).take();
    auto confirm  = std::move(prepared->confirm_pack);
    auto batch    = std::make_unique<scheduled_group>(std::move(prepared));
    // The coordinator notifies its gate after advance, outside the pack lock.
    if (confirm) confirm();
    return {std::move(batch), true};
  }
  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info>) override
  {
    throw std::logic_error("Paimon append requires bounded coalescing");
  }
  std::vector<std::unique_ptr<scan_info>> flush() override { return {}; }

 private:
  size_t bytes_;
};
}  // namespace

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
static scheduled_group const* scheduled_input(operator_data const* input) noexcept
{
  auto scan = dynamic_cast<scan_operator_input const*>(input);
  if (!scan || !scan->has_scan_metadata()) return nullptr;
  return dynamic_cast<scheduled_group const*>(scan_payload(scan->get_scan_info()));
}

std::optional<append_group_identity> append_input_identity(operator_data const* input) noexcept
{
  if (auto group = scheduled_input(input)) return group->identity();
  return std::nullopt;
}

bool append_input_consumed(operator_data const* input) noexcept
{
  auto group = scheduled_input(input);
  return group && group->consumed();
}
#endif

std::optional<append_group_identity> append_identity(scan_info const& input) noexcept
{
  if (auto batch = dynamic_cast<scheduled_group const*>(&input)) return batch->identity();
  return std::nullopt;
}

std::optional<uint64_t> take_raw_decoded_rows(scan_info const& input) noexcept
{
  if (auto batch = dynamic_cast<scheduled_group const*>(&input))
    return batch->take_raw_decoded_rows();
  return std::nullopt;
}

std::unique_ptr<batch_coalescer> make_append_coalescer(size_t bytes)
{
  return std::make_unique<append_coalescer>(bytes);
}

std::unique_ptr<prepared_group> testing::prepare(std::shared_ptr<append_split const> split,
                                                 std::size_t first_file,
                                                 scan_contract_id contract,
                                                 group_limits limits,
                                                 reserve_group const& reserve,
                                                 io::ioctx_resolver const& resolve,
                                                 scan_manager::preparation_stop_token stop,
                                                 std::optional<append_range> range)
{
  check_stop(stop);
  if (!split || split->admission != append_split::eligibility::independent_append || !contract ||
      first_file >= split->files.size())
    throw std::invalid_argument("Invalid Paimon split");
  validate(*split);
  auto const files  = std::span<file const>{split->files}.subspan(first_file);
  auto const charge = next_group(files, split->projection().size(), limits);
  auto lease        = reserve(charge);
  if (!lease)
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
  return prepare_reserved({std::move(lease), std::move(split)},
                          first_file,
                          contract,
                          limits,
                          charge,
                          resolve,
                          stop,
                          false,
                          nullptr,
                          range);
}

#ifdef SIRIUS_PAIMON_MOR
namespace {
// One contiguous array and one control block for the scan. The allocator
// retains the precharge through array destruction and control block release.
// Reject implementations requiring more than the reserved control allowance
// before any allocation, including allocator rebinds.
template <class T>
struct layout_allocator {
  using value_type = T;
  std::shared_ptr<void const> backing;
  size_t limit;
  layout_allocator(std::shared_ptr<void const> owner, size_t bytes)
    : backing(std::move(owner)), limit(bytes)
  {
  }
  template <class U>
  layout_allocator(layout_allocator<U> const& other) noexcept
    : backing(other.backing), limit(other.limit)
  {
  }
  T* allocate(size_t n)
  {
    if (n > limit / sizeof(T)) throw std::length_error("Paimon layout allocation exceeds grant");
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T* ptr, size_t n) noexcept { std::allocator<T>{}.deallocate(ptr, n); }
  bool operator==(layout_allocator const&) const noexcept { return true; }
};
using layout_slot = std::optional<merge_layout>;
}  // namespace
#endif

static gpu_ingestible::preparation_source make_source(
  std::vector<std::shared_ptr<append_split const>> const& splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  keyed_read keyed,
  bool packed,
  group_hooks hooks,
  std::shared_ptr<read_layout const> layout = {})
{
  if (!contract || !generation || !reserve || !bind_wakeup || !resolve)
    throw std::invalid_argument("Invalid Paimon append source");
  // Fixed sources precompute every charge. Adaptive sources register only
  // the largest singleton and choose their actual prefix at claim time.
  std::vector<group_size> planned;
  if (splits.empty() || !splits.front()) throw std::invalid_argument("Missing Paimon input");
  auto const route  = splits.front()->admission;
  uint64_t resident = 0;
#ifdef SIRIUS_PAIMON_DV
  if ((route == append_split::eligibility::raw_dv) != bool(keyed.read))
    throw std::invalid_argument("Mismatched Paimon DV reader");
#else
  if (route == append_split::eligibility::raw_dv)
    throw std::invalid_argument("Native Paimon DV disabled");
#endif
#ifdef SIRIUS_PAIMON_MOR
  std::shared_ptr<layout_slot[]> layouts;
  if ((route == append_split::eligibility::merge) != bool(keyed.merge))
    throw std::invalid_argument("Mismatched Paimon MERGE descriptor source");
  if (keyed.merge) {
    validate_input(splits);
    constexpr size_t control = 512;
    if (splits.size() > (SIZE_MAX - control) / sizeof(layout_slot))
      throw std::length_error("Paimon layout count overflow");
    auto const storage = control + sizeof(layout_slot) * splits.size();
    uint64_t peak      = storage;
    for (auto const& split : splits) {
      auto const bound = merge_layout_host_bound(*split);
      if (bound < sizeof(merge_layout) || bound - sizeof(merge_layout) > UINT64_MAX - peak)
        throw std::length_error("Paimon layout bound overflow");
      peak += bound - sizeof(merge_layout);
    }
    if (!hooks.reserve_resident) throw std::invalid_argument("Missing Paimon layout budget");
    auto backing = hooks.reserve_resident(peak);
    if (!backing) throw std::length_error("Paimon layout budget denied");
    layouts = std::allocate_shared<layout_slot[]>(
      layout_allocator<layout_slot>{std::move(backing), storage}, splits.size());
    resident = storage;
    planned.reserve(splits.size());
    // Layouts come from descriptors already in the plan. A capacity refusal
    // must not mask an invalid later descriptor. Keep the first refusal and
    // finish this same pass under the existing resident grant, without I/O.
    std::exception_ptr capacity;
    for (size_t i = 0; i < splits.size(); ++i) {
      try {
        auto const& layout = layouts[i].emplace(keyed.merge(i));
        auto const bytes   = merge_layout_host_bytes(layout);
        if (bytes < sizeof(merge_layout) || bytes > merge_layout_host_bound(*splits[i]))
          throw std::length_error("Paimon layout exceeded its bound");
        resident += bytes - sizeof(merge_layout);
        planned.push_back(whole_merge_group(splits[i]->files, layout, limits));
      } catch (merge_capacity_error const&) {
        if (!capacity) capacity = std::current_exception();
      } catch (decode_capacity_error const&) {
        if (!capacity) capacity = std::current_exception();
      }
    }
    if (capacity) std::rethrow_exception(capacity);
    keyed.merge = {};
  } else
#endif
  {
    if (!layout) planned = validate_input(splits, limits);
  }
  workload total;
  if (layout) {
    if (!packed || !hooks.available || !limits.execution_slots || !limits.preparation_depth ||
        splits.size() != 1 || layout->ends.empty() ||
        layout->ends.back() != splits.front()->files.size() ||
        route == append_split::eligibility::merge)
      throw std::invalid_argument("Invalid Paimon read layout");
    validate(*splits.front(), layout->partition_breaks);
    size_t previous = 0;
    for (auto end : layout->ends) {
      if (end <= previous) throw std::invalid_argument("Invalid Paimon segment");
      previous = end;
    }
  } else if (packed && (route != append_split::eligibility::independent_append ||
                        planned.size() != splits.size()))
    throw std::invalid_argument("Expected a complete group per Paimon pack");
  // The coordinator window counts retained host grants. Base its target
  // on balanced host work with a floor for the largest indivisible file.
  auto target = limits.host_bytes;
  if (packed && !layout)
    for (auto const& split : splits)
      for (auto const& f : split->files)
        total.add(f, route == append_split::eligibility::raw_dv);
  if (hooks.register_bounds || layout) {
    if (hooks.register_bounds && (!hooks.window || !hooks.start_group || !hooks.finish_group))
      throw std::invalid_argument("Missing Paimon startup window");
    uint64_t host = 0, device = 0;
    packed_bounds bounds;
    if (layout) {
      auto const& s      = *splits.front();
      auto const columns = s.projection().size();
      bool complete      = route == append_split::eligibility::independent_append && !hooks.range;
      bounds.device_per_host = UINT64_MAX;
      uint64_t min_file_rows = UINT64_MAX;
      uint64_t sum           = 0;
      for (auto const& f : s.files) {
        total.add(f, route == append_split::eligibility::raw_dv);
        auto g =
          next_group({&f, 1},
                     columns,
                     independent_limits(limits, f, route == append_split::eligibility::raw_dv),
                     route == append_split::eligibility::raw_dv);
        // HOST charges add across files. Every RAW/DV group pays compressed
        // bytes and two full projections (decode and delivery), but shares
        // workspace and rounding. Successful singleton admission bounds this
        // sum by g.device_bytes, including when a later claim is shortened.
        auto const linear      = g.compressed_bytes + 2 * sizeof(int64_t) * columns * g.rows;
        bounds.device_per_host = std::min(bounds.device_per_host, linear / g.host_bytes);
        min_file_rows          = std::min(min_file_rows, g.rows);
        complete &= !f.pushdown_filter;
        sum += std::min(g.host_bytes, UINT64_MAX - sum);
        host   = std::max(host, g.host_bytes);
        device = std::max(device, g.device_bytes);
      }
      // At the last gather all sorted values coexist with its still-owned
      // input. Packing can shorten only at file boundaries, and any group
      // may finish last. Count just the smallest file, once.
      if (complete)
        bounds.sort_live_rows = total.rows + std::min(min_file_rows, UINT64_MAX - total.rows);
      auto places =
        limits.execution_slots +
        std::min<uint64_t>(limits.preparation_depth, UINT64_MAX - limits.execution_slots);
      target = std::clamp(sum / places + (sum % places != 0), host, limits.host_bytes);
    } else
      for (auto const& g : planned) {
        host   = std::max(host, g.host_bytes);
        device = std::max(device, g.device_bytes);
      }
    // Adaptive groups can borrow up to the statement cap. The ledger
    // enforces live balances; the coordinator gates queued host bytes
    // separately using the estimated target above.
    auto waiting = layout ? limits.host_bytes : host;
    if (hooks.register_bounds)
      hooks.register_bounds(
        host,
        device,
        waiting > UINT64_MAX / hooks.window ? UINT64_MAX : waiting * hooks.window,
        resident,
        bounds);
  }
  auto progress = packed ? std::make_shared<append_progress>(total) : nullptr;
  gpu_ingestible::preparation_source source;
  source.bind_wakeup = std::move(bind_wakeup);
  source.coalescer   = make_append_coalescer(target);
  // Copy aliases only after resident admission. Never retain a borrowed input.
  source.try_claim = [splits = splits,
                      contract,
                      generation,
                      base_limits = limits,
                      progress,
                      layout,
                      prepared    = std::move(hooks.notify_prepared),
                      range       = hooks.range,
                      dv_capacity = hooks.dv_capacity_bytes,
                      available   = std::move(hooks.available),
                      start       = std::move(hooks.start_group),
                      finish      = std::move(hooks.finish_group),
#ifdef SIRIUS_PAIMON_MOR
                      layouts = std::move(layouts),
#endif
                      reserve = std::move(reserve),
                      resolve = std::move(resolve),
                      keyed   = std::move(keyed),
                      planned = std::move(planned),
                      index   = size_t{},
                      first   = size_t{},
                      unit    = uint64_t{}]() mutable -> gpu_ingestible::metadata_claim {
    // next() only peeks. A denied reservation must not pin the choice
    // past a concurrently returned tail.
    std::optional<append_progress::cursor> pending;
    if (progress) {
      pending = progress->next(splits);
      if (!pending) {
        if (progress->finished(splits.size())) return {};
        return scan_manager::preparation_pending{};
      }
      index = pending->index;
      first = pending->first;
    } else if (index == splits.size()) {
      return {};
    }
    auto const& split = splits.at(index);
    auto limits =
      independent_limits(base_limits,
                         split->files.at(first),
                         layout && split->admission == append_split::eligibility::raw_dv);
    group_capacity snapshot{};
    group_size charge{};
    if (progress) {
      auto files = std::span<file const>{split->files}.subspan(first, pending->width());
      if (layout) {
        snapshot = available();
        charge   = choose_group(*split, files, first, limits, snapshot, *layout, *progress);
      } else
        charge = next_group(files, split->projection().size(), limits);
    } else
      charge = planned.at(unit);
    size_t requested = charge.files, attempts = 1;
    auto recheck = [&](size_t count) {
      snapshot   = available();
      auto files = std::span<file const>{split->files}.subspan(first, count);
      if (count == 1)
        return next_group(files,
                          split->projection().size(),
                          limits,
                          split->admission == append_split::eligibility::raw_dv);
      return choose_group(*split, files, first, limits, snapshot, *layout, *progress);
    };
    auto claim = [&](group_size& g) {
#ifdef SIRIUS_PAIMON_DV
      if (keyed.scratch) {
        // The SDK calls are sequential within a unit. Reserve only their peak
        // in the same transaction as the other resources, before any I/O.
        uint64_t peak = 0;
        for (size_t i = first; i < first + g.files; ++i) {
          auto segment = layout ? layout->segment(i) : split->split_index;
          auto offset  = layout ? i - layout->start(segment) : i;
          auto bytes   = keyed.scratch(segment, offset);
          if (layout && i != first && bytes > std::min(dv_capacity, snapshot.dv_bytes)) {
            auto n = layout->prefix(first, i - first);
            g      = next_group(std::span<file const>{split->files}.subspan(first, n),
                           split->projection().size(),
                           limits,
                           true);
            // A cut may discard the descriptor that supplied the peak.
            peak = 0;
            for (size_t j = first; j < first + n; ++j) {
              auto s = layout->segment(j);
              peak   = std::max(peak, keyed.scratch(s, j - layout->start(s)));
            }
            break;
          }
          peak = std::max(peak, bytes);
        }
        g.dv_bytes = peak;
      }
#else
      (void)dv_capacity;
#endif
      return reserve(g);
    };
    auto lease = layout ? reserve_prefix(charge, attempts, claim, recheck) : claim(charge);
    if (!lease) return scan_manager::preparation_pending{};
    auto job = scan_manager::preparation_job{
      [owner = group_owner{std::move(lease), split},
       first,
       contract,
       limits,
       charge,
       range,
       resolve,
       generation,
       start,
       finish,
       prepared,
#ifdef SIRIUS_PAIMON_MOR
       merge_slot =
         layouts ? std::shared_ptr<merge_layout const>{layouts, &layouts[index].value()} : nullptr,
#endif
       keyed,
       layout,
       snapshot,
       requested,
       attempts,
       progress,
       index,
       unit](scan_manager::preparation_stop_token stop) mutable -> std::unique_ptr<scan_info> {
        auto begin              = std::chrono::steady_clock::now();
        auto group              = prepare_reserved(std::move(owner),
                                      first,
                                      contract,
                                      limits,
                                      charge,
                                      resolve,
                                      stop,
                                      bool(progress),
                                      layout.get(),
                                      range);
        group->available        = snapshot;
        group->requested_files  = requested;
        group->reserve_attempts = attempts;
#ifdef SIRIUS_PAIMON_MOR
        group->merge_plan = std::move(merge_slot);
#endif
#ifdef SIRIUS_PAIMON_DV
        if (keyed.read) {
          try {
            group->deletions = keyed.read(*group, stop);
            check_stop(stop);
            if (group->deletions.size() != group->charge.files)
              throw std::invalid_argument("Missing Paimon DV decision");
            fit_dv_selection(*group, limits.workspace_bytes, stop);
          } catch (query_interrupted const&) {
            // The DV reader sees only a stop_token. Restore normal early
            // completion for the coordinator without hiding real read errors.
            if (stop.reason() == scan_manager::stop_reason::normal_eos) check_stop(stop);
            throw;
          }
          if (prepared) prepared(group->lease);
          check_stop(stop);
        }
#else
        (void)keyed;
#endif
        group->prepare_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        group->start_group  = start;
        group->finish_group = finish;
        group->generation   = generation;
        group->unit         = unit;
        if (progress) {
          check_stop(stop);
          auto tail = workload::of(charge);
          tail.subtract(workload::of(group->charge));
          group->confirm_pack = [progress,
                                 index,
                                 first,
                                 end = first + charge.files,
                                 tail,
                                 chunks     = group->projected_chunks,
                                 schema_cut = std::string_view{group->shrink} == "schema"] {
            progress->publish({index, first, end}, tail, chunks, schema_cut);
          };
        }
        if (!group->timings.empty()) {
          auto ready = now_ns();
          for (auto& t : group->timings) {
            t.begin = std::chrono::duration_cast<ns>(begin.time_since_epoch()).count();
            t.ready = ready;
          }
        }
        return std::make_unique<scheduled_group>(std::move(group));
      }};
    ++unit;
    if (progress) {
      progress->claimed(*pending, workload::of(charge));
      return job;
    }
    first += charge.files;
    if (first == split->files.size()) {
      ++index;
      first = 0;
    }
    return job;
  };
  return source;
}

gpu_ingestible::preparation_source make_append_source(
  std::vector<std::shared_ptr<append_split const>> const& splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  keyed_read keyed,
  group_hooks hooks)
{
  return make_source(splits,
                     contract,
                     generation,
                     limits,
                     std::move(reserve),
                     std::move(bind_wakeup),
                     std::move(resolve),
                     std::move(keyed),
                     false,
                     std::move(hooks));
}

gpu_ingestible::preparation_source make_packed_append_source(
  std::vector<std::shared_ptr<append_split const>> const& splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  group_hooks hooks,
  keyed_read keyed,
  std::shared_ptr<read_layout const> layout)
{
  return make_source(splits,
                     contract,
                     generation,
                     limits,
                     std::move(reserve),
                     std::move(bind_wakeup),
                     std::move(resolve),
                     std::move(keyed),
                     true,
                     std::move(hooks),
                     std::move(layout));
}

std::unique_ptr<decoded_group> decode_scheduled(scan_info const& input,
                                                scan_contract_id contract,
                                                uint64_t generation,
                                                ::cuda::stream_ref stream,
                                                ::cuda::mr::device_resource_ref mr,
                                                scan_manager::preparation_stop_token stop,
                                                append_split const* expected,
                                                running_group* running)
{
  auto const* batch = dynamic_cast<scheduled_group const*>(&input);
  if (!batch || !batch->matches(contract, generation))
    throw std::invalid_argument("Wrong Paimon append binding");
  check_stop(stop);
  auto group = batch->take();
  if ((expected || group->split->admission != append_split::eligibility::independent_append) &&
      group->split.get() != expected)
    throw std::invalid_argument("Paimon group not from bound plan");
  running_group local;
  if (group->start_group) {
    auto& guard = running ? *running : local;
    if (guard.lease || !group->finish_group) throw std::logic_error("Invalid Paimon running state");
    guard.finish = std::move(group->finish_group);
    check_stop(stop);
    group->start_group(group->lease);
    guard.lease = group->lease;
  }
  auto result = decode(std::move(group), stream, mr, stop);
  if (result->source().split->admission == append_split::eligibility::independent_append)
    batch->publish_raw_decoded_rows(result->num_rows());
  return result;
}

// Keep partial outputs and scalars under the same stream retirement guard
// as the decoded buffers, including cancellation and allocation failures.
struct decoded_group::assembly {
  std::vector<std::unique_ptr<cudf::column>> decoded, output;
  std::vector<cudf::numeric_scalar<int64_t>> scalars;
  cudf::ast::tree filter_tree;
  std::deque<cudf::numeric_scalar<int64_t>> filter_i64;
  std::deque<cudf::fixed_point_scalar<numeric::decimal64>> filter_dec64;
};
decoded_group::~decoded_group() = default;

namespace {
std::unordered_map<int32_t, std::string> build_reader_filter_columns(prepared_group const& data,
                                                                     file_mapping const& mapping)
{
  std::unordered_map<int32_t, std::string> out;
  auto const& opt_names = data.options.get_column_names();
  if (!opt_names || opt_names->empty() || data.sources.empty() || !data.sources.front().metadata)
    return out;
  auto const& schema = data.sources.front().metadata->schema;
  auto is_int64_read = [&](std::string const& name) {
    if (std::ranges::find(*opt_names, name) == opt_names->end()) return false;
    for (size_t i = 1; i < schema.size(); ++i)
      if (schema[i].name == name) return schema[i].type == pq::Type::INT64;
    return false;
  };
  if (!mapping.empty()) {
    for (auto slot : data.order) {
      if (auto const* writer = std::get_if<field>(&mapping[slot].from)) {
        if (is_int64_read(writer->name)) out.emplace(mapping[slot].target.id, writer->name);
      }
    }
  } else {
    for (auto const& f : data.split->projection()) {
      if (!f.signed_byte && is_int64_read(f.name)) out.emplace(f.id, f.name);
    }
  }
  return out;
}

cudf::ast::expression const* build_cudf_reader_filter(
  filter_node const& node,
  std::unordered_map<int32_t, std::string> const& cols,
  cudf::ast::tree& filter_tree,
  std::deque<cudf::numeric_scalar<int64_t>>& filter_i64,
  std::deque<cudf::fixed_point_scalar<numeric::decimal64>>& filter_dec64,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref scratch_mr)
{
  using op       = filter_node::op;
  using lit_kind = filter_literal::kind;
  using ast_op   = cudf::ast::ast_operator;
  if (node.operation == op::and_op || node.operation == op::or_op) {
    // An AND can retain useful siblings of an unsupported OR. Discard that
    // entire OR before allocating its first scalar on the stream resource.
    if (node.operation == op::or_op && !reader_literals(node, cols)) return nullptr;
    cudf::ast::expression const* acc = nullptr;
    // SQL TRUE OR NULL must survive the reader. A residual cannot recover lost rows.
    auto const comb = node.operation == op::and_op ? ast_op::LOGICAL_AND : ast_op::NULL_LOGICAL_OR;
    for (auto const& child : node.children) {
      auto const* sub = build_cudf_reader_filter(
        child, cols, filter_tree, filter_i64, filter_dec64, stream, scratch_mr);
      if (!sub) {
        if (node.operation == op::or_op) return nullptr;
        continue;
      }
      acc = acc ? &filter_tree.emplace<cudf::ast::operation>(comb, *acc, *sub) : sub;
    }
    return acc;
  }
  // Null checks are unsafe for cuDF's stats-filter AST rewriter; row-group
  // null_count pruning already ran in prepare_reserved and the SQL residual
  // evaluates the exact predicate post-scan.
  if (node.operation == op::is_null || node.operation == op::is_not_null) return nullptr;
  auto const it = cols.find(node.field_id);
  if (it == cols.end() || node.literals.empty()) return nullptr;
  auto const& col_ref = filter_tree.emplace<cudf::ast::column_name_reference>(it->second);
  auto make_lit       = [&](filter_literal const& lit) -> cudf::ast::expression const& {
    if (lit.type == lit_kind::bigint) {
      auto& s = filter_i64.emplace_back(lit.unscaled, true, stream, scratch_mr);
      return filter_tree.emplace<cudf::ast::literal>(s);
    }
    auto& s =
      filter_dec64.emplace_back(lit.unscaled, numeric::scale_type{-2}, true, stream, scratch_mr);
    return filter_tree.emplace<cudf::ast::literal>(s);
  };
  if (node.operation == op::in_list || node.operation == op::not_in_list) {
    auto const cmp_op  = node.operation == op::in_list ? ast_op::EQUAL : ast_op::NOT_EQUAL;
    auto const comb_op = node.operation == op::in_list ? ast_op::LOGICAL_OR : ast_op::LOGICAL_AND;
    cudf::ast::expression const* acc = nullptr;
    for (auto const& lit : node.literals) {
      auto const& term = filter_tree.emplace<cudf::ast::operation>(cmp_op, col_ref, make_lit(lit));
      acc = acc ? &filter_tree.emplace<cudf::ast::operation>(comb_op, *acc, term) : &term;
    }
    return acc;
  }
  ast_op cmp_op{};
  switch (node.operation) {
    case op::equal: cmp_op = ast_op::EQUAL; break;
    case op::not_equal: cmp_op = ast_op::NOT_EQUAL; break;
    case op::less_than: cmp_op = ast_op::LESS; break;
    case op::less_or_equal: cmp_op = ast_op::LESS_EQUAL; break;
    case op::greater_than: cmp_op = ast_op::GREATER; break;
    case op::greater_or_equal: cmp_op = ast_op::GREATER_EQUAL; break;
    default: return nullptr;
  }
  return &filter_tree.emplace<cudf::ast::operation>(
    cmp_op, col_ref, make_lit(node.literals.front()));
}
}  // namespace

static cudf::data_type column_type(field const& f)
{
  return f.precision ? cudf::data_type{cudf::type_id::DECIMAL64, -f.scale}
                     : cudf::data_type{f.signed_byte ? cudf::type_id::INT8 : cudf::type_id::INT64};
}

decoded_group::decoded_group(std::unique_ptr<prepared_group> group,
                             ::cuda::mr::device_resource_ref mr)
  : input(std::move(group)),
    device(cuda::mr::any_resource<cuda::mr::device_accessible>{mr}, input->read_buffer_limit())
{
}
std::unique_ptr<decoded_group> decode(std::unique_ptr<prepared_group> group,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr,
                                      scan_manager::preparation_stop_token stop)
{
  check_stop(stop);
  if (!group || !group->lease || !group->split || group->sources.empty()
#ifdef SIRIUS_PAIMON_DV
      || (group->split->admission == append_split::eligibility::raw_dv &&
          group->deletions.size() != group->sources.size())
#endif
  )
    throw std::invalid_argument("Missing Paimon group");
  auto result      = std::unique_ptr<decoded_group>(new decoded_group(std::move(group), mr));
  auto const& data = *result->input;
  std::vector<std::vector<cudf::io::text::byte_range_info>> ranges;
  ranges.reserve(data.sources.size());
  // An empty selection must never reach a reader as "all row groups".
  // Keep original owners and file indices intact through stream retirement.
  std::vector<parquet_source> active;
  bool const mixed =
    data.selected_rows && data.selected_rows != data.charge.rows &&
    std::ranges::any_of(data.sources, [](auto const& s) { return s.row_group_indices.empty(); });
  if (mixed) active.reserve(data.sources.size());
  for (size_t i = 0; i < data.sources.size(); ++i) {
    if (mixed) {
      if (data.sources[i].row_group_indices.empty()) continue;
      active.push_back(data.sources[i]);
    }
    ranges.push_back(data.fadvise_hints()[i].ranges);
  }
  check_stop(stop);
  auto unjoined                = detail::prepare_unjoined_failure();
  auto trace                   = std::getenv("SIRIUS_PAIMON_TRACE");
  auto metrics                 = trace && *trace ? &result->input->metrics : nullptr;
  auto const& first_input_file = data.split->files.at(data.first_file);
  auto const& mapping          = first_input_file.mapping;
  auto resource                = ::cuda::mr::device_resource_ref{result->device};
  bool has_reader_filter       = false;
  try {
    if (!data.selected_rows) {
      if (metrics) metrics->decode_begin = parquet_read_metrics::clock::now();
      std::vector<std::unique_ptr<cudf::column>> empty;
      for (auto const& f : data.split->projection())
        empty.push_back(cudf::make_empty_column(column_type(f)));
      result->columns = std::make_unique<cudf::table>(std::move(empty));
    } else if (mapping.empty() || !data.order.empty()) {
      auto local_options = data.options;
      if (data.split->admission == append_split::eligibility::independent_append &&
          first_input_file.pushdown_filter.has_value()) {
        auto const filter_cols = build_reader_filter_columns(data, mapping);
        auto const literals    = reader_literals(*first_input_file.pushdown_filter, filter_cols);
        if (literals && literals <= max_reader_literals) {
          if (!result->pending) result->pending = std::make_unique<decoded_group::assembly>();
          if (auto const* root =
                build_cudf_reader_filter(*first_input_file.pushdown_filter,
                                         filter_cols,
                                         result->pending->filter_tree,
                                         result->pending->filter_i64,
                                         result->pending->filter_dec64,
                                         stream,
                                         cudf::get_current_device_resource_ref())) {
            local_options.set_filter(*root);
            has_reader_filter = true;
          }
        }
      }
      result->columns = materialize_parquet_profiled(mixed ? active : data.sources,
                                                     local_options,
                                                     ranges,
                                                     stream,
                                                     resource,
                                                     metrics,
                                                     stop.token());
      if (!result->columns) throw std::runtime_error("Missing Paimon decoded table");
    }
    if (data.selected_rows && !mapping.empty()) {
      if (!result->pending) result->pending = std::make_unique<decoded_group::assembly>();
      auto& work          = *result->pending;
      auto const out_rows = result->columns ? static_cast<int64_t>(result->columns->num_rows())
                                            : static_cast<int64_t>(data.selected_rows);
      work.scalars.reserve(data.split->partition.size());
      if (result->columns) work.decoded = result->columns->release();
      auto constant = [&](field const& f, std::optional<int64_t> value, int64_t rows) {
        if (!value)
          return cudf::make_fixed_width_column(
            column_type(f), rows, cudf::mask_state::ALL_NULL, stream, resource);
        auto& scalar = work.scalars.emplace_back(*value, true, stream, resource);
        return cudf::make_column_from_scalar(scalar, rows, stream, resource);
      };
      // With only constants, assembly is the first GPU submission.
      if (metrics && data.order.empty()) metrics->decode_begin = parquet_read_metrics::clock::now();
      assemble_columns(mapping, data.order, work.decoded, work.output, out_rows, constant, [&] {
        check_stop(stop);
      });
    }
    detail::check_read_checkpoint(detail::read_checkpoint::BATCH);
  } catch (...) {
    detail::retire_reads(result, stream, unjoined);
    throw;
  }
  detail::retire_reads(result, stream, unjoined);
  if (result->pending) {
    if (data.selected_rows && !mapping.empty()) {
      result->columns = std::make_unique<cudf::table>(std::move(result->pending->output));
    }
    result->pending.reset();
  }
  if (metrics) metrics->retired = parquet_read_metrics::clock::now();
  check_stop(stop);
  // Bulk registration can change after preparation. Let materialize_parquet
  // choose the route once. Once all reads are joined, neither route may
  // retain the space reserved for compressed chunks as part of its output.
  if (data.buffer_limit < data.charge.compressed_bytes ||
      result->device.get_allocated_bytes() > data.buffer_limit - data.charge.compressed_bytes)
    throw rmm::out_of_memory{"Paimon output exceeds group grant"};
  auto const fields = data.split->projection();
  bool const rows_ok =
    result->columns &&
    (has_reader_filter
       ? (result->columns->num_rows() >= 0 &&
          static_cast<uint64_t>(result->columns->num_rows()) <= data.selected_rows)
       : (result->columns->num_rows() == static_cast<cudf::size_type>(data.selected_rows)));
  if (!rows_ok || result->columns->num_columns() != static_cast<cudf::size_type>(fields.size()))
    throw std::runtime_error("Paimon decoded shape mismatch");
  auto view = result->columns->view();
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto const& f = fields[i];
    auto type     = column_type(f);
    if (view.column(i).type() != type || (!f.nullable && view.column(i).has_nulls()))
      throw std::runtime_error("Paimon decoded type or nullability mismatch");
  }
  return result;
}
}  // namespace sirius::op::scan::paimon_parquet
