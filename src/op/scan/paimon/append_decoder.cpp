// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_decoder.hpp"

#include "io/path_utils.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/parquet_metadata.hpp"

#include <cstring>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
namespace pq = cudf::io::parquet;
void check_stop(scan_manager::preparation_stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
}

void check_field(pq::SchemaElement const& column, field const& f)
{
  auto const& logical = column.logical_type;
  auto const& legacy  = column.converted_type;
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

void check_schema(parquet_metadata const& proof, append_split const& split)
{
  auto const& crypto = proof.encryption_evidence;
  auto const& schema = proof.file_metadata()->schema;
  if (!crypto.complete || crypto.footer_encrypted || crypto.columns_encrypted ||
      schema.size() < 2 || schema[0].num_children != static_cast<int>(schema.size() - 1))
    throw std::invalid_argument("Expected flat plaintext Paimon Parquet");
  if (split.binding == append_split::mapping::same_schema_names &&
      split.fields.size() != schema.size() - 1)
    throw std::invalid_argument("Name binding requires the complete Paimon schema");
  std::unordered_set<int32_t> ids;
  std::unordered_set<std::string_view> names;
  for (std::size_t i = 1; i < schema.size(); ++i) {
    auto const& column = schema[i];
    if (column.field_id.has_value() != (split.binding == append_split::mapping::field_ids) ||
        (column.field_id && !ids.insert(*column.field_id).second) ||
        !names.insert(column.name).second || column.num_children != 0 ||
        column.repetition_type == pq::FieldRepetitionType::REPEATED)
      throw std::invalid_argument("Ambiguous or nested Paimon Parquet schema");
  }
  for (auto const& f : split.fields) {
    auto it = std::find_if(
      schema.begin() + 1, schema.end(), [&](auto const& c) { return c.name == f.name; });
    if (it == schema.end()) throw std::invalid_argument("Missing Paimon column");
    check_field(*it, f);
    auto idx = static_cast<std::size_t>(it - schema.begin());
    if (idx >= proof.original_required_fields.size() ||
        bool(proof.original_required_fields[idx]) == f.nullable)
      throw std::invalid_argument("Paimon nullability mismatch");
  }
}

void check_footer_size(cucascade::io::datasource& source, file const& f, uint64_t limit)
{
  uint8_t tail[8];
  if (source.size() != static_cast<std::size_t>(f.file_size) ||
      source.host_read(f.file_size - 8, 8, tail) != 8 || std::memcmp(tail + 4, "PAR1", 4))
    throw std::runtime_error("Paimon file size or trailer mismatch");
  uint32_t bytes{};
  std::memcpy(&bytes, tail, 4);
  if (!bytes || bytes > f.file_size - 12) throw std::runtime_error("Invalid Parquet footer extent");
  if (bytes > limit) throw std::length_error("Paimon footer exceeds grant");
}
}  // namespace

prepared_group::prepared_group(group_owner owner, std::vector<fadvise_entry> hints)
  : group_owner(std::move(owner)), scan_info(std::move(hints))
{
}
std::size_t prepared_group::estimated_bytes() const noexcept
{
  return charge.rows * 8 * split->projection_count.value_or(split->fields.size());
}

std::unique_ptr<prepared_group> prepare(std::shared_ptr<append_split const> split,
                                        std::size_t first_file,
                                        scan_contract_id contract,
                                        group_limits limits,
                                        reserve_group const& reserve,
                                        io::ioctx_resolver const& resolve,
                                        scan_manager::preparation_stop_token stop)
{
  check_stop(stop);
  if (!split || !contract || first_file >= split->files.size())
    throw std::invalid_argument("Invalid Paimon split");
  validate(*split);
  auto const files  = std::span<file const>{split->files}.subspan(first_file);
  auto const charge = next_group(files, split->projection().size(), limits);
  auto lease        = reserve(charge);
  if (!lease)
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
  auto domain = std::make_shared<lineage_domain>();
  std::vector<std::string> names;
  for (auto const& f : split->projection())
    names.push_back(f.name);
  auto options = cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build();
  options.set_column_names(names);
  std::vector<parquet_source> sources;
  std::vector<scan_info::fadvise_entry> hints;
  for (auto const& f : files.first(charge.files)) {
    check_stop(stop);
    auto ctx = resolve(f.path);
    check_stop(stop);
    auto& src = sources.emplace_back();
    src.datasource =
      io::open_datasource(std::move(ctx), f.path, cucascade::io::open_hint::parquet_footer_probe);
    if (!src.datasource) throw std::runtime_error("Cannot open Paimon file");
    check_stop(stop);
    check_footer_size(*src.datasource, f, limits.footer_bytes_per_file);
    check_stop(stop);
    auto proof = resolve_parquet_metadata_with_identity(
      *src.datasource, contract, f.path, options, nullptr, stop.token());
    check_stop(stop);
    if (proof.identity != src.datasource->get_io_object().identity_cache_key() ||
        proof.artifact->footer_byte_len() > limits.footer_bytes_per_file)
      throw std::runtime_error("Paimon footer identity or extent changed");
    check_schema(*proof.artifact, *split);
    src.metadata   = proof.artifact->file_metadata();
    int64_t offset = 0;
    for (auto const& rg : src.metadata->row_groups) {
      check_stop(stop);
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
      }
      src.row_group_indices.push_back(static_cast<cudf::size_type>(src.row_group_indices.size()));
      domain->file_runs.push_back({domain->files.size(), offset, rg.num_rows});
      offset += rg.num_rows;
    }
    if (offset != f.row_count || src.metadata->num_rows != offset)
      throw std::runtime_error("Paimon row count mismatch");
    domain->files.push_back({f.path, offset});
    auto ranges   = column_chunk_ranges(*src.metadata, options, src.row_group_indices);
    uint64_t left = f.file_size;
    for (auto const& range : ranges) {
      if (range.offset() > uint64_t(f.file_size) ||
          range.size() > uint64_t(f.file_size) - range.offset() || range.size() > left)
        throw std::runtime_error("Paimon byte range outside file");
      left -= range.size();
    }
    if (ranges.empty()) throw std::runtime_error("Missing Paimon column ranges");
    // Cached uring prefetches can pin file descriptors beyond the group grant.
    // Keep the validated datasource for demand reads, without scheduling read ahead.
    if (src.datasource->io_ctx()->type() == cucascade::io::io_context_type::uring) ranges.clear();
    hints.push_back({src.datasource, std::move(ranges)});
  }
  require_same_parquet_schema(sources);
  check_stop(stop);
  // Retain the local grant until the local sources unwind, including if
  // allocation or construction of scan_info throws.
  auto result =
    std::make_unique<prepared_group>(group_owner{lease, std::move(split)}, std::move(hints));
  result->set_contract_payload(contract, {}, {});
  result->first_file = first_file;
  result->charge     = charge;
  result->sources    = std::move(sources);
  result->options    = std::move(options);
  result->positions  = row_lineage{row_position_state::identity, std::move(domain)};
  result->positions.validate(charge.rows);
  return result;
}

decoded_group::decoded_group(std::unique_ptr<prepared_group> group,
                             rmm::device_async_resource_ref mr)
  : input(std::move(group)),
    device(cuda::mr::any_resource<cuda::mr::device_accessible>{mr}, input->charge.device_bytes)
{
}
std::unique_ptr<decoded_group> decode(std::unique_ptr<prepared_group> group,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr,
                                      scan_manager::preparation_stop_token stop)
{
  check_stop(stop);
  if (!group || !group->lease || group->sources.empty())
    throw std::invalid_argument("Missing Paimon group");
  auto result      = std::unique_ptr<decoded_group>(new decoded_group(std::move(group), mr));
  auto const& data = *result->input;
  std::vector<std::vector<cudf::io::text::byte_range_info>> ranges;
  for (auto const& h : data.fadvise_hints())
    ranges.push_back(h.ranges);
  check_stop(stop);
  auto unjoined = detail::prepare_unjoined_failure();
  try {
    result->columns = materialize_parquet(
      data.sources, data.options, ranges, stream, rmm::device_async_resource_ref{result->device});
    detail::check_read_checkpoint(detail::read_checkpoint::BATCH);
  } catch (...) {
    detail::retire_reads(result, stream, unjoined);
    throw;
  }
  detail::retire_reads(result, stream, unjoined);
  check_stop(stop);
  auto const fields = data.split->projection();
  if (!result->columns ||
      result->columns->num_rows() != static_cast<cudf::size_type>(data.charge.rows) ||
      result->columns->num_columns() != static_cast<cudf::size_type>(fields.size()))
    throw std::runtime_error("Paimon decoded shape mismatch");
  auto view = result->columns->view();
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto const& f = fields[i];
    auto type     = f.precision ? cudf::data_type{cudf::type_id::DECIMAL64, -f.scale}
                                : cudf::data_type{cudf::type_id::INT64};
    if (view.column(i).type() != type || (!f.nullable && view.column(i).has_nulls()))
      throw std::runtime_error("Paimon decoded type or nullability mismatch");
  }
  return result;
}
}  // namespace sirius::op::scan::paimon_parquet
