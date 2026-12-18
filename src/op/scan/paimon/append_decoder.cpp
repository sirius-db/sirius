// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_decoder.hpp"

#include "io/path_utils.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_source.hpp"
#include "op/scan/parquet_metadata.hpp"

#include <algorithm>
#include <atomic>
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

namespace {
std::unique_ptr<prepared_group> prepare_reserved(group_owner owner,
                                                 std::size_t first_file,
                                                 scan_contract_id contract,
                                                 group_limits limits,
                                                 group_size charge,
                                                 io::ioctx_resolver const& resolve,
                                                 scan_manager::preparation_stop_token stop)
{
  check_stop(stop);
  auto const& split = owner.split;
  auto const files  = std::span<file const>{split->files}.subspan(first_file);
  auto domain       = std::make_shared<lineage_domain>();
  std::vector<std::string> names;
  for (auto const& f : split->projection())
    names.push_back(f.name);
  auto options = cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build();
  options.set_column_names(names);
  // Bound the sum across all projected chunks, files and row groups.
  // This is a footer admission check, not a cap on cuDF's internal scratch.
  auto workspace_left = limits.workspace_bytes;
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
        if (std::find(names.begin(), names.end(), field.name) != names.end()) {
          if (col.total_uncompressed_size <= 0)
            throw std::invalid_argument("Invalid Paimon uncompressed chunk size");
          auto const bytes = static_cast<uint64_t>(col.total_uncompressed_size);
          if (bytes > workspace_left)
            throw std::length_error("Paimon projected chunks exceed decode workspace");
          workspace_left -= bytes;
        }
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
  auto result = std::make_unique<prepared_group>(group_owner{owner.lease, std::move(owner.split)},
                                                 std::move(hints));
  result->set_contract_payload(contract, {}, {});
  result->first_file   = first_file;
  result->charge       = charge;
  result->buffer_limit = charge.device_bytes - limits.workspace_bytes;
  result->sources      = std::move(sources);
  result->options      = std::move(options);
  result->positions    = row_lineage{row_position_state::identity, std::move(domain)};
  result->positions.validate(charge.rows);
  return result;
}

// A scheduled input never lends a datasource to speculative readahead.
// Forward the whole prepared group once, keeping the scheduler's byte
// estimates stable even after the task has taken the files and grant.
class scheduled_group final : public scan_info {
 public:
  explicit scheduled_group(std::unique_ptr<prepared_group> value)
    : host_(value->preparation_bytes()),
      decoded_(value->estimated_bytes()),
      issued_contract_(value->contract_id()),
      generation_(value->generation),
      value_(std::move(value))
  {
    set_contract_payload(issued_contract_, {}, {});
  }
  bool matches(scan_contract_id contract, uint64_t generation) const
  {
    return generation == generation_ && contract == issued_contract_ && contract_id() == contract &&
           certificates().empty() && dependencies().empty();
  }
  size_t preparation_bytes() const noexcept override { return host_; }
  size_t estimated_bytes() const noexcept override { return decoded_; }
  std::unique_ptr<prepared_group> take() const
  {
    if (taken_.test_and_set()) throw std::logic_error("Paimon group already consumed");
    return std::move(value_);
  }

 private:
  size_t host_, decoded_;
  const scan_contract_id issued_contract_;
  const uint64_t generation_;
  mutable std::atomic_flag taken_{};
  mutable std::unique_ptr<prepared_group> value_;
};

class append_coalescer final : public batch_coalescer {
 public:
  append_coalescer(size_t bytes, std::shared_ptr<std::atomic_bool> busy)
    : bytes_(bytes), busy_(std::move(busy))
  {
  }
  bool asynchronous_preparation() const noexcept override { return true; }
  size_t target_batch_bytes() const noexcept override { return bytes_; }
  cursor_step advance(scan_info& input, size_t&, size_t) override
  {
    auto batch = std::make_unique<scheduled_group>(dynamic_cast<scheduled_group&>(input).take());
    // One metadata job at a time preserves plan order. Publication can now
    // overlap the next job, subject to the coordinator window and query budget.
    *busy_ = false;
    return {std::move(batch), true};
  }
  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info>) override
  {
    throw std::logic_error("Paimon append requires bounded coalescing");
  }
  std::vector<std::unique_ptr<scan_info>> flush() override { return {}; }

 private:
  size_t bytes_;
  std::shared_ptr<std::atomic_bool> busy_;
};
}  // namespace

std::unique_ptr<prepared_group> testing::prepare(std::shared_ptr<append_split const> split,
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
  return prepare_reserved(
    {std::move(lease), std::move(split)}, first_file, contract, limits, charge, resolve, stop);
}

gpu_ingestible::preparation_source make_append_source(
  std::vector<std::shared_ptr<append_split const>> splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve)
{
  if (!contract || !generation || !reserve || !bind_wakeup || !resolve)
    throw std::invalid_argument("Invalid Paimon append source");
  validate_input(splits, limits);
  auto busy = std::make_shared<std::atomic_bool>(false);
  gpu_ingestible::preparation_source source;
  source.bind_wakeup = std::move(bind_wakeup);
  source.coalescer   = std::make_unique<append_coalescer>(limits.host_bytes, busy);
  source.try_claim   = [splits = std::move(splits),
                      contract,
                      generation,
                      limits,
                      busy,
                      reserve = std::move(reserve),
                      resolve = std::move(resolve),
                      index   = size_t{},
                      first   = size_t{},
                      unit    = uint64_t{}]() mutable -> gpu_ingestible::metadata_claim {
    if (index == splits.size()) return {};
    if (*busy) return scan_manager::preparation_pending{};
    auto const& split = splits[index];
    auto files        = std::span<file const>{split->files}.subspan(first);
    auto charge       = next_group(files, split->projection().size(), limits);
    auto lease        = reserve(charge);
    if (!lease) return scan_manager::preparation_pending{};
    auto job =
      scan_manager::preparation_job{[owner = group_owner{std::move(lease), split},
                                     first,
                                     contract,
                                     limits,
                                     charge,
                                     resolve,
                                     generation,
                                     unit](scan_manager::preparation_stop_token stop) mutable {
        auto group =
          prepare_reserved(std::move(owner), first, contract, limits, charge, resolve, stop);
        group->generation = generation;
        group->unit       = unit;
        return std::make_unique<scheduled_group>(std::move(group));
      }};
    *busy = true;
    ++unit;
    first += charge.files;
    if (first == split->files.size()) {
      ++index;
      first = 0;
    }
    return job;
  };
  return source;
}

std::unique_ptr<decoded_group> decode_scheduled(scan_info const& input,
                                                scan_contract_id contract,
                                                uint64_t generation,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                scan_manager::preparation_stop_token stop)
{
  auto const* batch = dynamic_cast<scheduled_group const*>(&input);
  if (!batch || !batch->matches(contract, generation))
    throw std::invalid_argument("Wrong Paimon append binding");
  return decode(batch->take(), stream, mr, stop);
}

decoded_group::decoded_group(std::unique_ptr<prepared_group> group,
                             rmm::device_async_resource_ref mr)
  : input(std::move(group)),
    device(cuda::mr::any_resource<cuda::mr::device_accessible>{mr}, input->buffer_limit)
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
  // Bulk registration can change after preparation. Let materialize_parquet
  // choose the route once. Once all reads are joined, neither route may
  // retain the space reserved for compressed chunks as part of its output.
  if (data.buffer_limit < data.charge.compressed_bytes ||
      result->device.get_allocated_bytes() > data.buffer_limit - data.charge.compressed_bytes)
    throw rmm::out_of_memory{"Paimon output exceeds group grant"};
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
