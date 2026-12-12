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

#include "op/scan/table_scan/bound_read_view.hpp"

#include "exec/stream_plan_bindings.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/generator/generate_function.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "sirius_registration.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/duck_table_entry.hpp>
#include <duckdb/common/multi_file/multi_file_list.hpp>
#include <duckdb/common/multi_file/multi_file_reader.hpp>
#include <duckdb/common/multi_file/multi_file_states.hpp>
#include <duckdb/common/multi_file/table_function_multi_file.hpp>
#include <duckdb/common/serializer/binary_deserializer.hpp>
#include <duckdb/common/serializer/binary_serializer.hpp>
#include <duckdb/common/serializer/memory_stream.hpp>
#include <duckdb/common/types/hash.hpp>
#include <duckdb/execution/operator/scan/physical_table_scan.hpp>
#include <duckdb/function/table/table_scan.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/storage/storage_manager.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <parquet_crypto.hpp>
#include <parquet_multi_file_info.hpp>
#include <parquet_reader.hpp>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace sirius::op::scan {
namespace {
void decimal(std::string& out, uint64_t value)
{
  char buffer[std::numeric_limits<uint64_t>::digits10 + 1];
  auto const [end, error] = std::to_chars(std::begin(buffer), std::end(buffer), value);
  if (error != std::errc{}) throw std::runtime_error("read-view integer encoding failed");
  out.append(buffer, end);
}

std::size_t decimal_digits(std::size_t value)
{
  std::size_t result = 1;
  while (value >= 10) {
    value /= 10;
    ++result;
  }
  return result;
}

void append(std::string& out, char tag, std::string_view value)
{
  out += tag;
  decimal(out, value.size());
  out += ':';
  out.append(value);
}
void number(std::string& out, uint64_t value)
{
  char buffer[std::numeric_limits<uint64_t>::digits10 + 1];
  auto const [end, error] = std::to_chars(std::begin(buffer), std::end(buffer), value);
  if (error != std::errc{}) throw std::runtime_error("read-view integer encoding failed");
  out += 'u';
  decimal(out, static_cast<uint64_t>(end - buffer));
  out += ':';
  out.append(buffer, end);
}

void boolean(std::string& out, bool value) { append(out, 'b', value ? "1" : "0"); }

// Hashes the canonical, length-delimited encoding of the spec, so the result depends only on
// the spec's values. Doubles contribute their bit pattern.
uint64_t generator_spec_hash(generator::generator_spec const& spec)
{
  auto real = [](std::string& out, double value) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    number(out, bits);
  };
  std::string text;
  append(text, 'v', "sirius.generate.spec.1");
  number(text, spec.num_batches);
  number(text, spec.rows_per_batch);
  number(text, spec.seed);
  number(text, spec.columns.size());
  for (auto const& column : spec.columns) {
    append(text, 's', column.name);
    number(text, static_cast<uint8_t>(column.type));
    number(text, static_cast<uint8_t>(column.dist));
    real(text, column.p1);
    real(text, column.p2);
    real(text, column.cardinality);
    real(text, column.null_fraction);
  }
  return duckdb::Hash(text.data(), text.size());
}

template <typename MAP, typename VALUE>
void append_sorted_map(std::string& out, MAP const& map, VALUE&& encode_value)
{
  using mapped_type = std::remove_cvref_t<decltype(map.begin()->second)>;
  std::vector<std::pair<std::string, mapped_type const*>> entries;
  entries.reserve(map.size());
  for (auto const& [key, value] : map) {
    if constexpr (std::is_same_v<typename MAP::key_type, duckdb::Identifier>) {
      entries.emplace_back(key.GetIdentifierName(), &value);
    } else {
      entries.emplace_back(key, &value);
    }
  }
  std::sort(
    entries.begin(), entries.end(), [](auto const& a, auto const& b) { return a.first < b.first; });
  number(out, entries.size());
  for (auto const& [key, value] : entries) {
    append(out, 'k', key);
    encode_value(out, *value);
  }
}

void append_multi_file_options(std::string& out, duckdb::MultiFileOptions const& options)
{
  boolean(out, options.filename);
  boolean(out, options.hive_partitioning);
  boolean(out, options.auto_detect_hive_partitioning);
  boolean(out, options.union_by_name);
  boolean(out, options.hive_types_autocast);
  boolean(out, options.allow_empty);
  number(out, options.maximum_sample_files);
  boolean(out, options.sampled_schema_is_union);
  boolean(out, options.file_row_number);
  duckdb::MemoryStream schema;
  duckdb::BinarySerializer serializer(schema);
  serializer.Begin();
  serializer.WriteProperty(100, "schema", options.schema);
  serializer.End();
  append(out,
         's',
         std::string_view(reinterpret_cast<char const*>(schema.GetData()), schema.GetPosition()));
  number(out, static_cast<uint8_t>(options.mapping));
  append(out, 's', options.filename_column);
  append_sorted_map(out, options.hive_types_schema, [](std::string& target, auto const& value) {
    append(target, 't', value.ToString());
  });
  append_sorted_map(out, options.custom_options, [](std::string& target, auto const& value) {
    append(target, 'v', canonical_value_text(value));
  });
}

// ParquetEncryptionConfig deliberately exposes its contents only through DuckDB's public
// serializer. Capture that small schema structurally so the unordered column-key map can be
// sorted before it becomes identity text.
class canonical_encryption_serializer final : public duckdb::Serializer {
 public:
  explicit canonical_encryption_serializer(std::string footer_key)
    : footer_key_(std::move(footer_key))
  {
  }

  std::string finish() const
  {
    std::string out;
    append(out, 's', footer_key_);
    append_sorted_map(out, column_keys_, [](std::string& target, auto const& value) {
      append(target, 's', value);
    });
    return out;
  }

 private:
  void OnPropertyBegin(duckdb::field_id_t, char const* tag) override { property_ = tag ? tag : ""; }
  void OnPropertyEnd() override { property_.clear(); }
  void OnOptionalPropertyBegin(duckdb::field_id_t, char const* tag, bool) override
  {
    property_ = tag ? tag : "";
  }
  void OnOptionalPropertyEnd(bool) override { property_.clear(); }
  void OnObjectBegin() override {}
  void OnObjectEnd() override {}
  void OnListBegin(duckdb::idx_t) override {}
  void OnListEnd() override {}
  void OnNullableBegin(bool) override {}
  void OnNullableEnd() override {}

  void capture(std::string value)
  {
    if (property_ == "footer_key") {
      footer_key_ = std::move(value);
    } else if (property_ == "key") {
      pending_key_ = std::move(value);
    } else if (property_ == "value") {
      column_keys_.insert_or_assign(pending_key_, std::move(value));
    }
  }
  [[noreturn]] static void unexpected()
  {
    throw std::runtime_error("Parquet encryption config serialized an unexpected value type");
  }
  void WriteNull() override { unexpected(); }
  void WriteValue(char) override { unexpected(); }
  void WriteValue(bool) override { unexpected(); }
  void WriteValue(uint8_t) override { unexpected(); }
  void WriteValue(int8_t) override { unexpected(); }
  void WriteValue(uint16_t) override { unexpected(); }
  void WriteValue(int16_t) override { unexpected(); }
  void WriteValue(uint32_t) override { unexpected(); }
  void WriteValue(int32_t) override { unexpected(); }
  void WriteValue(uint64_t) override { unexpected(); }
  void WriteValue(int64_t) override { unexpected(); }
  void WriteValue(duckdb::hugeint_t) override { unexpected(); }
  void WriteValue(duckdb::uhugeint_t) override { unexpected(); }
  void WriteValue(float) override { unexpected(); }
  void WriteValue(double) override { unexpected(); }
  void WriteValue(duckdb::string_t value) override { capture(value.GetString()); }
  void WriteValue(std::string const& value) override { capture(value); }
  void WriteValue(char const* value) override { capture(value ? value : ""); }
  void WriteDataPtr(duckdb::const_data_ptr_t, duckdb::idx_t) override { unexpected(); }

  std::string property_;
  std::string pending_key_;
  std::string footer_key_;
  std::unordered_map<std::string, std::string> column_keys_;
};

std::string canonical_encryption_config(duckdb::ParquetEncryptionConfig const& config)
{
  canonical_encryption_serializer serializer(config.GetFooterKey());
  config.Serialize(serializer);
  return serializer.finish();
}

std::string parquet_options_text(duckdb::ParquetOptions const& options)
{
  std::string out;
  boolean(out, options.binary_as_string);
  boolean(out, options.variant_legacy_encoding);
  number(out, options.explicit_cardinality);
  boolean(out, options.can_have_nan);
  number(out, static_cast<uint8_t>(options.utf8_validation_option));
  boolean(out, options.encryption_config != nullptr);
  if (options.encryption_config) {
    append(out, 'e', canonical_encryption_config(*options.encryption_config));
  }
  return out;
}

std::string parquet_selector(duckdb::MultiFileBindData const& bind, duckdb::ClientContext& context)
{
  auto const* wrapped =
    dynamic_cast<duckdb::TableFunctionMultiFileData const*>(bind.bind_data.get());
  if (!wrapped) throw std::runtime_error("verified parquet source has no bound file options");

  std::optional<std::string> file_options;
  auto capture_options = [&](duckdb::FunctionData const& data) {
    auto text = parquet_options_text(duckdb::ParquetScanFunction::GetFileOptions(data));
    if (file_options && *file_options != text) {
      throw std::runtime_error("verified parquet files have different bound options");
    }
    file_options = std::move(text);
  };
  if (wrapped->options.schema_bind_data) capture_options(*wrapped->options.schema_bind_data);
  if (bind.initial_reader) {
    auto const* reader =
      dynamic_cast<duckdb::TableFunctionFileReader const*>(bind.initial_reader.get());
    if (reader && reader->bind_data) capture_options(*reader->bind_data);
  }
  for (auto const& reader : bind.union_readers) {
    auto const* data = dynamic_cast<duckdb::TableFunctionUnionData const*>(reader.get());
    if (data && data->bind_data) capture_options(*data->bind_data);
  }
  if (!file_options) {
    // Explicit schemas bind no file; the reader resolves these options when it opens one.
    duckdb::ParquetFileReaderOptions options(context);
    auto multi_options = bind.file_options;
    duckdb::ParquetMultiFileInfo interface;
    for (auto const& [name, value] : wrapped->options.named_parameters) {
      if (!interface.ParseOption(context, name, value, multi_options, options)) {
        throw std::runtime_error("verified parquet source has an unknown file option");
      }
    }
    file_options = parquet_options_text(options.options);
  }
  std::string out;
  append(out, 'v', "sirius.parquet-options.2");
  append_multi_file_options(out, bind.file_options);
  append(out, 'o', *file_options);
  return out;
}

std::string selector_evidence(duckdb::vector<duckdb::Value> const& parameters,
                              duckdb::named_argument_map_t const& named_parameters)
{
  std::string out;
  append(out, 'v', "sirius.selector-evidence.1");
  number(out, parameters.size());
  for (auto const& value : parameters)
    append(out, 'v', canonical_value_text(value));
  append_sorted_map(out, named_parameters, [](std::string& target, auto const& value) {
    append(target, 'v', canonical_value_text(value));
  });
  return out;
}

uint64_t transaction_id(duckdb::ClientContext& context)
{
  return context.transaction.HasActiveTransaction()
           ? context.ActiveTransaction().global_transaction_id
           : 0;
}

struct capture_input {
  duckdb::BoundTableFunction const& function;
  duckdb::FunctionData const* bind_data;
  duckdb::vector<duckdb::Value> const& parameters;
  duckdb::named_argument_map_t const* named_parameters;
  std::span<std::string const> resolved_paths;
  bool collect_evidence;
};

struct path_encoding_info {
  bool sorted               = true;
  std::size_t encoded_bytes = 0;
};

// A capture owns the bulk OpenFileInfo snapshot, while a candidate can borrow its
// already resolved strings. Encode either representation without a second path vector.
struct path_sequence {
  std::span<std::string const> strings;
  std::span<duckdb::OpenFileInfo const> files;

  std::size_t size() const { return files.empty() ? strings.size() : files.size(); }
  bool empty() const { return size() == 0; }
  std::string const& operator[](std::size_t index) const
  {
    return files.empty() ? strings[index] : files[index].path;
  }
};

void analyze_path(path_encoding_info& result, std::string const& path, std::string const* previous)
{
  result.encoded_bytes += path.size() + decimal_digits(path.size()) + 2;
  if (previous && *previous > path) result.sorted = false;
}

path_encoding_info analyze_paths(path_sequence paths)
{
  path_encoding_info result;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    analyze_path(result, paths[i], i ? &paths[i - 1] : nullptr);
  }
  return result;
}

std::shared_ptr<bound_read_identity const> make_bound_read_identity_preanalyzed(
  bound_read_identity, path_sequence, path_encoding_info, read_view_capture_metrics*);

bound_read_view capture(capture_input input, duckdb::ClientContext& context)
{
  auto const* source = planner::lookup_connector(input.function, input.bind_data, context);
  if (!source) { throw std::runtime_error("cannot capture an unverified scan source"); }

  if (source->capture) return source->capture(input.function, input.bind_data, context);

  bound_read_identity identity;
  identity.source = {source->function_name, source->kind, source->registry_profile};
  bound_read_view view;
  view.transaction_id = transaction_id(context);
  std::vector<std::string> owned_paths;
  duckdb::vector<duckdb::OpenFileInfo> owned_files;
  path_sequence paths{input.resolved_paths, {}};
  auto path_info                             = analyze_paths(paths);
  std::size_t transient_path_string_capacity = 0;
  std::size_t evidence_tag_string_capacity   = 0;

  if (source->kind == source_kind::duckdb_native) {
    auto const* typed = dynamic_cast<duckdb::TableScanBindData const*>(input.bind_data);
    if (!typed) throw std::runtime_error("seq_scan capture has no TableScanBindData");
    auto& table          = typed->table.Cast<duckdb::DuckTableEntry>();
    auto const& columns  = table.GetColumns();
    identity.bound_types = columns.GetColumnTypes();
    identity.bound_names = columns.GetColumnNames();
    auto& attached       = table.GetStorage().GetAttached();
    identity.data_view = native_table_identity{table.ParentCatalog().GetName().GetIdentifierName(),
                                               table.ParentCatalog().GetOid(),
                                               table.ParentSchema().name.GetIdentifierName(),
                                               table.name.GetIdentifierName(),
                                               table.oid,
                                               attached.GetStorageManager().GetDBPath()};
    view.provider      = provider_borrow{
      context.transaction.GetActiveQuery(), view.transaction_id, &context, &table.GetStorage()};
  } else if (source->kind == source_kind::stream_source) {
    auto const* typed = dynamic_cast<exec::stream_source_bind_data const*>(input.bind_data);
    if (!typed) throw std::runtime_error("stream capture has no stream_source_bind_data");
    auto const& binding  = exec::catalog_for(context)->get(typed->stream_id);
    identity.bound_types = sirius::to_duckdb_vec(binding.types);
    identity.bound_names = duckdb::vector<std::string>(binding.names.begin(), binding.names.end());
    identity.data_view   = stream_identity{typed->stream_id};
  } else if (source->kind == source_kind::generator) {
    auto const* typed = dynamic_cast<generator::GenerateFunctionData const*>(input.bind_data);
    if (!typed) throw std::runtime_error("generator capture has no GenerateFunctionData");
    auto const& spec = typed->spec;
    for (auto const& column : spec.columns) {
      identity.bound_types.push_back(generator::to_logical_type(column.type));
      identity.bound_names.push_back(column.name);
    }
    identity.data_view = generator_identity{
      generator_spec_hash(spec), spec.num_batches, spec.rows_per_batch, spec.seed};
  } else if (source->kind == source_kind::parquet_s3) {
    auto const* typed = dynamic_cast<duckdb::SiriusReadParquetBindData const*>(input.bind_data);
    if (!typed) throw std::runtime_error("Sirius S3 capture has no typed bind data");
    if (paths.empty()) {
      owned_paths.push_back(typed->uri);
      transient_path_string_capacity += owned_paths.back().capacity() + 1;
      paths     = {owned_paths, {}};
      path_info = analyze_paths(paths);
    }
    identity.bound_types = typed->bound_types;
    identity.bound_names = typed->bound_names;
    identity.selector    = canonical_value_text(duckdb::Value(typed->uri));
    identity.data_view   = file_inventory{static_cast<uint32_t>(paths.size())};
  } else {
    auto const* typed = dynamic_cast<duckdb::MultiFileBindData const*>(input.bind_data);
    if (!typed || !typed->file_list) {
      throw std::runtime_error("parquet capture has no MultiFileBindData file list");
    }
    std::shared_ptr<file_evidence_arrays> unsorted_evidence;
    bool any_size = false;
    bool any_etag = false;
    if (input.collect_evidence) unsorted_evidence = std::make_shared<file_evidence_arrays>();
    if (paths.empty()) {
      // GetAllFiles copies the bound inventory under one lock. Files()/Scan()
      // would lock and copy OpenFileInfo for every entry before copying its path again.
      owned_files           = typed->file_list->GetAllFiles();
      paths                 = {{}, {owned_files.data(), owned_files.size()}};
      auto const file_count = paths.size();
      if (unsorted_evidence) {
        unsorted_evidence->size.resize(file_count);
        unsorted_evidence->last_modified.resize(file_count);
        unsorted_evidence->size_present.resize(file_count);
        unsorted_evidence->last_modified_present.resize(file_count);
        unsorted_evidence->etag.resize(file_count);
      }
      for (std::size_t index = 0; index < file_count; ++index) {
        auto const& file = owned_files[index];
        analyze_path(path_info, file.path, index ? &owned_files[index - 1].path : nullptr);
        transient_path_string_capacity += file.path.capacity() + 1;
        if (!unsorted_evidence) continue;
        evidence_tag_string_capacity += unsorted_evidence->etag[index].capacity() + 1;
        if (!file.extended_info) continue;
        auto const& options = file.extended_info->options;
        if (auto found = options.find("file_size");
            found != options.end() && !found->second.IsNull()) {
          unsorted_evidence->size[index]         = found->second.GetValue<int64_t>();
          unsorted_evidence->size_present[index] = 1;
          any_size                               = true;
        }
        if (auto found = options.find("last_modified");
            found != options.end() && !found->second.IsNull()) {
          unsorted_evidence->last_modified[index] =
            found->second.GetValue<duckdb::timestamp_t>().value;
          unsorted_evidence->last_modified_present[index] = 1;
        }
        if (auto found = options.find("etag"); found != options.end() && !found->second.IsNull()) {
          evidence_tag_string_capacity -= unsorted_evidence->etag[index].capacity() + 1;
          unsorted_evidence->etag[index] = duckdb::StringValue::Get(found->second);
          evidence_tag_string_capacity += unsorted_evidence->etag[index].capacity() + 1;
          any_etag = true;
        }
      }
    }
    identity.bound_types = typed->types;
    identity.bound_names = duckdb::IdentifiersToStrings(typed->names);
    identity.selector    = parquet_selector(*typed, context);
    identity.data_view   = file_inventory{static_cast<uint32_t>(paths.size())};

    if (input.collect_evidence) {
      std::vector<std::size_t> order;
      if (!path_info.sorted) {
        order.resize(paths.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto left, auto right) {
          return paths[left] < paths[right];
        });
        constexpr auto visited = std::size_t{1} << (sizeof(std::size_t) * 8 - 1);
        if (order.size() >= visited) {
          throw std::length_error("Read-view file inventory is too large to sort");
        }
        // Invert sorted-position -> original-position in place. The high bit marks completed
        // cycles, so evidence sorting retains exactly one F-element index allocation.
        for (std::size_t start = 0; start < order.size(); ++start) {
          if ((order[start] & visited) != 0) continue;
          auto current = start;
          auto next    = order[current];
          while (next != start) {
            auto const following = order[next];
            order[next]          = current | visited;
            current              = next;
            next                 = following;
          }
          order[start] = current | visited;
        }
        for (auto& index : order)
          index &= ~visited;
        for (std::size_t current = 0; current < order.size(); ++current) {
          while (order[current] != current) {
            auto const target = order[current];
            std::swap(owned_files[current], owned_files[target]);
            std::swap(unsorted_evidence->size[current], unsorted_evidence->size[target]);
            std::swap(unsorted_evidence->last_modified[current],
                      unsorted_evidence->last_modified[target]);
            std::swap(unsorted_evidence->size_present[current],
                      unsorted_evidence->size_present[target]);
            std::swap(unsorted_evidence->last_modified_present[current],
                      unsorted_evidence->last_modified_present[target]);
            std::swap(unsorted_evidence->etag[current], unsorted_evidence->etag[target]);
            std::swap(order[current], order[target]);
          }
        }
      }
      path_info.sorted                 = true;
      view.metrics.sort_index_capacity = order.capacity() * sizeof(std::size_t);
      view.evidence                    = std::move(unsorted_evidence);
      view.depth                       = any_etag   ? evidence_depth::path_size_and_tag
                                         : any_size ? evidence_depth::path_and_size
                                                    : evidence_depth::path;
    }
  }

  view.replay_policy = {source->function_name, source->byte_source, source->permits_cpu_replay, {}};
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const& path = paths[i];
    if (path.size() > 5 && (path[0] == 's' || path[0] == 'S') && path[1] == '3' && path[2] == ':' &&
        path[3] == '/' && path[4] == '/') {
      view.replay_policy.source             = transparent::byte_source_class::sirius_owned_s3;
      view.replay_policy.permits_cpu_replay = false;
      break;
    }
  }
  if (!view.replay_policy.permits_cpu_replay) {
    switch (view.replay_policy.source) {
      case transparent::byte_source_class::stream:
        view.replay_policy.reason = source->kind == source_kind::generator ? "generator" : "stream";
        break;
      case transparent::byte_source_class::sirius_owned_s3: view.replay_policy.reason = "s3"; break;
      default: view.replay_policy.reason = "connector policy"; break;
    }
  }
  view.metrics.file_count              = paths.size();
  view.metrics.transient_path_capacity = owned_paths.capacity() * sizeof(std::string) +
                                         owned_files.capacity() * sizeof(duckdb::OpenFileInfo) +
                                         transient_path_string_capacity;
  if (view.evidence) {
    view.metrics.evidence_capacity =
      view.evidence->size.capacity() * sizeof(int64_t) +
      view.evidence->last_modified.capacity() * sizeof(int64_t) +
      view.evidence->size_present.capacity() * sizeof(uint8_t) +
      view.evidence->last_modified_present.capacity() * sizeof(uint8_t) +
      view.evidence->etag.capacity() * sizeof(std::string) + evidence_tag_string_capacity;
  }
  view.selector_evidence_required = source->selector_outside_bind_data;
  if (view.selector_evidence_required && input.named_parameters) {
    auto evidence                = selector_evidence(input.parameters, *input.named_parameters);
    auto const explicit_snapshot = input.named_parameters->find("snapshot_from_id");
    if (source->function_name == "iceberg_scan") {
      // Rebinding the same arguments can select another table or snapshot with the same data
      // files.
      auto const snapshot = capture_iceberg_snapshot(input.function, input.bind_data, context);
      if (snapshot) {
        append(evidence, 'i', snapshot->table_uuid);
        number(evidence, snapshot->snapshot_id);
        number(evidence, snapshot->schema_id);
      }
      bool const pinned =
        explicit_snapshot != input.named_parameters->end() && !explicit_snapshot->second.IsNull();
      if (snapshot || pinned) view.logical_selector_evidence = std::move(evidence);
    } else {
      view.logical_selector_evidence = std::move(evidence);
    }
  }
  view.identity =
    make_bound_read_identity_preanalyzed(std::move(identity), paths, path_info, &view.metrics);
  view.metrics.canonical_capacity = view.identity->fingerprint.canonical.capacity() + 1;
  return view;
}
}  // namespace

std::string parquet_options_identity(duckdb::ParquetOptions const& options)
{
  return parquet_options_text(options);
}

// Map each file's input position to its position in the sorted evidence arrays.
std::vector<std::size_t> make_read_view_evidence_index(std::span<std::string const> paths)
{
  if (std::is_sorted(paths.begin(), paths.end())) { return {}; }
  std::vector<std::size_t> result(paths.size());
  std::vector<std::size_t> order(paths.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(
    order.begin(), order.end(), [&](auto left, auto right) { return paths[left] < paths[right]; });
  for (std::size_t sorted = 0; sorted < order.size(); ++sorted)
    result[order[sorted]] = sorted;
  return result;
}

namespace {
std::shared_ptr<bound_read_identity const> make_bound_read_identity_preanalyzed(
  bound_read_identity identity,
  path_sequence paths,
  path_encoding_info path_info,
  read_view_capture_metrics* metrics)
{
  if (identity.bound_types.size() != identity.bound_names.size()) {
    throw std::invalid_argument("Bound read schema has different type and name counts");
  }
  std::string tail;
  number(tail, identity.bound_types.size());
  for (size_t i = 0; i < identity.bound_types.size(); ++i) {
    duckdb::MemoryStream buffer;
    duckdb::BinarySerializer::Serialize(identity.bound_types[i], buffer);
    append(tail,
           't',
           std::string_view(reinterpret_cast<char const*>(buffer.GetData()), buffer.GetPosition()));
    append(tail, 's', identity.bound_names[i]);
  }
  append(tail, 'o', identity.selector);
  auto& text = identity.fingerprint.canonical;
  text.clear();
  append(text, 'v', "sirius.read-view.1");
  append(text, 's', identity.source.function_name);
  number(text, static_cast<uint8_t>(identity.source.kind));
  append(text, 's', identity.source.registry_profile);
  number(text, identity.data_view.index());
  if (auto const* native = std::get_if<native_table_identity>(&identity.data_view)) {
    if (!paths.empty()) throw std::invalid_argument("Native read view has file inventory");
    append(text, 's', native->catalog_name);
    number(text, native->catalog_oid);
    append(text, 's', native->schema_name);
    append(text, 's', native->table_name);
    number(text, native->table_oid);
    append(text, 's', native->db_path);
  } else if (auto const* files = std::get_if<file_inventory>(&identity.data_view)) {
    if (files->count != paths.size()) throw std::invalid_argument("Read-view file count mismatch");
    number(text, files->count);
    text.reserve(text.size() + path_info.encoded_bytes + tail.size());
    auto const path_begin = text.size();
    text.resize(path_begin + path_info.encoded_bytes);
    auto* destination = text.data() + path_begin;
    char prefix[std::numeric_limits<std::size_t>::digits10 + 3];
    prefix[0]                   = 'p';
    std::size_t previous_length = std::numeric_limits<std::size_t>::max();
    std::size_t prefix_length   = 0;
    auto encode_path            = [&](std::string const& path) {
      // Equal-length paths share the same length-delimited prefix. Write into the
      // pre-sized canonical buffer; the bytes are identical to append(text, 'p', path).
      if (path.size() != previous_length) {
        auto const [end, error] =
          std::to_chars(std::begin(prefix) + 1, std::end(prefix) - 1, path.size());
        if (error != std::errc{}) throw std::runtime_error("read-view path encoding failed");
        *end            = ':';
        prefix_length   = static_cast<std::size_t>(end - prefix) + 1;
        previous_length = path.size();
      }
      std::memcpy(destination, prefix, prefix_length);
      destination += prefix_length;
      std::memcpy(destination, path.data(), path.size());
      destination += path.size();
    };
    if (path_info.sorted) {
      for (std::size_t i = 0; i < paths.size(); ++i)
        encode_path(paths[i]);
    } else {
      std::vector<size_t> order(paths.size());
      if (metrics) {
        metrics->sort_index_capacity =
          std::max(metrics->sort_index_capacity, order.capacity() * sizeof(size_t));
      }
      std::iota(order.begin(), order.end(), 0);
      std::sort(
        order.begin(), order.end(), [&](size_t a, size_t b) { return paths[a] < paths[b]; });
      for (auto index : order)
        encode_path(paths[index]);
    }
  } else if (auto stream = std::get_if<stream_identity>(&identity.data_view)) {
    if (!paths.empty()) throw std::invalid_argument("Stream read view has file inventory");
    number(text, stream->stream_id);
  } else if (auto const* generated = std::get_if<generator_identity>(&identity.data_view)) {
    if (!paths.empty()) throw std::invalid_argument("Generator read view has file inventory");
    number(text, generated->spec_hash);
    number(text, generated->num_batches);
    number(text, generated->rows_per_batch);
    number(text, generated->seed);
  } else {
    auto const& provider = std::get<provider_read_identity>(identity.data_view);
    if (!paths.empty() || provider.key.empty())
      throw std::invalid_argument("Invalid provider read identity");
    append(text, 'b', provider.key);
  }
  text += tail;
  identity.fingerprint.hash = duckdb::Hash(text.data(), text.size());
  return std::make_shared<bound_read_identity const>(std::move(identity));
}

// What a verified Iceberg scan publishes about its binding, or nullopt when it publishes nothing.
std::optional<duckdb::BindInfo> iceberg_bind_info(duckdb::BoundTableFunction const& function,
                                                  duckdb::FunctionData const* bind_data,
                                                  duckdb::ClientContext& context)
{
  if (!function.get_bind_info || !bind_data) return std::nullopt;
  duckdb::TableFunctionGetBindInfoInput input(context,
                                              const_cast<duckdb::FunctionData*>(bind_data));
  auto info = function.get_bind_info(input);
  // A path scan binds as EXTERNAL and a catalog table as TABLE; both publish these options.
  if (info.type != duckdb::ScanType::EXTERNAL && info.type != duckdb::ScanType::TABLE) {
    return std::nullopt;
  }
  return info;
}

// The published option @p name when it is present, not NULL and of @p type.
duckdb::Value const* bind_option(duckdb::BindInfo const& info,
                                 char const* name,
                                 duckdb::LogicalTypeId type)
{
  auto const it = info.options.find(name);
  return it != info.options.end() && !it->second.IsNull() && it->second.type().id() == type
           ? &it->second
           : nullptr;
}
}  // namespace

std::optional<std::string> capture_iceberg_table_uuid(duckdb::BoundTableFunction const& function,
                                                      duckdb::FunctionData const* bind_data,
                                                      duckdb::ClientContext& context)
{
  auto const info = iceberg_bind_info(function, bind_data, context);
  if (!info) return std::nullopt;
  auto const* uuid = bind_option(*info, "table_uuid", duckdb::LogicalTypeId::VARCHAR);
  if (!uuid || duckdb::StringValue::Get(*uuid).empty()) return std::nullopt;
  return duckdb::StringValue::Get(*uuid);
}

std::optional<iceberg_snapshot_binding> capture_iceberg_snapshot(
  duckdb::BoundTableFunction const& function,
  duckdb::FunctionData const* bind_data,
  duckdb::ClientContext& context)
{
  auto const info = iceberg_bind_info(function, bind_data, context);
  if (!info) return std::nullopt;
  auto const* uuid   = bind_option(*info, "table_uuid", duckdb::LogicalTypeId::VARCHAR);
  auto const* id     = bind_option(*info, "snapshot_id", duckdb::LogicalTypeId::BIGINT);
  auto const* schema = bind_option(*info, "schema_id", duckdb::LogicalTypeId::INTEGER);
  if (!uuid || !id || !schema) return std::nullopt;
  auto const& table_uuid = duckdb::StringValue::Get(*uuid);
  auto const snapshot_id = id->GetValue<int64_t>();
  auto const schema_id   = schema->GetValue<int32_t>();
  if (table_uuid.empty() || snapshot_id < 0 || schema_id < 0) return std::nullopt;
  return iceberg_snapshot_binding{table_uuid, snapshot_id, schema_id};
}

std::shared_ptr<bound_read_identity const> make_bound_read_identity(
  bound_read_identity identity,
  std::span<std::string const> paths,
  read_view_capture_metrics* metrics)
{
  return make_bound_read_identity_preanalyzed(
    std::move(identity), {paths, {}}, analyze_paths({paths, {}}), metrics);
}

std::string canonical_value_text(duckdb::Value const& value)
{
  duckdb::MemoryStream buffer;
  duckdb::BinarySerializer::Serialize(value, buffer);
  std::string text;
  append(text,
         'v',
         std::string_view(reinterpret_cast<char const*>(buffer.GetData()), buffer.GetPosition()));
  return text;
}

std::string canonical_read_view_text(bound_read_view const& view)
{
  if (!view.identity) throw std::invalid_argument("Bound read view has no captured identity");
  return view.identity->fingerprint.canonical;
}

bound_read_view capture_bound_read_view(duckdb::LogicalGet const& get,
                                        duckdb::ClientContext& context)
{
  return capture(
    {get.function, get.bind_data.get(), get.parameters, &get.named_parameters, {}, true}, context);
}

std::vector<logical_bound_read_view> capture_bound_read_views(duckdb::LogicalOperator const& root,
                                                              duckdb::ClientContext& context)
{
  std::vector<logical_bound_read_view> captured;
  auto visit = [&](auto&& self, duckdb::LogicalOperator const& op) -> void {
    if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
      auto const& get = op.Cast<duckdb::LogicalGet>();
      if (planner::lookup_connector(get, context)) {
        captured.push_back({get.table_index.index, capture_bound_read_view(get, context)});
      }
    }
    for (auto const& child : op.children) {
      self(self, *child);
    }
  };
  visit(visit, root);
  return captured;
}

bound_read_view capture_bound_read_view(duckdb::PhysicalTableScan const& get,
                                        duckdb::ClientContext& context)
{
  return capture({get.function, get.bind_data.get(), get.parameters, nullptr, {}, true}, context);
}

std::vector<bound_read_view> capture_bound_read_views(duckdb::PhysicalOperator const& root,
                                                      duckdb::ClientContext& context)
{
  std::vector<bound_read_view> captured;
  auto visit = [&](auto&& self, duckdb::PhysicalOperator const& op) -> void {
    if (op.type == duckdb::PhysicalOperatorType::TABLE_SCAN) {
      auto const& get = op.Cast<duckdb::PhysicalTableScan>();
      if (planner::lookup_connector(get, context)) {
        captured.push_back(capture_bound_read_view(get, context));
      }
    }
    for (auto const& child : op.GetChildren()) {
      self(self, child.get());
    }
  };
  visit(visit, root);
  return captured;
}

bound_read_view capture_bound_read_view(sirius::op::sirius_physical_table_scan const& get,
                                        duckdb::ClientContext& context,
                                        std::span<std::string const> resolved_paths)
{
  return capture({get.function,
                  get.bind_data.get(),
                  get.parameters,
                  &get.named_parameters,
                  resolved_paths,
                  false},
                 context);
}
}  // namespace sirius::op::scan
