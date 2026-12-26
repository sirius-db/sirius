// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/paimon/sdk_row_selection.hpp"

#include <arrow/c/abi.h>
#include <paimon/data/decimal.h>
#include <paimon/predicate/compound_predicate.h>
#include <paimon/predicate/function.h>
#include <paimon/predicate/leaf_predicate.h>
#include <paimon/predicate/literal.h>
#include <paimon/predicate/predicate.h>
#include <paimon/table/source/split_read_descriptor.h>
#include <paimon/utils/special_field_ids.h>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <set>
#include <string_view>

namespace sirius::op::scan::physical_read {
using reader  = paimon::SplitReadDescriptor::ReadType;
using source  = paimon::FieldReadInfo::Source;
using special = paimon::SpecialFieldIds;

// Arrow C metadata is a trusted SDK export, not a NUL-terminated string.
// Its length-prefixed pairs use native-endian int32 lengths.
inline int32_t field_id(char const* metadata)
{
  if (!metadata) throw std::runtime_error("Missing paimon.id");
  auto integer = [&] {
    int32_t n;
    std::memcpy(&n, metadata, sizeof(n));
    metadata += sizeof(n);
    if (n < 0) throw std::runtime_error("Invalid Arrow metadata length");
    return n;
  };
  auto text = [&] {
    auto n = integer();
    std::string_view result(metadata, n);
    metadata += n;
    return result;
  };
  int32_t id = -1;
  for (auto pairs = integer(); pairs > 0; --pairs) {
    auto key   = text();
    auto value = text();
    if (key != "paimon.id") continue;
    if (id >= 0) throw std::runtime_error("Duplicate paimon.id");
    auto end    = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, id);
    if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0)
      throw std::runtime_error("Invalid paimon.id");
  }
  if (id < 0) throw std::runtime_error("Missing paimon.id");
  return id;
}

struct column {
  int32_t id;
  std::string name, format;
  bool nullable;
  bool operator==(column const&) const = default;
};

inline auto unwrap(auto result)
{
  if (!result.ok()) throw std::runtime_error(result.status().ToString());
  return std::move(result).value();
}

inline std::vector<column> schema(auto result)
{
  auto root = unwrap(std::move(result));
  if (!root || !root->release) throw std::runtime_error("Missing Paimon Arrow schema");
  struct release_schema {
    ArrowSchema* root;
    ~release_schema() { root->release(root); }
  } release{root.get()};
  if (!root->format || std::string_view(root->format) != "+s" || root->dictionary ||
      root->n_children < 0 || (root->n_children && !root->children))
    throw std::runtime_error("Invalid Paimon Arrow struct");
  std::vector<column> fields;
  std::set<int32_t> ids;
  std::set<std::string_view> names;
  for (int64_t i = 0; i < root->n_children; ++i) {
    auto f = root->children[i];
    if (!f || !f->release || !f->format || !f->name || !*f->name)
      throw std::runtime_error("Invalid Paimon Arrow field");
    auto id = field_id(f->metadata);
    if (!ids.insert(id).second || !names.insert(f->name).second)
      throw std::runtime_error("Ambiguous Paimon Arrow field");
    fields.push_back({id,
                      f->name,
                      f->dictionary || f->n_children ? "" : f->format,
                      bool(f->flags & ARROW_FLAG_NULLABLE)});
  }
  return fields;
}

inline bool supports_merge(auto const& spec, std::string const& key)
{
  if (spec.GetMergeEngine() != paimon::MergeEngine::DEDUPLICATE || spec.IgnoreDelete() ||
      spec.UseLookupMerge() || spec.HasDeletionVector())
    return false;
  auto keys     = schema(spec.GetPrimaryKeySchema());
  auto sequence = schema(spec.GetSequenceFieldSchema());
  return keys.size() == 1 && keys.front() == column{0, key, "l", false} && sequence.empty();
}

struct capabilities final : paimon::FileReaderCapabilities {
  capabilities(bool enabled, std::string const& key) : enabled(enabled), key(key) {}
  bool SupportsMerge(paimon::MergeSpec const& spec) const override
  {
    return enabled && supports_merge(spec, key);
  }
  bool enabled;
  std::string key;
};

// Resolve SDK ordinals while the schema and partition tuple are available.
// Store the exact writer identity, not the logical name, for footer matching.
inline std::optional<paimon_parquet::field> fixed_field(column const& c)
{
  int precision = c.format == "d:12,2" ? 12 : c.format == "d:15,2" ? 15 : 0;
  if (!precision && c.format != "l") return std::nullopt;
  return paimon_parquet::field{c.id, c.name, precision, precision ? 2 : 0, c.nullable};
}

// Charge capacity, including storage for child nodes and their vector headers.
// Divide before multiplying so even a corrupt count cannot wrap the allowance.
template <class T>
inline bool reserve_filter_storage(T& values, size_t count, uint64_t& room)
{
  // Both callers pass a fresh container. Its initial capacity is inline.
  if (count <= values.capacity()) return true;
  constexpr auto bytes = sizeof(typename T::value_type);
  if (count > room / bytes || count > values.max_size()) return false;
  values.reserve(count);
  if (values.capacity() > room / bytes) return false;
  room -= values.capacity() * bytes;
  return true;
}

inline std::optional<paimon_parquet::filter_node> convert_sdk_predicate(
  paimon::Predicate const* pred, auto const& resolve, uint64_t& room, auto const& check_stop)
{
  using namespace paimon_parquet;
  using fn = paimon::Function::Type;
  check_stop();
  if (!pred) return std::nullopt;
  auto const type = pred->GetFunction().GetType();
  if (type == fn::AND || type == fn::OR) {
    auto const* compound = dynamic_cast<paimon::CompoundPredicate const*>(pred);
    if (!compound || compound->Children().empty()) return std::nullopt;
    std::vector<filter_node> children;
    if (!reserve_filter_storage(children, compound->Children().size(), room)) return std::nullopt;
    for (auto const& child : compound->Children()) {
      auto converted = convert_sdk_predicate(child.get(), resolve, room, check_stop);
      // Discard an incomplete hint as a unit. In particular, a partial OR
      // would reject matching rows before the SQL residual can see them.
      if (!converted) return std::nullopt;
      children.push_back(std::move(*converted));
    }
    return filter_node{type == fn::AND ? filter_node::op::and_op : filter_node::op::or_op,
                       -1,
                       {},
                       std::move(children)};
  }
  auto const* leaf = dynamic_cast<paimon::LeafPredicate const*>(pred);
  if (!leaf || leaf->FieldIndex() < 0) return std::nullopt;
  auto const* col = resolve(leaf->FieldIndex());
  if (!col || col->name != leaf->FieldName()) return std::nullopt;
  filter_literal::kind lit_kind{};
  int32_t expected_prec = 0;
  if (!col->precision && !col->signed_byte && leaf->GetFieldType() == paimon::FieldType::BIGINT) {
    lit_kind = filter_literal::kind::bigint;
  } else if (col->precision == 12 && col->scale == 2 &&
             leaf->GetFieldType() == paimon::FieldType::DECIMAL) {
    lit_kind      = filter_literal::kind::decimal12;
    expected_prec = 12;
  } else if (col->precision == 15 && col->scale == 2 &&
             leaf->GetFieldType() == paimon::FieldType::DECIMAL) {
    lit_kind      = filter_literal::kind::decimal15;
    expected_prec = 15;
  } else {
    return std::nullopt;
  }
  auto convert_literal = [&](paimon::Literal const& lit) -> std::optional<filter_literal> {
    if (lit.IsNull()) return std::nullopt;
    if (lit_kind == filter_literal::kind::bigint) {
      if (lit.GetType() != paimon::FieldType::BIGINT) return std::nullopt;
      return filter_literal{lit_kind, lit.GetValue<int64_t>()};
    }
    if (lit.GetType() != paimon::FieldType::DECIMAL) return std::nullopt;
    auto const dec = lit.GetValue<paimon::Decimal>();
    if (dec.Precision() != expected_prec || dec.Scale() != 2 || !dec.IsCompact())
      return std::nullopt;
    return filter_literal{lit_kind, dec.ToUnscaledLong()};
  };
  auto const& raw_lits = leaf->Literals();
  if (type == fn::IS_NULL || type == fn::IS_NOT_NULL) {
    if (!raw_lits.empty()) return std::nullopt;
    return filter_node{
      type == fn::IS_NULL ? filter_node::op::is_null : filter_node::op::is_not_null, col->id};
  }
  decltype(filter_node::literals) values;
  if (!reserve_filter_storage(values, raw_lits.size(), room)) return std::nullopt;
  for (auto const& raw : raw_lits) {
    check_stop();
    auto converted = convert_literal(raw);
    if (!converted) return std::nullopt;
    values.push_back(*converted);
  }
  auto single = [&](filter_node::op op) -> std::optional<filter_node> {
    if (values.size() != 1) return std::nullopt;
    return filter_node{op, col->id, std::move(values), {}};
  };
  switch (type) {
    case fn::EQUAL: return single(filter_node::op::equal);
    case fn::NOT_EQUAL: return single(filter_node::op::not_equal);
    case fn::LESS_THAN: return single(filter_node::op::less_than);
    case fn::LESS_OR_EQUAL: return single(filter_node::op::less_or_equal);
    case fn::GREATER_THAN: return single(filter_node::op::greater_than);
    case fn::GREATER_OR_EQUAL: return single(filter_node::op::greater_or_equal);
    case fn::IN:
      if (values.empty()) return std::nullopt;
      return filter_node{filter_node::op::in_list, col->id, std::move(values), {}};
    case fn::NOT_IN:
      if (values.empty()) return std::nullopt;
      return filter_node{filter_node::op::not_in_list, col->id, std::move(values), {}};
    default: return std::nullopt;
  }
}

// Multi-split append reads may keep both the original and a packed copy.
inline std::optional<paimon_parquet::filter_node> retain_file_filter(paimon::Predicate const* pred,
                                                                     auto const& resolve,
                                                                     uint64_t& room,
                                                                     bool packed,
                                                                     auto const& check_stop)
{
  check_stop();
  constexpr auto root = sizeof(std::optional<paimon_parquet::filter_node>);
  auto const copies   = packed ? 2u : 1u;
  auto const share    = room / copies;
  // The file already contains storage for a null test or a single literal.
  // For heap-backed trees also budget the root header.
  auto const allowance = share > root ? share - root : 0;
  auto available       = allowance;
  auto result          = convert_sdk_predicate(pred, resolve, available, check_stop);
  if (result && available != allowance) room -= (share - available) * copies;
  return result;
}

inline std::optional<paimon_parquet::file_mapping> map_file(auto const& file,
                                                            std::vector<column> const& logical,
                                                            auto const& partitions,
                                                            bool merge,
                                                            bool filtered = false)
{
  using namespace paimon_parquet;
  auto fields         = schema(file.GetFileReadSchema());
  auto const& mapping = file.FieldMapping();
  if (mapping.size() != logical.size()) throw std::runtime_error("Incomplete Paimon field mapping");
  auto const system = merge ? 2u : 0u;
  if (merge) {
    if (logical.size() < system) throw std::runtime_error("Incomplete Paimon MERGE schema");
    // The SDK exports nullable system columns. The decoder checks actual
    // non-null values before reduction. Require their exact source ordinals.
    for (size_t i = logical.size() - system; i < logical.size(); ++i) {
      auto const& m = mapping[i];
      auto index    = static_cast<size_t>(m.source_index);
      auto const& c = logical[i];
      bool sequence = i == logical.size() - system;
      if (c.id != (sequence ? special::SEQUENCE_NUMBER : special::VALUE_KIND) ||
          c.name != (sequence ? "_SEQUENCE_NUMBER" : "_VALUE_KIND") ||
          c.format != (sequence ? "l" : "c") || m.source != source::FILE ||
          index >= fields.size() || fields[index] != c)
        throw std::runtime_error("Invalid Paimon MERGE system field");
    }
  }
  // Returning nullopt here would allow fallback for inconsistent file metadata.
  if (file.FileFormat() != "parquet")
    throw paimon_planning_error(paimon_refusal::unsupported, "Unsupported Paimon data file");
  file_mapping result;
  bool supported = true;
  for (size_t i = 0; i < mapping.size() - system; ++i) {
    auto const& target = logical[i];
    auto const& m      = mapping[i];
    auto index         = static_cast<size_t>(m.source_index);
    auto part          = std::find_if(
      partitions.begin(), partitions.end(), [&](auto const& p) { return p.field_id == target.id; });
    auto output = fixed_field(target);
    if (!output) supported = false;
    switch (m.source) {
      case source::FILE: {
        if (index >= fields.size() || fields[index].id != target.id || part != partitions.end())
          throw std::runtime_error("Invalid Paimon file field mapping");
        auto const& writer = fields[index];
        if (writer.format != target.format || writer.nullable != target.nullable ||
            writer.name.find('.') != writer.name.npos) {
          supported = false;
          break;
        }
        if (output) {
          auto input = *output;
          input.name = writer.name;
          result.push_back({std::move(*output), std::move(input)});
        }
        break;
      }
      case source::PARTITION: {
        if (index >= partitions.size() || partitions[index].field_id != target.id)
          throw std::runtime_error("Invalid Paimon partition mapping");
        auto const& literal = partitions[index].value;
        if (!output || target.format != "l" || literal.GetType() != paimon::FieldType::BIGINT ||
            (literal.IsNull() && !target.nullable))
          throw std::runtime_error("Invalid Paimon partition constant");
        partition_value value{target.id, std::nullopt};
        if (!literal.IsNull()) value.value = literal.template GetValue<int64_t>();
        result.push_back({std::move(*output), value});
        break;
      }
      case source::NULL_VALUE:
        if (m.source_index != -1 || !target.nullable || part != partitions.end() ||
            std::any_of(
              fields.begin(), fields.end(), [&](auto const& c) { return c.id == target.id; }))
          throw std::runtime_error("Invalid Paimon NULL mapping");
        if (output) result.push_back({std::move(*output), null_value{}});
        break;
      default: throw std::runtime_error("Unknown Paimon field source");
    }
  }
  auto expected = std::count_if(
    mapping.begin(), mapping.end(), [](auto const& m) { return m.source == source::FILE; });
  if (fields.size() != static_cast<size_t>(expected)) supported = false;
  if (!supported || (!filtered && file.GetPushDownPredicate())) return std::nullopt;
  return result;
}

// Keyed reads restore the partition tuple after visibility or deduplication.
// Keep the complete key, sequence, kind and payload together for the reducer.
inline void keyed_projection(paimon_parquet::file_mapping& mapping, bool merge)
{
  using namespace paimon_parquet;
  std::erase_if(mapping,
                [](auto const& m) { return std::holds_alternative<partition_value>(m.from); });
  if (mapping.size() != 2 || mapping[0].target.id != 0 || mapping[1].target.id != 1 ||
      !std::holds_alternative<field>(mapping[0].from))
    throw std::invalid_argument("Unsupported Paimon keyed mapping");
  if (merge) {
    field sequence{special::SEQUENCE_NUMBER, "_SEQUENCE_NUMBER", 0, 0, false};
    field kind{special::VALUE_KIND, "_VALUE_KIND", 0, 0, false, true};
    mapping.insert(mapping.begin() + 1, {{sequence, sequence}, {kind, kind}});
  }
}

// Return layouts only when every split qualifies. Split and file ordinals
// match the retained SDK plan, including in the presence of packing.
inline std::optional<paimon_parquet::plan_mappings> admit(
  auto const& splits,
  size_t count,
  std::vector<paimon_plan_field> const& requested,
  std::vector<int32_t> const& partitions,
  auto const& caps,
  bool merge,
  bool defer_selection,
  auto check_stop,
  bool filtered = false)
{
  check_stop();
  if (splits.size() != count) throw std::runtime_error("Paimon split count changed");
  paimon_parquet::plan_mappings layouts;
  layouts.reserve(count);
  bool supported = true;
  for (auto const& split : splits) {
    check_stop();
    auto type = split.GetReadType();
    if (type == reader::TABLE_READ) {
      supported = false;
      continue;
    }
    if (type != reader::RAW_FILE && type != reader::MERGE_FILE)
      throw std::runtime_error("Unknown Paimon split read type");
    auto info = split.GetMergeReadInfo();
    if (bool(info) != (type == reader::MERGE_FILE) || split.Files().empty() ||
        split.Partition().size() != partitions.size())
      throw std::runtime_error("Inconsistent Paimon split read plan");
    for (size_t i = 0; i < partitions.size(); ++i)
      if (split.Partition()[i].field_id != partitions[i])
        throw std::runtime_error("Paimon partition identity changed");
    auto logical = schema(split.GetReadSchema());
    if (logical.size() < requested.size())
      throw std::runtime_error("Incomplete Paimon read schema");
    for (size_t i = 0; i < requested.size(); ++i) {
      auto const& f = requested[i];
      auto format   = f.type == "BIGINT"           ? "l"
                      : f.type == "DECIMAL(12, 2)" ? "d:12,2"
                      : f.type == "DECIMAL(15, 2)" ? "d:15,2"
                                                   : nullptr;
      if (!format) return std::nullopt;
      if (logical[i] != column{f.id, f.name, format, f.nullable})
        throw std::runtime_error("Paimon logical projection changed");
    }
    auto expected = requested.size() + (merge ? 2u : 0u);
    supported &= logical.size() == expected && (!info || merge);
    if (info) supported &= caps.SupportsMerge(info->merge_spec);
    auto& files = layouts.emplace_back();
    files.reserve(split.Files().size());
    for (auto const& file : split.Files()) {
      check_stop();
      auto mapping =
        map_file(file, logical, split.Partition(), merge && logical.size() == expected, filtered);
      if (file.FileMeta().row_count < 0) throw std::runtime_error("Invalid Paimon file row count");
      // The storage binding still authenticates only schema 0. Never use
      // synthetic history or a renamed field to bypass that qualification.
      supported &=
        mapping.has_value() && file.FileMeta().schema_id == 0 && file.FileMeta().row_count > 0;
      if (mapping) {
        for (auto const& m : *mapping) {
          auto writer = std::get_if<paimon_parquet::field>(&m.from);
          if ((writer && writer->name != m.target.name) ||
              std::holds_alternative<paimon_parquet::null_value>(m.from))
            supported = false;
        }
        files.push_back(std::move(*mapping));
      }
      // All versions must remain available for strict sequence validation.
      // Without the visibility decoder, RAW also requires an explicit ALL.
      if (defer_selection && !merge && !info) {
#ifndef SIRIUS_PAIMON_DV
        supported = false;
#endif
        continue;
      }
      auto selection = file.ReadRowSelection();
      if (!selection.ok() && selection.status().IsCancelled()) check_stop();
      auto rows  = unwrap(std::move(selection));
      using kind = paimon::RowSelection::Type;
      paimon_parquet::dv::validate_selection(rows);
      if (rows.bitmap)
        paimon_parquet::dv::visit_positions(
          *rows.bitmap, file.FileMeta().row_count, check_stop, [](int64_t) {});
      supported &= rows.type == kind::ALL;
    }
  }
  check_stop();
  if (!supported) return std::nullopt;
  return layouts;
}
}  // namespace sirius::op::scan::physical_read
