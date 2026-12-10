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

#include "planner/key_range_split.hpp"

#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "log/logging.hpp"
#include "op/scan/parquet_byte_range.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>

namespace sirius::planner {

namespace {

using T = op::SiriusPhysicalOperatorType;

std::optional<std::int64_t> decode(std::optional<std::vector<std::uint8_t>> const& bytes,
                                   cudf::io::parquet::Type type)
{
  if (!bytes) { return std::nullopt; }
  if (type == cudf::io::parquet::Type::INT32 && bytes->size() == 4) {
    std::int32_t v;
    std::memcpy(&v, bytes->data(), 4);
    return v;
  }
  if (type == cudf::io::parquet::Type::INT64 && bytes->size() == 8) {
    std::int64_t v;
    std::memcpy(&v, bytes->data(), 8);
    return v;
  }
  return std::nullopt;
}

/// A scan's output column.
struct scan_column {
  op::sirius_physical_table_scan* scan = nullptr;
  std::size_t column                   = 0;
  bool operator<(scan_column const& o) const
  {
    return std::tie(scan, column) < std::tie(o.scan, o.column);
  }
};

/// The scan column that column @p col of @p node's output is, through operators that pass it on.
std::optional<scan_column> trace(op::sirius_physical_operator& node, std::size_t col)
{
  switch (node.type) {
    case T::TABLE_SCAN: return scan_column{&node.Cast<op::sirius_physical_table_scan>(), col};
    case T::FILTER: {
      auto const& mask = node.Cast<op::sirius_physical_filter>().output_columns;
      if (auto const* indices = std::get_if<std::vector<cudf::size_type>>(&mask)) {
        if (col >= indices->size()) { return std::nullopt; }
        return trace(*node.children[0], static_cast<std::size_t>((*indices)[col]));
      }
      return trace(*node.children[0], col);
    }
    case T::PROJECTION: {
      auto const& list = node.Cast<op::sirius_physical_projection>().select_list;
      if (col >= list.size() || !list[col] || !list[col]->holds<ast::reference>()) {
        return std::nullopt;
      }
      return trace(*node.children[0], list[col]->get<ast::reference>().column_index);
    }
    case T::HASH_JOIN: {
      auto const& join = node.Cast<op::sirius_physical_hash_join>();
      if (join.join_type == duckdb::JoinType::RIGHT_SEMI ||
          join.join_type == duckdb::JoinType::RIGHT_ANTI) {
        return std::nullopt;
      }
      auto const& lhs = join.lhs_output_columns.col_idxs;
      auto const& rhs = join.rhs_output_columns.col_idxs;
      if (col < lhs.size()) { return trace(*node.children[0], static_cast<std::size_t>(lhs[col])); }
      if (col - lhs.size() < rhs.size()) {
        return trace(*node.children[1], static_cast<std::size_t>(rhs[col - lhs.size()]));
      }
      return std::nullopt;
    }
    case T::HASH_GROUP_BY: {
      auto const& grouped = node.Cast<op::sirius_physical_grouped_aggregate>();
      if (grouped.has_grouping_sets() || col >= grouped.group_idx.size()) { return std::nullopt; }
      return trace(*node.children[0], static_cast<std::size_t>(grouped.group_idx[col]));
    }
    default: return std::nullopt;
  }
}

/// Scan columns joined or grouped on, as classes of columns equated by join conditions.
struct key_classes {
  std::vector<scan_column> columns;  ///< In the order first seen, so every worker numbers alike.
  std::vector<std::size_t> parent;

  std::size_t add(scan_column c)
  {
    for (std::size_t i = 0; i < columns.size(); ++i) {
      if (!(columns[i] < c) && !(c < columns[i])) { return i; }
    }
    columns.push_back(c);
    parent.push_back(parent.size());
    return columns.size() - 1;
  }
  std::size_t find(std::size_t i) { return parent[i] == i ? i : parent[i] = find(parent[i]); }
  void join(std::size_t a, std::size_t b)
  {
    a = find(a);
    b = find(b);
    if (a != b) { parent[std::max(a, b)] = std::min(a, b); }
  }
};

void collect(op::sirius_physical_operator& node, key_classes& keys)
{
  for (auto& child : node.children) {
    if (child) { collect(*child, keys); }
  }
  if (node.type == T::HASH_JOIN) {
    auto& join = node.Cast<op::sirius_physical_hash_join>();
    for (auto const& condition : join.conditions) {
      if (condition.comparison != comparison_type::equal || !condition.left || !condition.right ||
          !condition.left->holds<ast::reference>() || !condition.right->holds<ast::reference>()) {
        continue;
      }
      auto const l = trace(*node.children[0], condition.left->get<ast::reference>().column_index);
      auto const r = trace(*node.children[1], condition.right->get<ast::reference>().column_index);
      if (l && r) {
        keys.join(keys.add(*l), keys.add(*r));
      } else if (l) {
        keys.add(*l);
      } else if (r) {
        keys.add(*r);
      }
    }
  } else if (node.type == T::HASH_GROUP_BY) {
    auto& grouped = node.Cast<op::sirius_physical_grouped_aggregate>();
    if (grouped.has_grouping_sets()) { return; }
    for (auto const g : grouped.group_idx) {
      if (auto const c = trace(*node.children[0], static_cast<std::size_t>(g))) { keys.add(*c); }
    }
  }
}

/// The file column a scan's output column reads, when it is an INTEGER or BIGINT one.
std::optional<std::string> file_column(scan_column const& c)
{
  auto const& scan = *c.scan;
  auto const slot  = scan.projection_ids.empty() ? c.column : scan.projection_ids.at(c.column);
  if (slot >= scan.column_ids.size()) { return std::nullopt; }
  auto const& id = scan.column_ids[slot];
  if (id.IsVirtualColumn() || !id.HasPrimaryIndex() || id.HasChildren()) { return std::nullopt; }
  auto const primary = id.GetPrimaryIndex();
  if (primary >= scan.names.size() || primary >= scan.returned_types.size()) {
    return std::nullopt;
  }
  auto const type = scan.returned_types[primary].id();
  if (type != type_id::INTEGER && type != type_id::BIGINT) { return std::nullopt; }
  return scan.names[primary];
}

/// A key column of one scan: its row groups, file by file.
struct member {
  scan_column column;
  std::string name;
  std::vector<std::string> files;
  std::vector<std::vector<key_row_group>> row_groups;
  std::int64_t rows = 0;
  bool clustered    = false;
};

/// @p row_groups by their first key: a table's row groups in key order, whatever its file order.
std::vector<key_row_group> by_min_key(std::vector<key_row_group> row_groups)
{
  std::stable_sort(row_groups.begin(), row_groups.end(), [](auto const& a, auto const& b) {
    return std::pair{a.min, a.max} < std::pair{b.min, b.max};
  });
  return row_groups;
}

std::optional<member> describe(scan_column const& c, key_range_sources const& sources)
{
  auto name = file_column(c);
  if (!name) { return std::nullopt; }
  member m{c, std::move(*name), sources.files(*c.scan)};
  if (m.files.empty()) { return std::nullopt; }
  std::vector<key_row_group> all;
  for (auto const& file : m.files) {
    auto const footer = sources.footer(file);
    if (!footer) { return std::nullopt; }
    auto groups = key_row_groups(*footer, m.name);
    if (!groups) { return std::nullopt; }
    for (auto const& g : *groups) {
      m.rows += g.rows;
    }
    all.insert(all.end(), groups->begin(), groups->end());
    m.row_groups.push_back(std::move(*groups));
  }
  // Clustered: no two row groups share more than a key, so a range's rows are in few row groups.
  m.clustered = !all.empty() && ascending_row_groups(by_min_key(std::move(all)));
  return m;
}

}  // namespace

std::optional<std::vector<key_row_group>> key_row_groups(
  cudf::io::parquet::FileMetaData const& metadata, std::string const& column)
{
  std::vector<key_row_group> out;
  out.reserve(metadata.row_groups.size());
  for (std::size_t i = 0; i < metadata.row_groups.size(); ++i) {
    auto const& rg    = metadata.row_groups[i];
    auto const* chunk = [&]() -> cudf::io::parquet::ColumnChunk const* {
      for (auto const& c : rg.columns) {
        if (c.meta_data.path_in_schema.size() == 1 && c.meta_data.path_in_schema[0] == column) {
          return &c;
        }
      }
      return nullptr;
    }();
    if (chunk == nullptr) { return std::nullopt; }
    auto const& stats = chunk->meta_data.statistics;
    auto const type   = chunk->meta_data.type;
    if (stats.is_min_value_exact == false || stats.is_max_value_exact == false) {
      return std::nullopt;
    }
    auto lo = decode(stats.min_value, type);
    auto hi = decode(stats.max_value, type);
    if (!lo) { lo = decode(stats.min, type); }
    if (!hi) { hi = decode(stats.max, type); }
    key_row_group g;
    g.rows           = rg.num_rows;
    g.may_have_nulls = !stats.null_count || *stats.null_count > 0;
    g.start_offset   = op::scan::detail::row_group_start_offset(metadata, i);
    if (!lo || !hi) {
      // A row group of NULL keys alone has no min or max.
      if (stats.null_count && *stats.null_count == rg.num_rows && rg.num_rows > 0) {
        g.min = std::numeric_limits<std::int64_t>::max();
        g.max = std::numeric_limits<std::int64_t>::min();
        out.push_back(g);
        continue;
      }
      return std::nullopt;
    }
    g.min = *lo;
    g.max = *hi;
    out.push_back(g);
  }
  return out;
}

bool ascending_row_groups(std::span<key_row_group const> row_groups)
{
  std::optional<std::int64_t> end;
  for (auto const& g : row_groups) {
    if (g.min > g.max) { continue; }  // NULL keys only
    if (end && g.min < *end) { return false; }
    end = g.max;
  }
  return true;
}

std::vector<std::int64_t> key_range_boundaries(std::span<key_row_group const> row_groups,
                                               std::size_t world)
{
  std::int64_t total = 0;
  for (auto const& g : row_groups) {
    total += g.rows;
  }
  std::vector<std::int64_t> boundaries;
  std::int64_t before = 0;
  std::size_t next    = 1;
  for (auto const& g : row_groups) {
    if (next >= world) { break; }
    // Range `next` starts at the first row group starting at or after its share of the rows.
    if (g.min <= g.max &&
        before * static_cast<std::int64_t>(world) >= total * static_cast<std::int64_t>(next)) {
      if (boundaries.empty() || g.min > boundaries.back()) { boundaries.push_back(g.min); }
      ++next;
    }
    before += g.rows;
  }
  // Too few row groups for a range each: the last ranges are empty.
  while (boundaries.size() + 1 < world) {
    auto const last =
      boundaries.empty() ? std::numeric_limits<std::int64_t>::max() : boundaries.back();
    boundaries.push_back(last == std::numeric_limits<std::int64_t>::max() ? last : last + 1);
  }
  return boundaries;
}

key_range worker_key_range(std::span<std::int64_t const> boundaries, std::size_t worker)
{
  key_range r;
  if (worker > 0) { r.lo = boundaries[worker - 1]; }
  if (worker < boundaries.size()) { r.hi = boundaries[worker]; }
  r.nulls = worker == 0;
  return r;
}

bool overlaps(key_row_group const& rg, key_range const& range)
{
  if (range.nulls && rg.may_have_nulls) { return true; }
  if (rg.min > rg.max) { return false; }
  if (range.lo && rg.max < *range.lo) { return false; }
  if (range.hi && rg.min >= *range.hi) { return false; }
  return true;
}

key_range_sources parquet_key_range_sources(scan_manager::sirius_scan_manager& scan_manager)
{
  return {.files = [](op::sirius_physical_table_scan& scan) -> std::vector<std::string> {
            auto const name = scan.function.GetName().GetIdentifierName();
            if (name != "parquet_scan" && name != "read_parquet") { return {}; }
            // In the order populate_parquet_table_info lists them, which the share indexes.
            auto files =
              scan.contract_file_paths.empty()
                ? resolve_parquet_scan_file_paths(name, scan.bind_data.get(), scan.parameters)
                : scan.contract_file_paths;
            for (auto const& f : files) {
              if (f.find("://") != std::string::npos) { return {}; }
            }
            return files;
          },
          .footer =
            [&scan_manager](std::string const& file) { return scan_manager.parquet_footer(file); },
          .pinned =
            [&scan_manager](std::span<std::string const> files) {
              return scan_manager.find_pinned_entry_for_parquet_files(files) != nullptr;
            }};
}

std::vector<std::shared_ptr<key_range_split const>> plan_key_range_splits(
  op::sirius_physical_operator& root,
  std::size_t worker,
  std::size_t world,
  key_range_sources const& sources)
{
  std::vector<std::shared_ptr<key_range_split const>> out;
  if (world < 2) { return out; }
  key_classes keys;
  collect(root, keys);

  // Each class's members that a split could serve.
  struct key_class {
    std::size_t first;  ///< Its first column's index, which orders classes alike on every worker.
    std::vector<member> members;
    std::int64_t largest_rows = 0;
    std::optional<std::size_t> largest;
  };
  std::vector<key_class> classes;
  std::map<std::size_t, std::size_t> class_of_root;
  for (std::size_t i = 0; i < keys.columns.size(); ++i) {
    auto const r     = keys.find(i);
    auto [it, fresh] = class_of_root.try_emplace(r, classes.size());
    if (fresh) { classes.push_back({i}); }
    auto& k = classes[it->second];
    auto m  = describe(keys.columns[i], sources);
    if (!m) { continue; }
    if (!k.largest || m->rows > k.largest_rows) {
      k.largest      = k.members.size();
      k.largest_rows = m->rows;
    }
    k.members.push_back(std::move(*m));
  }
  // Keys of the most rows first: a scan of several keys is split on the largest one.
  std::vector<std::size_t> order(classes.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return classes[a].largest_rows > classes[b].largest_rows;
  });
  std::uint32_t next_id = 1;
  for (auto const c : order) {
    auto& k = classes[c];
    if (!k.largest || !k.members[*k.largest].clustered) { continue; }
    std::vector<key_row_group> table;
    for (auto const& file : k.members[*k.largest].row_groups) {
      table.insert(table.end(), file.begin(), file.end());
    }
    auto const boundaries = key_range_boundaries(by_min_key(std::move(table)), world);
    auto const mine       = worker_key_range(boundaries, worker);
    auto const id         = next_id++;
    for (auto const& m : k.members) {
      if (!m.clustered || m.column.scan->key_range) { continue; }
      auto split           = std::make_shared<key_range_split>();
      split->id            = id;
      split->column        = m.name;
      split->output_column = m.column.column;
      split->boundaries    = boundaries;
      std::size_t read = 0, total = 0;
      for (std::size_t f = 0; f < m.row_groups.size(); ++f) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        for (auto const& g : m.row_groups[f]) {
          ++total;
          if (overlaps(g, mine)) {
            ranges.emplace_back(static_cast<std::uint64_t>(g.start_offset), 1);
            ++read;
          }
        }
        if (!ranges.empty()) { split->share.emplace_back(f, std::move(ranges)); }
      }
      // A worker with no row group reads the first file's magic bytes, which hold none.
      if (split->share.empty()) { split->share.push_back({0, {{0, 1}}}); }
      SIRIUS_LOG_INFO(
        "distributed scan: {} split on key range {} of {} by {} ({} of {} row groups)",
        m.files.front(),
        worker,
        world,
        m.name,
        read,
        total);
      m.column.scan->key_range = split;
      out.push_back(std::move(split));
    }
  }
  return out;
}

std::size_t plan_scan_key_orders(op::sirius_physical_operator& root,
                                 key_range_sources const& sources)
{
  key_classes keys;
  collect(root, keys);
  struct candidate {
    member m;
    std::size_t key_class;
  };
  std::vector<candidate> candidates;
  std::map<std::size_t, std::int64_t> class_rows;
  // A pinned scan's batches carry the pin's ordering, so reading its files' statistics, a cost of
  // every query, would buy nothing.
  std::map<op::sirius_physical_table_scan const*, bool> pinned_scans;
  auto const pinned = [&](op::sirius_physical_table_scan& scan) {
    if (!sources.pinned) { return false; }
    auto [it, fresh] = pinned_scans.try_emplace(&scan, false);
    if (fresh) { it->second = sources.pinned(sources.files(scan)); }
    return it->second;
  };
  for (std::size_t i = 0; i < keys.columns.size(); ++i) {
    if (pinned(*keys.columns[i].scan)) { continue; }
    auto m = describe(keys.columns[i], sources);
    if (!m) { continue; }
    auto const c  = keys.find(i);
    class_rows[c] = std::max(class_rows[c], m->rows);
    if (m->clustered) { candidates.push_back({std::move(*m), c}); }
  }
  // A split scan's batches are sorted on its split's key; otherwise prefer the key of most rows.
  auto const rank = [&](candidate const& c) {
    auto const* split   = c.m.column.scan->key_range.get();
    bool const on_split = split != nullptr && split->output_column == c.m.column.column;
    return std::pair{on_split, class_rows.at(c.key_class)};
  };
  std::stable_sort(candidates.begin(), candidates.end(), [&](auto const& a, auto const& b) {
    return rank(a) > rank(b);
  });

  std::size_t planned = 0;
  for (auto const& c : candidates) {
    auto const* m = &c.m;
    auto& scan    = *m->column.scan;
    if (scan.key_order) { continue; }
    auto const* split = scan.key_range.get();
    if (split != nullptr && split->output_column != m->column.column) { continue; }
    std::optional<std::int64_t> lo, hi;
    std::vector<std::pair<std::int64_t, std::size_t>> file_mins;
    for (std::size_t f = 0; f < m->row_groups.size(); ++f) {
      std::optional<std::int64_t> file_min;
      for (auto const& g : m->row_groups[f]) {
        if (g.min > g.max) { continue; }  // NULL keys only
        if (split != nullptr) {
          auto const read = std::ranges::any_of(split->share, [&](auto const& file) {
            return file.first == f && std::ranges::any_of(file.second, [&](auto const& range) {
                     return range.first == static_cast<std::uint64_t>(g.start_offset);
                   });
          });
          if (!read) { continue; }
        }
        lo       = lo ? std::min(*lo, g.min) : g.min;
        hi       = hi ? std::max(*hi, g.max) : g.max;
        file_min = file_min ? std::min(*file_min, g.min) : g.min;
      }
      if (file_min) { file_mins.emplace_back(*file_min, f); }
    }
    if (!lo) { continue; }
    std::ranges::stable_sort(file_mins, {}, &std::pair<std::int64_t, std::size_t>::first);
    std::vector<std::string> files;
    files.reserve(file_mins.size());
    for (auto const& [file_min, f] : file_mins) {
      files.push_back(m->files[f]);
    }
    scan.key_order = std::make_shared<scan_key_order>(scan_key_order{
      .output_column = m->column.column, .min = *lo, .max = *hi, .files = std::move(files)});
    SIRIUS_LOG_INFO("scan of {}: batches checked for ascending {} in [{}, {}]",
                    m->files.front(),
                    m->name,
                    *lo,
                    *hi);
    ++planned;
  }
  return planned;
}

namespace {

namespace pq = cudf::io::parquet;

/// The file column and DuckDB type output column @p column of @p scan reads, for a column of the
/// file itself.
std::optional<std::pair<std::string, sirius::logical_type>> scan_file_column(
  op::sirius_physical_table_scan const& scan, std::size_t column)
{
  auto const slot = scan.projection_ids.empty() ? column : scan.projection_ids.at(column);
  if (slot >= scan.column_ids.size()) { return std::nullopt; }
  auto const& id = scan.column_ids[slot];
  if (id.IsVirtualColumn() || !id.HasPrimaryIndex() || id.HasChildren()) { return std::nullopt; }
  auto const primary = id.GetPrimaryIndex();
  if (primary >= scan.names.size() || primary >= scan.returned_types.size()) {
    return std::nullopt;
  }
  return std::pair{scan.names[primary], scan.returned_types[primary]};
}

/// The index past the subtree of schema element @p i.
std::size_t past_subtree(std::vector<pq::SchemaElement> const& schema, std::size_t i)
{
  auto const children = i < schema.size() ? schema[i].num_children : 0;
  ++i;
  for (std::int32_t c = 0; c < children; ++c) {
    i = past_subtree(schema, i);
  }
  return i;
}

/// The schema element of top-level leaf column @p name.
pq::SchemaElement const* top_level_leaf(pq::FileMetaData const& metadata, std::string const& name)
{
  auto const& schema = metadata.schema;
  if (schema.empty()) { return nullptr; }
  std::size_t i = 1;
  for (std::int32_t c = 0; c < schema[0].num_children && i < schema.size(); ++c) {
    if (schema[i].name == name) { return schema[i].num_children == 0 ? &schema[i] : nullptr; }
    i = past_subtree(schema, i);
  }
  return nullptr;
}

/// Whether file column @p e holds the values a scan reads as @p type, stored as the integer its
/// cuDF column holds: a signed integer, a DATE, or a DECIMAL at @p type's scale.
bool integer_compatible(pq::SchemaElement const& e, sirius::logical_type const& type)
{
  auto const converted = e.converted_type.value_or(pq::ConvertedType::UNKNOWN);
  auto const logical   = e.logical_type ? e.logical_type->type : pq::LogicalType::UNDEFINED;
  switch (type.id()) {
    case type_id::TINYINT:
    case type_id::SMALLINT:
    case type_id::INTEGER:
    case type_id::BIGINT: {
      if (e.type != pq::Type::INT32 && e.type != pq::Type::INT64) { return false; }
      if (e.logical_type) {
        return logical == pq::LogicalType::INTEGER && e.logical_type->is_signed();
      }
      return converted == pq::ConvertedType::UNKNOWN || converted == pq::ConvertedType::INT_8 ||
             converted == pq::ConvertedType::INT_16 || converted == pq::ConvertedType::INT_32 ||
             converted == pq::ConvertedType::INT_64;
    }
    case type_id::DATE:
      return e.type == pq::Type::INT32 &&
             (logical == pq::LogicalType::DATE || converted == pq::ConvertedType::DATE);
    case type_id::DECIMAL: {
      auto const scale = logical == pq::LogicalType::DECIMAL       ? e.logical_type->scale()
                         : converted == pq::ConvertedType::DECIMAL ? e.decimal_scale
                                                                   : -1;
      return scale == static_cast<std::int32_t>(type.decimal_scale()) &&
             (e.type == pq::Type::INT32 || e.type == pq::Type::INT64 ||
              e.type == pq::Type::FIXED_LEN_BYTE_ARRAY || e.type == pq::Type::BYTE_ARRAY);
    }
    default: return false;
  }
}

/// A statistic of physical type @p type as an integer: little-endian INT32 and INT64, big-endian
/// two's complement byte arrays of up to 16 bytes.
std::optional<__int128_t> decode_integer(std::optional<std::vector<std::uint8_t>> const& bytes,
                                         pq::Type type)
{
  if (!bytes) { return std::nullopt; }
  if (type == pq::Type::INT32 || type == pq::Type::INT64) {
    auto const v = decode(bytes, type);
    if (!v) { return std::nullopt; }
    return *v;
  }
  if ((type != pq::Type::FIXED_LEN_BYTE_ARRAY && type != pq::Type::BYTE_ARRAY) || bytes->empty() ||
      bytes->size() > 16) {
    return std::nullopt;
  }
  __uint128_t v = (*bytes)[0] & 0x80 ? ~__uint128_t{0} : 0;
  for (auto const b : *bytes) {
    v = (v << 8) | b;
  }
  return static_cast<__int128_t>(v);
}

/// Bounds on file column @p e over the row groups of @p metadata that @p reads picks; nullopt
/// when one lacks exact statistics.
template <typename Reads>
std::optional<std::optional<data::value_bounds>> row_group_bounds(pq::FileMetaData const& metadata,
                                                                  pq::SchemaElement const& e,
                                                                  Reads const& reads)
{
  std::optional<data::value_bounds> out;
  for (std::size_t i = 0; i < metadata.row_groups.size(); ++i) {
    auto const& rg = metadata.row_groups[i];
    if (!reads(op::scan::detail::row_group_start_offset(metadata, i))) { continue; }
    auto const* chunk = [&]() -> pq::ColumnChunk const* {
      for (auto const& c : rg.columns) {
        if (c.meta_data.path_in_schema.size() == 1 && c.meta_data.path_in_schema[0] == e.name) {
          return &c;
        }
      }
      return nullptr;
    }();
    if (chunk == nullptr) { return std::nullopt; }
    auto const& stats = chunk->meta_data.statistics;
    if (stats.is_min_value_exact == false || stats.is_max_value_exact == false) {
      return std::nullopt;
    }
    if (stats.null_count && *stats.null_count == rg.num_rows) { continue; }
    auto lo = decode_integer(stats.min_value, e.type);
    auto hi = decode_integer(stats.max_value, e.type);
    // The deprecated min and max order signed, as these physical types compare.
    if (e.type == pq::Type::INT32 || e.type == pq::Type::INT64) {
      if (!lo) { lo = decode_integer(stats.min, e.type); }
      if (!hi) { hi = decode_integer(stats.max, e.type); }
    }
    if (!lo || !hi || *lo > *hi) { return std::nullopt; }
    data::value_bounds const b{*lo, *hi};
    out = out ? data::hull(*out, b) : b;
  }
  return out;
}

}  // namespace

std::size_t plan_scan_column_bounds(op::sirius_physical_operator& root,
                                    key_range_sources const& sources)
{
  std::size_t planned = 0;
  auto const visit    = [&](auto const& self, op::sirius_physical_operator& node) -> void {
    for (auto& child : node.children) {
      if (child) { self(self, *child); }
    }
    if (node.type != T::TABLE_SCAN) { return; }
    auto& scan = node.Cast<op::sirius_physical_table_scan>();
    if (scan.column_bounds) { return; }
    auto const files = sources.files(scan);
    if (files.empty()) { return; }
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers;
    for (auto const& file : files) {
      footers.push_back(sources.footer(file));
      if (!footers.back()) { return; }
    }
    auto const* split = scan.key_range.get();
    auto const num_columns =
      scan.projection_ids.empty() ? scan.column_ids.size() : scan.projection_ids.size();
    auto bounds = std::make_shared<scan_column_bounds>();
    bounds->columns.resize(num_columns);
    bounds->scales.resize(num_columns);
    bool any = false;
    for (std::size_t column = 0; column < num_columns; ++column) {
      auto const file_column = scan_file_column(scan, column);
      if (!file_column) { continue; }
      auto const& [name, type] = *file_column;
      std::optional<data::value_bounds> hull_bounds;
      bool known = true;
      for (std::size_t f = 0; f < footers.size() && known; ++f) {
        auto const* e = top_level_leaf(*footers[f], name);
        if (e == nullptr || !integer_compatible(*e, type)) {
          known = false;
          break;
        }
        auto const reads = [&](std::int64_t start_offset) {
          return split == nullptr || std::ranges::any_of(split->share, [&](auto const& file) {
                   return file.first == f && std::ranges::any_of(file.second, [&](auto const& r) {
                            return r.first == static_cast<std::uint64_t>(start_offset);
                          });
                 });
        };
        auto const b = row_group_bounds(*footers[f], *e, reads);
        if (!b) {
          known = false;
        } else if (*b) {
          hull_bounds = hull_bounds ? data::hull(*hull_bounds, **b) : **b;
        }
      }
      if (!known || !hull_bounds) { continue; }
      bounds->columns[column] = hull_bounds;
      if (type.is_decimal()) {
        bounds->scales[column] = -static_cast<std::int32_t>(type.decimal_scale());
      }
      any = true;
    }
    if (!any) { return; }
    std::string bounded;
    for (std::size_t column = 0; column < num_columns; ++column) {
      if (!bounds->columns[column]) { continue; }
      if (!bounded.empty()) { bounded += ", "; }
      bounded += scan_file_column(scan, column)->first;
    }
    SIRIUS_LOG_INFO("scan of {}: columns bounded by the footers: {}", files.front(), bounded);
    scan.column_bounds = std::move(bounds);
    ++planned;
  };
  visit(visit, root);
  return planned;
}

}  // namespace sirius::planner
