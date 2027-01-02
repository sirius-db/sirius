// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/field_mapping.hpp"
#include "op/scan/paimon/merge_admission.hpp"
#include "op/scan/paimon/sdk_merge_plan.hpp"
#include "op/scan/paimon/sdk_read_plan.hpp"
#include "op/scan/paimon/sdk_row_selection.hpp"

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::physical_read;
using kind = paimon::RowSelection::Type;

// Independent test values for the downstream consumer. No SDK factory,
// manifest planning, index decoding or upstream symbols are implemented.
struct failure {
  bool IsCancelled() const { return false; }
  std::string ToString() const { return "SDK failure"; }
};
template <class T>
struct response {
  T data;
  bool failed = false;
  bool ok() const { return !failed; }
  failure status() const { return {}; }
  T value() && { return std::move(data); }
};

using columns = std::vector<column>;
struct arrow_fields {
  columns owned;
  std::vector<std::string> metadata;
  std::vector<ArrowSchema> fields;
  std::vector<ArrowSchema*> children;
  static inline int live = 0;
  explicit arrow_fields(columns const& source)
    : owned(source), metadata(source.size()), fields(source.size())
  {
    auto const& cols = owned;
    for (size_t i = 0; i < cols.size(); ++i) {
      auto& f     = fields[i];
      auto& data  = metadata[i];
      auto append = [&](int32_t n) { data.append(reinterpret_cast<char const*>(&n), 4); };
      append(1);
      append(9);
      data += "paimon.id";
      auto id = std::to_string(cols[i].id);
      append(id.size());
      data += id;
      f.name     = cols[i].name.c_str();
      f.format   = cols[i].format.c_str();
      f.flags    = cols[i].nullable ? ARROW_FLAG_NULLABLE : 0;
      f.metadata = data.data();
      f.release  = [](ArrowSchema* child) { child->release = nullptr; };
      children.push_back(&f);
    }
    ++live;
  }
  ~arrow_fields() { --live; }
};
response<std::unique_ptr<ArrowSchema>> export_schema(columns const& cols, bool fail = false)
{
  if (fail) return {nullptr, true};
  auto root          = std::make_unique<ArrowSchema>();
  auto owner         = new arrow_fields(cols);
  root->format       = "+s";
  root->private_data = owner;
  root->n_children   = cols.size();
  root->children     = owner->children.data();
  root->release      = [](ArrowSchema* schema) {
    for (int64_t i = 0; i < schema->n_children; ++i) {
      auto* child = schema->children[i];
      if (child->release) child->release(child);
    }
    delete static_cast<arrow_fields*>(schema->private_data);
    schema->release = nullptr;
  };
  return {std::move(root)};
}
TEST_CASE("Exported schema owns temporary column metadata", "[paimon_read_plan]")
{
  auto schema = export_schema(columns{{0, "long temporary column outside SSO", "l", false}}).data;
  auto* child = schema->children[0];
  CHECK(std::string(child->name) == "long temporary column outside SSO");
  CHECK(std::string(child->format) == "l");
  child->release(child);
  CHECK(child->release == nullptr);
  schema->release(schema.get());
  CHECK(schema->release == nullptr);
}
struct bitmap {
  std::vector<int64_t> values;
  int64_t Cardinality() const { return values.size(); }
  auto Begin() const { return values.begin(); }
  auto End() const { return values.end(); }
};
struct selection {
  kind type = kind::ALL;
  std::optional<struct bitmap> bitmap{};
};
column const key{0, "k", "l", false}, value{1, "v", "l", true}, part{2, "p", "l", true};
struct spec {
  paimon::MergeEngine engine = paimon::MergeEngine::DEDUPLICATE;
  bool ignore = false, dv = false, lookup = false;
  columns keys{key}, sequence{};
  auto GetMergeEngine() const { return engine; }
  auto GetPrimaryKeySchema() const { return export_schema(keys); }
  auto GetSequenceFieldSchema() const { return export_schema(sequence); }
  bool IgnoreDelete() const { return ignore; }
  bool UseLookupMerge() const { return lookup; }
  bool HasDeletionVector() const { return dv; }
};
struct caps {
  bool SupportsMerge(spec const& s) const { return supports_merge(s, "k"); }
};
struct file_plan {
  struct meta {
    std::string file_path = "/a";
    int64_t row_count = 10, file_size = 42, schema_id = 0;
    std::optional<int64_t> delete_row_count{0};
  } metadata;
  columns physical{value, key};
  std::vector<paimon::FieldReadInfo> mapping{
    {source::FILE, 1}, {source::PARTITION, 0}, {source::FILE, 0}};
  bool fail = false, predicate = false;
  response<selection> rows{};
  auto const& FileMeta() const { return metadata; }
  std::string FileFormat() const { return "parquet"; }
  auto GetFileReadSchema() const { return export_schema(physical, fail); }
  auto const& FieldMapping() const { return mapping; }
  paimon::Predicate const* GetPushDownPredicate() const
  {
    return predicate ? reinterpret_cast<paimon::Predicate const*>(this) : nullptr;
  }
  auto ReadRowSelection() const { return rows; }
};
struct split_plan {
  struct merge_info {
    spec merge_spec;
    std::vector<paimon::Section> sections;
  };
  columns logical{key, part, value};
  auto GetReadSchema() const { return export_schema(logical); }
  reader type = reader::RAW_FILE;
  std::optional<merge_info> info;
  std::vector<file_plan> files{file_plan{}};
  struct constant {
    int32_t field_id;
    struct literal {
      std::optional<int64_t> number{42};
      paimon::FieldType type = paimon::FieldType::BIGINT;
      auto GetType() const { return type; }
      bool IsNull() const { return !number; }
      template <class T>
      T GetValue() const
      {
        return number.value();
      }
    } value{};
  };
  std::vector<constant> parts{{2}};
  auto GetReadType() const { return type; }
  auto const& Files() const { return files; }
  auto const& Partition() const { return parts; }
  auto GetMergeReadInfo() const { return info ? &*info : nullptr; }
};
struct whole_plan {
  std::vector<split_plan> splits{split_plan{}};
  bool accepted(bool merge = false, bool defer = false) const
  {
    return admit(splits,
                 splits.size(),
                 {{0, "k", "BIGINT", false}, {2, "p", "BIGINT", true}, {1, "v", "BIGINT", true}},
                 {2},
                 caps{},
                 merge,
                 defer,
                 [] {})
      .has_value();
  }
};

struct footer_column {
  std::string name;
  std::optional<int32_t> field_id;
};
using cells = std::vector<std::optional<int64_t>>;
struct host_column {
  int precision, scale;
  cells values;
  int64_t size() const { return static_cast<int64_t>(values.size()); }
};
using host_table = std::vector<std::unique_ptr<host_column>>;
auto broadcast(field const& f, std::optional<int64_t> value, int64_t n)
{
  return std::make_unique<host_column>(host_column{f.precision, f.scale, cells(n, value)});
}

host_table consume(file_mapping const& mapping,
                   std::vector<footer_column> const& footer,
                   std::vector<cells> inputs,
                   int64_t rows,
                   bool numbered = true)
{
  auto order = decode_order(mapping, footer, numbered);
  host_table decoded, output;
  for (auto& values : inputs) {
    auto c    = broadcast(mapping.at(order.at(decoded.size())).target, {}, 0);
    c->values = std::move(values);
    decoded.push_back(std::move(c));
  }
  std::vector<host_column*> originals;
  for (auto& c : decoded)
    originals.push_back(c.get());
  assemble_columns(mapping, order, decoded, output, rows, broadcast, [] {});
  for (size_t i = 0; i < originals.size(); ++i) {
    CHECK_FALSE(decoded[i]);
    CHECK(output[order[i]].get() == originals[i]);
  }
  return output;
}

TEST_CASE("One snapshot maps two writer schemas before visibility and residual projection",
          "[paimon_read_plan][paimon_field_mapping]")
{
  // Use the connector's fixed-width profile. The former amount (ID 5)
  // and its replacement (ID 7) have the same name and physical type.
  whole_plan plan;
  plan.splits.front().logical = {{3, "age", "l", true},
                                 {1, "user_name", "l", true},
                                 key,
                                 part,
                                 {7, "amount", "d:12,2", true},
                                 {6, "price", "l", false}};
  auto& split                 = plan.splits.front();
  split.files.resize(2);
  auto& a      = split.files[0];
  auto& b      = split.files[1];
  a.metadata   = {"/a", 3, 42, 0};
  b.metadata   = {"/b", 3, 42, 2};
  a.physical   = {key, {1, "name", "l", true}, plan.splits.front().logical.back()};
  a.mapping    = {{source::NULL_VALUE, -1},
                  {source::FILE, 1},
                  {source::FILE, 0},
                  {source::PARTITION, 0},
                  {source::NULL_VALUE, -1},
                  {source::FILE, 2}};
  b.physical   = {plan.splits.front().logical[4],
                  key,
                  plan.splits.front().logical.back(),
                  plan.splits.front().logical[1],
                  plan.splits.front().logical[0]};
  b.mapping    = {{source::FILE, 4},
                  {source::FILE, 3},
                  {source::FILE, 1},
                  {source::PARTITION, 0},
                  {source::FILE, 0},
                  {source::FILE, 2}};
  auto logical = schema(split.GetReadSchema());
  auto first   = map_file(a, logical, split.Partition(), false).value();
  auto second  = map_file(b, logical, split.Partition(), false).value();
  auto old     = consume(first,
                         {{"price", 6}, {"amount", 5}, {"k", 0}, {"name", 1}},
                         {{50, 120, 190}, {10, 11, 12}, {100, 101, 102}},
                     3);
  auto current =
    consume(second,
            {{"user_name", 1}, {"price", 6}, {"age", 3}, {"amount", 7}, {"k", 0}},
            {{200, 201, 202}, {140, 190, 80}, {20, 21, 22}, {1200, 1300, 1400}, {13, 14, 15}},
            3);
  CHECK(old[0]->values == cells(3));
  CHECK(old[1]->values == cells{100, 101, 102});
  CHECK(old[4]->values == cells(3));
  CHECK(old[4]->precision == 12);
  CHECK(old[4]->scale == 2);
  CHECK(current[0]->values == cells{20, 21, 22});
  CHECK(current[4]->values == cells{1200, 1300, 1400});
  // Keep the sixth (filter-only) column until after original-file masks.
  std::vector<cells> rows;
  auto project = [&](host_table const& data, selection const& s) {
    auto mask = dv::pack_selection(s, 3, 1, [] {});
    for (size_t i = 0; i < 3; ++i) {
      if ((mask && ((*mask)[0] & (1u << i))) || data[5]->values[i].value() <= 100) continue;
      cells row;
      for (size_t j = 0; j < 5; ++j)
        row.push_back(data[j]->values[i]);
      rows.push_back(std::move(row));
    }
  };
  project(old, {kind::EXCLUDE, bitmap{{1}}});
  project(current, {kind::INCLUDE, bitmap{{1, 2}}});
  CHECK(rows ==
        std::vector<cells>{{std::nullopt, 102, 12, 42, std::nullopt}, {21, 201, 14, 42, 1300}});
  // SDK may report different writer order even for compatible files.
  std::swap(b.physical[0], b.physical[1]);
  b.mapping[2].source_index = 0;
  b.mapping[4].source_index = 1;
  CHECK(map_file(b, logical, split.Partition(), false).value() == second);
  std::vector<file> files{
    {"/a", 42, 3, 0, first}, {"/b", 42, 3, 2, second}, {"/c", 42, 3, 2, second}};
  group_limits limits{8, 1024, 4096, 65536, 128, 1024};
  append_split batch{17, 2, 0, {}, files, append_split::eligibility::independent_append};
  for (auto const& m : first)
    batch.fields.push_back(m.target);
  batch.partition = {{2, 42}};
  REQUIRE_NOTHROW(validate(batch));
  auto wrong               = batch;
  wrong.files[0].schema_id = 2;
  CHECK_THROWS_AS(validate(wrong), std::invalid_argument);
  wrong                                              = batch;
  std::get<field>(wrong.files[1].mapping[0].from).id = 5;
  CHECK_THROWS_AS(validate(wrong), std::invalid_argument);
  CHECK(next_group(files, 6, limits, false).files == 1);
  CHECK(next_group(std::span{files}.subspan(1), 6, limits, false).files == 2);
  // History still cannot bypass production storage qualification.
  CHECK_FALSE(admit(plan.splits,
                    1,
                    {{3, "age", "BIGINT", true},
                     {1, "user_name", "BIGINT", true},
                     {0, "k", "BIGINT", false},
                     {2, "p", "BIGINT", true},
                     {7, "amount", "DECIMAL(12, 2)", true},
                     {6, "price", "BIGINT", false}},
                    {2},
                    caps{},
                    false,
                    false,
                    [] {}));
}

TEST_CASE("Admitted RAW layouts preserve partition values, grants and cancellation",
          "[paimon_read_plan][paimon_field_mapping]")
{
  whole_plan plan;
  plan.splits.front().logical = {part};
  plan.splits.push_back(plan.splits.front());
  plan.splits[1].parts[0].value.number.reset();
  for (auto& split : plan.splits) {
    auto& file = split.files[0];
    file.physical.clear();
    file.mapping = {{source::PARTITION, 0}};
  }
  plan.splits[1].files[0].metadata.file_path = "/b";
  auto prepare                               = [&] {
    return admit(plan.splits, 2, {{2, "p", "BIGINT", true}}, {2}, caps{}, false, false, [] {});
  };
  auto layouts = prepare().value();
  REQUIRE(layouts.size() == 2);
  auto a = layouts.at(0).at(0);
  auto b = layouts.at(1).at(0);
  CHECK(consume(a, {{"k", 0}}, {}, 3)[0]->values == cells(3, 42));
  CHECK(consume(b, {{"k", 0}}, {}, 3)[0]->values == cells(3));
  std::vector<file> files{{"/a", 42, 3, 0, a}, {"/b", 42, 3, 0, b}};
  group_limits limits{8, 1024, 4096, 65536, 128, 1024};
  auto charge = next_group(files, 1, limits, true);
  REQUIRE(charge.files == 1);
  limits.grant_limit = charge.device_bytes - 1;
  CHECK_THROWS_AS(next_group(files, 1, limits, true), std::length_error);
  limits.grant_limit++;
  CHECK(next_group(files, 1, limits, true).files == 1);
  plan.splits.back().files[0].predicate = true;
  CHECK_FALSE(prepare().has_value());

  plan.splits[0].parts.push_back({8});
  plan.splits[0].parts[1].value.number.reset();
  auto& two   = plan.splits[0].files[0];
  two.mapping = {{source::PARTITION, 1}, {source::PARTITION, 0}};
  a = map_file(two, columns{{8, "q", "l", true}, part}, plan.splits[0].Partition(), false).value();
  auto reversed = consume(a, {{"k", 0}}, {}, 3);
  CHECK(reversed[0]->values == cells(3));
  CHECK(reversed[1]->values == cells(3, 42));
  host_table decoded, output;
  int checks = 0;
  CHECK_THROWS_WITH(assemble_columns(a,
                                     {},
                                     decoded,
                                     output,
                                     3,
                                     broadcast,
                                     [&] {
                                       if (++checks == 2) throw std::runtime_error("cancelled");
                                     }),
                    "cancelled");
  REQUIRE(output.size() == 2);
  CHECK(output[0]->values == cells(3));
  CHECK_FALSE(output[1]);
}

TEST_CASE("A zero-column physical projection preserves the verified row domain",
          "[paimon_read_plan][paimon_field_mapping]")
{
  split_plan split;
  auto& file = split.files.front();
  file.physical.clear();
  file.mapping = {{source::PARTITION, 0}, {source::NULL_VALUE, -1}};
  columns logical{part, {7, "amount", "d:15,2", true}};
  for (auto n : {0, 4}) {
    for (auto constant : cells{std::nullopt, -25}) {
      split.parts[0].value.number = constant;
      auto mapping                = map_file(file, logical, split.Partition(), false).value();
      auto table                  = consume(mapping, {{"amount", 5}}, {}, n);
      REQUIRE(table.size() == 2);
      CHECK(table[0]->values == cells(n, constant));
      CHECK(table[1]->values == cells(n));
      CHECK(table[1]->precision == 15);
      CHECK(table[1]->scale == 2);
      if (n) {
        for (auto visibility : {kind::INCLUDE, kind::NONE}) {
          selection selected{visibility, {}};
          if (visibility == kind::INCLUDE) selected.bitmap.emplace().values = {0, 3};
          auto mask = dv::pack_selection(selected, n, 1, [] {});
          cells visible;
          for (int i = 0; i < n; ++i)
            if (!((*mask)[0] & (1u << i))) visible.push_back(table[0]->values[i]);
          CHECK(visible == cells(visibility == kind::NONE ? 0 : 2, constant));
        }
      }
    }
  }
  split.parts[0].value.type = paimon::FieldType::INT;
  CHECK_THROWS_WITH(map_file(file, logical, split.Partition(), false),
                    "Invalid Paimon partition constant");
  split.parts[0].value.type = paimon::FieldType::BIGINT;
  logical[1].nullable       = false;
  CHECK_THROWS_WITH(map_file(file, logical, split.Partition(), false),
                    "Invalid Paimon NULL mapping");
}

TEST_CASE("Missing writer fields and malformed decoded arrays cannot become NULL",
          "[paimon_read_plan][paimon_field_mapping]")
{
  split_plan split;
  auto& f      = split.files[0];
  auto compile = [&] { return map_file(f, columns{key, part, value}, split.Partition(), false); };
  auto layout  = compile().value();
  auto input   = [&](std::vector<footer_column> const& footer, bool ids = true) {
    return decode_order(layout, footer, ids);
  };
  CHECK(input({{"v", {}}, {"k", {}}}, false) == std::vector<size_t>{2, 0});
  CHECK_THROWS(input({{"v", 1}}));
  CHECK_THROWS(input({{"v", {}}, {"k", 0}}, false));
  CHECK_THROWS(input({{"v", 0}, {"k", 1}}));
  CHECK_THROWS(input({{"v", 1}, {"k", 0}, {"v", 1}}));
  CHECK_THROWS(input({{"v", {}}, {"k", {}}, {"k", {}}}, false));
  CHECK_THROWS(input({{"v", {}}, {"k", {}}}));
  CHECK_THROWS(input({{"v", 1}, {"renamed", 0}}));
  auto bad = [&](std::vector<size_t> order, int count, int rows) {
    host_table data, result;
    while (count-- > 0)
      data.push_back(broadcast(layout[0].target, 1, rows));
    assemble_columns(layout, order, data, result, 2, broadcast, [] {});
  };
  CHECK_THROWS(bad({0, 2}, 1, 2));
  CHECK_THROWS(bad({0}, 1, 2));
  CHECK_THROWS(bad({0, 2}, 2, 1));
  CHECK_THROWS(bad({0, 0}, 2, 2));
  CHECK_THROWS(bad({0, 1}, 2, 2));
  CHECK_THROWS(bad({0, 3}, 2, 2));
  f.physical.front().format = "i";
  CHECK_FALSE(compile());
  f.physical.front().format = "l";
  f.mapping[2]              = {source::NULL_VALUE, -1};
  CHECK_THROWS_WITH(compile(), "Invalid Paimon NULL mapping");
  f.physical.erase(f.physical.begin());
  f.mapping[0].source_index = 0;
  layout                    = compile().value();
  CHECK_THROWS(input({{"k", 0}, {"v", 1}}));
  f.mapping.pop_back();
  CHECK_THROWS_WITH(compile(), "Incomplete Paimon field mapping");
}

TEST_CASE("Mapped MERGE retains sequence, kind and key before reduction",
          "[paimon_read_plan][paimon_field_mapping]")
{
  split_plan split;
  auto& f = split.files[0];
  f.physical.push_back({special::VALUE_KIND, "_VALUE_KIND", "c", false});
  f.physical.push_back({special::SEQUENCE_NUMBER, "_SEQUENCE_NUMBER", "l", false});
  f.mapping.push_back({source::FILE, 3});
  f.mapping.push_back({source::FILE, 2});
  auto mapping =
    map_file(f, columns{key, part, value, f.physical[3], f.physical[2]}, split.Partition(), true)
      .value();
  keyed_projection(mapping, true);
  auto table = consume(mapping,
                       {{"v", 1},
                        {"_VALUE_KIND", special::VALUE_KIND},
                        {"k", 0},
                        {"_SEQUENCE_NUMBER", special::SEQUENCE_NUMBER}},
                       {{101, 102}, {0, 3}, {8, 8}, {7, 9}},
                       2);
  REQUIRE(table.size() == 4);
  CHECK(table[0]->values == cells{8, 8});
  CHECK(table[1]->values == cells{7, 9});
  CHECK(table[2]->values == cells{0, 3});
  CHECK(table[3]->values == cells{101, 102});
}

TEST_CASE("Physical plan checks independence and every file before dispatch", "[paimon_read_plan]")
{
  whole_plan plan;
  plan.splits.front().type = reader::TABLE_READ;
  REQUIRE_FALSE(plan.accepted());
  plan.splits.front().type = reader::RAW_FILE;
  REQUIRE_THROWS_WITH(admit(plan.splits, 2, {}, {}, caps{}, false, false, [] {}),
                      "Paimon split count changed");
  REQUIRE_THROWS_WITH(
    admit(plan.splits, 1, {}, {}, caps{}, false, false, [] { throw std::runtime_error("stop"); }),
    "stop");
  auto& files = plan.splits.front().files;
  files.emplace_back();
  auto& second              = files.back();
  second.metadata.file_path = "/b";
  std::swap(second.physical[0], second.physical[1]);
  second.mapping[0].source_index = 0;
  second.mapping[2].source_index = 1;
  REQUIRE(plan.accepted());
  SECTION("later split changes the requested schema")
  {
    plan.splits.emplace_back().logical.front().name = "other";
    CHECK_THROWS_WITH(plan.accepted(), "Paimon logical projection changed");
  }
  SECTION("different read routes")
  {
    plan.splits.emplace_back().type = static_cast<reader>(42);
    CHECK_THROWS_WITH(plan.accepted(), "Unknown Paimon split read type");
  }
  SECTION("invalid source index")
  {
    second.mapping[2].source_index = 2;
    CHECK_THROWS_WITH(plan.accepted(), "Invalid Paimon file field mapping");
  }
  SECTION("unknown mapping")
  {
    second.mapping[2].source = static_cast<source>(42);
    CHECK_THROWS_WITH(plan.accepted(), "Unknown Paimon field source");
  }
  SECTION("RAW selection is deferred only with the mask decoder")
  {
    second.rows.data.type                    = kind::INCLUDE;
    second.rows.data.bitmap.emplace().values = {2};
    CHECK_FALSE(plan.accepted());
    second.rows.failed = true;
#ifdef SIRIUS_PAIMON_DV
    CHECK(plan.accepted(false, true));
#else
    CHECK_FALSE(plan.accepted(false, true));
#endif
  }
  SECTION("mixed plan declines even after valid files")
  {
    plan.splits.emplace_back().type = reader::TABLE_READ;
    CHECK_FALSE(plan.accepted());
    plan.splits.emplace_back().files.front().fail = true;
    CHECK_THROWS_WITH(plan.accepted(), "SDK failure");
  }
  SECTION("deleted and recreated field")
  {
    second.physical[1].id = 3;
    CHECK_THROWS_WITH(plan.accepted(), "Invalid Paimon file field mapping");
  }
  SECTION("nullable historical field requires fallback")
  {
    second.mapping[2] = {source::NULL_VALUE, -1};
    second.physical.pop_back();
    CHECK_FALSE(plan.accepted());
    second.mapping[2].source_index = 0;
    CHECK_THROWS_WITH(plan.accepted(), "Invalid Paimon NULL mapping");
  }
  SECTION("partition ordinal and identity")
  {
    second.mapping[1].source_index = -1;
    CHECK_THROWS_WITH(plan.accepted(), "Invalid Paimon partition mapping");
    plan.splits[0].parts[0].field_id = 1;
    CHECK_THROWS_WITH(plan.accepted(), "Paimon partition identity changed");
  }
  SECTION("unhandled file predicate and extra residual dependency")
  {
    second.predicate = true;
    CHECK_FALSE(plan.accepted());
    second.predicate = false;
    plan.splits.front().logical.push_back({3, "price", "l", true});
    for (auto& f : files)
      f.mapping.push_back({source::NULL_VALUE, -1});
    CHECK_FALSE(plan.accepted());
  }
  SECTION("malformed Arrow field releases schema")
  {
    second.physical[1].id = 0;
    CHECK_THROWS_WITH(plan.accepted(), "Ambiguous Paimon Arrow field");
  }
  SECTION("empty independent scan avoids schema access")
  {
    plan.splits.clear();
    CHECK(plan.accepted());
  }
  CHECK(arrow_fields::live == 0);
}

TEST_CASE("Physical plan advertises only whole-row system-sequence Deduplicate",
          "[paimon_read_plan]")
{
  whole_plan plan;
  auto& split   = plan.splits[0];
  split.type    = reader::MERGE_FILE;
  auto& info    = split.info.emplace();
  info.sections = {{{{{0}}}}};
  auto& file    = split.files[0];
  file.physical.push_back({special::VALUE_KIND, "_VALUE_KIND", "c", false});
  file.physical.push_back({special::SEQUENCE_NUMBER, "_SEQUENCE_NUMBER", "l", false});
  split.logical.push_back(file.physical[3]);
  split.logical.push_back(file.physical[2]);
  file.mapping.push_back({source::FILE, 3});
  file.mapping.push_back({source::FILE, 2});
  REQUIRE(plan.accepted(true));
  REQUIRE_FALSE(plan.accepted(false));
  auto& s       = info.merge_spec;
  auto declines = [&] {
    CHECK_FALSE(plan.accepted(true));
    file.rows.failed = true;
    CHECK_THROWS_WITH(plan.accepted(true), "SDK failure");
    CHECK(arrow_fields::live == 0);
  };
  SECTION("custom sequence")
  {
    s.sequence = {value};
    declines();
  }
  SECTION("nullable key")
  {
    s.keys[0].nullable = true;
    declines();
  }
  SECTION("wrong key ID")
  {
    s.keys[0].id = 4;
    declines();
  }
  SECTION("first row")
  {
    s.engine = paimon::MergeEngine::FIRST_ROW;
    declines();
  }
  SECTION("lookup merge needs a different reducer")
  {
    s.lookup = true;
    declines();
  }
  SECTION("ignore deletes")
  {
    s.ignore = true;
    declines();
  }
  SECTION("DV")
  {
    s.dv = true;
    declines();
  }
  SECTION("missing sequence")
  {
    file.physical.pop_back();
    CHECK_THROWS_WITH(plan.accepted(true), "Invalid Paimon MERGE system field");
  }
  SECTION("RAW deduplicate split still provides reducer inputs")
  {
    split.info.reset();
    split.type = reader::RAW_FILE;
    CHECK(plan.accepted(true));
    std::swap(file.mapping[3], file.mapping[4]);
    CHECK_THROWS_WITH(plan.accepted(true), "Invalid Paimon MERGE system field");
  }
  SECTION("file selection cannot discard losing sequences")
  {
    file.rows.data.type = kind::NONE;
    declines();
  }
}

TEST_CASE("Physical MERGE retains section and nonmonotone file ordinals", "[paimon_read_plan]")
{
  split_plan split;
  split.type     = reader::MERGE_FILE;
  auto& sections = split.info.emplace().sections;
  sections       = {{{{{2, 0}}, {{1}}}}, {{{{3}}, {{4}}}}};
  append_split planned{};
  planned.fields.resize(5);
  planned.projection_count = 4;
  planned.fields[0].name   = "k";
  planned.fields[3].name   = "v";
  planned.partition        = {{2, 42}};
  split.files.resize(5);
  for (size_t i = 0; i < 5; ++i) {
    auto& f     = split.files[i].metadata;
    f.file_path = "/" + std::to_string(i);
    planned.files.push_back({f.file_path, f.file_size, f.row_count, 0});
  }
  auto layout = [&] { return make_merge_layout(split, 5, planned); };
  auto result = layout();
  REQUIRE(result.groups.size() == 2);
  CHECK(result.groups[0].runs == std::vector<std::vector<size_t>>{{2, 0}, {1}});
  CHECK(result.groups[1].runs == std::vector<std::vector<size_t>>{{3}, {4}});
  CHECK(deduplicate_workspace(result, 2) > 0);
  CHECK(merge_layout_host_bytes(result) <= merge_layout_host_bound(planned));
  group_limits limits{5, 4096, 1 << 20, 1 << 20, 128, 8192};
  auto charge = whole_merge_group(planned.files, result, limits);
  CHECK(charge.files == 5);
  limits.device_bytes = charge.device_bytes - 1;
  CHECK_THROWS_AS(whole_merge_group(planned.files, result, limits), std::length_error);
  auto& last   = sections.back().sorted_runs;
  auto rejects = [&] { CHECK_THROWS_AS(layout(), std::invalid_argument); };
  SECTION("duplicate")
  {
    last.back().file_indices = {0};
    rejects();
  }
  SECTION("missing")
  {
    last.pop_back();
    rejects();
  }
  SECTION("out of range")
  {
    last.back().file_indices = {5};
    rejects();
  }
  SECTION("empty run")
  {
    last.back().file_indices.clear();
    rejects();
  }
}

TEST_CASE("RAW visibility uses original 64-bit positions and clears tail bits",
          "[paimon_read_plan]")
{
  auto pack = [](kind type, std::vector<int64_t> values = {}) {
    selection rows{type};
    if (!values.empty()) rows.bitmap = bitmap{std::move(values)};
    return dv::pack_selection(rows, 10, 2, [] {});
  };
  constexpr int64_t high = INT64_C(4294967298);
  std::vector<int64_t> visited;
  dv::visit_positions(
    bitmap{{2, high}}, high + 1, [] {}, [&](auto pos) { visited.push_back(pos); });
  CHECK(visited == std::vector<int64_t>{2, high});
  CHECK_FALSE(pack(kind::ALL));
  CHECK(*pack(kind::NONE) == std::vector<uint8_t>{255, 3});
  CHECK(*pack(kind::INCLUDE, {2, 5, 9}) == std::vector<uint8_t>{219, 1});
  CHECK(*pack(kind::EXCLUDE, {2, 5, 9}) == std::vector<uint8_t>{36, 2});
  for (auto pos : std::vector<int64_t>{-1, 10, INT64_C(4294967298)})
    CHECK_THROWS_AS(pack(kind::EXCLUDE, {pos}), std::invalid_argument);
  for (auto type : {kind::ALL, kind::NONE}) {
    CHECK_THROWS_AS(pack(type, {0}), std::invalid_argument);
    CHECK_THROWS_AS(dv::pack_selection(selection{type, bitmap{}}, 10, 2, [] {}),
                    std::invalid_argument);
  }
  for (auto type : {kind::INCLUDE, kind::EXCLUDE})
    CHECK_THROWS_AS(pack(type), std::invalid_argument);
  CHECK_THROWS_AS(pack(static_cast<kind>(99)), std::invalid_argument);
  CHECK_THROWS_AS(dv::pack_selection(selection{kind::NONE}, 10, 1, [] {}), std::length_error);
  CHECK_THROWS_AS(dv::pack_selection(selection{kind::NONE}, INT64_C(4294967298), 2, [] {}),
                  std::length_error);
  CHECK_THROWS_WITH(
    dv::pack_selection(selection{}, 10, 2, [] { throw std::runtime_error("stop"); }), "stop");
}

TEST_CASE("MERGE checks decoded order across batches, files and sections", "[paimon_read_plan]")
{
  merge_layout layout{};
  layout.decoded_bounds = true;
  layout.files  = {{"/b", 2, {}, {}}, {"/c", 2, {}, {}}, {"/a", 4, {}, {}}, {"/d", 2, {}, {}}};
  layout.groups = {{{{2, 0}, {1}}}, {{{3}}}};
  validate_merge_groups(layout, 2);
  auto first = [&](std::array<int64_t, 8> ends) {
    return merge_detail::validate_endpoints(
      layout, {}, layout.groups[0], ends, [](size_t i) { return i == 2 ? 2u : 1u; });
  };
  auto last = first({-4, -3, -1, 0, 1, 2, 0, 5});
  REQUIRE(last == 5);
  CHECK_THROWS_WITH(first({-4, -3, -3, 0, 1, 2, 0, 5}), "Paimon MERGE unordered run");
  CHECK_THROWS_WITH(first({-4, -3, -1, 0, 0, 2, 0, 5}), "Paimon MERGE unordered run or section");
  auto second = [&](int64_t begin) {
    return merge_detail::validate_endpoints(
      layout, last, layout.groups[1], std::array{begin, INT64_MAX}, [](size_t) { return 1u; });
  };
  CHECK(second(6) == INT64_MAX);
  CHECK_THROWS_WITH(second(5), "Paimon MERGE unordered run or section");
}

}  // namespace
