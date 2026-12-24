// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/sdk_merge_plan.hpp"

#include <arrow/c/abi.h>

#include <cstring>

namespace {
using namespace sirius::op::scan::paimon_parquet;
struct mock_column {
  int32_t id;
  std::string name, format;
  bool nullable;
};
struct schema_result {
  std::unique_ptr<ArrowSchema> data;
  bool failed = false;
  bool ok() const { return !failed; }
  std::unique_ptr<ArrowSchema> value() && { return std::move(data); }
};
struct arrow_holder {
  std::vector<mock_column> owned;
  std::vector<std::string> metadata;
  std::vector<ArrowSchema> fields;
  std::vector<ArrowSchema*> children;
  explicit arrow_holder(std::vector<mock_column> const& cols)
    : owned(cols), metadata(cols.size()), fields(cols.size())
  {
    for (std::size_t i = 0; i < owned.size(); ++i) {
      auto& meta  = metadata[i];
      auto append = [&](int32_t n) { meta.append(reinterpret_cast<char const*>(&n), 4); };
      append(1);
      append(9);
      meta += "paimon.id";
      auto id = std::to_string(owned[i].id);
      append(static_cast<int32_t>(id.size()));
      meta += id;
      auto& f    = fields[i];
      f.name     = owned[i].name.c_str();
      f.format   = owned[i].format.c_str();
      f.flags    = owned[i].nullable ? ARROW_FLAG_NULLABLE : 0;
      f.metadata = meta.data();
      f.release  = [](ArrowSchema* child) { child->release = nullptr; };
      children.push_back(&f);
    }
  }
};
schema_result export_arrow_schema(std::vector<mock_column> const& cols, bool fail = false)
{
  if (fail) return {nullptr, true};
  auto root          = std::make_unique<ArrowSchema>();
  auto* holder       = new arrow_holder(cols);
  root->format       = "+s";
  root->private_data = holder;
  root->n_children   = static_cast<int64_t>(cols.size());
  root->children     = holder->children.data();
  root->release      = [](ArrowSchema* s) {
    for (int64_t i = 0; i < s->n_children; ++i)
      if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
    delete static_cast<arrow_holder*>(s->private_data);
    s->release = nullptr;
  };
  return {std::move(root), false};
}
struct input_file {
  std::string file_path;
  int64_t file_size = 256, row_count = 2, schema_id = 0;
  std::optional<int64_t> delete_row_count{0};
  auto const& FileMeta() const { return *this; }
  std::string_view format = "parquet";
  std::string_view FileFormat() const { return format; }
};
struct scheduled_split {
  struct field {
    std::string name;
  };
  struct partition_value {
    int32_t field_id;
    std::optional<int64_t> value;
  };
  struct file {
    std::string path;
    int64_t file_size, row_count, schema_id;
  };
  std::vector<field> fields;
  std::vector<partition_value> partition;
  std::vector<file> files;
  auto const& projection() const { return fields; }
};
struct split_input {
  using type = paimon::SplitReadDescriptor::ReadType;
  struct merge {
    struct spec {
      paimon::MergeEngine engine = paimon::MergeEngine::DEDUPLICATE;
      bool ignore{}, lookup{}, dv{}, fail_pk{}, fail_seq{};
      std::vector<mock_column> keys{{0, "key", "l", false}}, sequence{};
      auto GetMergeEngine() const { return engine; }
      bool IgnoreDelete() const { return ignore; }
      bool UseLookupMerge() const { return lookup; }
      bool HasDeletionVector() const { return dv; }
      auto GetPrimaryKeySchema() const { return export_arrow_schema(keys, fail_pk); }
      auto GetSequenceFieldSchema() const { return export_arrow_schema(sequence, fail_seq); }
    } merge_spec;
    std::vector<paimon::Section> sections;
  } info;
  std::vector<paimon::PartitionValue> parts;
  std::vector<input_file> files;
  type route = type::MERGE_FILE;
  auto GetReadType() const { return route; }
  auto GetMergeReadInfo() const { return route == type::RAW_FILE ? nullptr : &info; }
  auto const& Files() const { return files; }
  auto const& Partition() const { return parts; }
};

TEST_CASE("Paimon MERGE binds the physical plan to the scheduled files and partition",
          "[paimon_sdk_merge]")
{
  using paimon::Literal;
  split_input input;
  input.files         = {{"/late"}, {"/delta"}, {"/early"}};
  input.parts         = {{3, Literal(int64_t{10})}, {2, Literal(int64_t{10})}};
  input.info.sections = {{{{{2, 0}}, {{1}}}}};
  scheduled_split plan;
  plan.fields.resize(4);
  plan.fields[0].name = "key";
  plan.fields[3].name = "value";
  plan.partition      = {{3, 10}, {2, 10}};
  for (auto const& f : input.files)
    plan.files.push_back({f.file_path, f.file_size, f.row_count, f.schema_id});
  auto build  = [&] { return make_merge_layout(input, 2, plan); };
  auto reject = [&] { CHECK_THROWS_AS(build(), std::invalid_argument); };
  SECTION("owned layout preserves nonmonotone file ordinals")
  {
    auto layout = build();
    input       = {};
    plan        = {};
    REQUIRE(layout.groups.size() == 1);
    CHECK(layout.groups.front().runs == std::vector<std::vector<size_t>>{{2, 0}, {1}});
    CHECK(layout.names[0] == "key");
    CHECK(layout.names[1] == "value");
    CHECK(layout.files[2].path == "/early");
    CHECK(layout.decoded_bounds);
  }
  SECTION("separate ordered sections preserve their own ordinals")
  {
    input.info.sections = {{{{{2, 0}}}}, {{{{1}}}}};
    auto result         = build();
    REQUIRE(result.groups.size() == 2);
    CHECK(result.groups[0].runs == std::vector<std::vector<size_t>>{{2, 0}});
    CHECK(result.groups[1].runs == std::vector<std::vector<size_t>>{{1}});
  }
  SECTION("external deletion vector in merge spec")
  {
    input.info.merge_spec.dv = true;
    reject();
  }
  SECTION("non-deduplicate merge engines")
  {
    for (auto engine : {paimon::MergeEngine::FIRST_ROW, static_cast<paimon::MergeEngine>(99)}) {
      input.info.merge_spec.engine = engine;
      reject();
    }
  }
  SECTION("ignore delete or lookup merge in merge spec")
  {
    input.info.merge_spec.ignore = true;
    reject();
    input.info.merge_spec.ignore = false;
    input.info.merge_spec.lookup = true;
    reject();
  }
  SECTION("user-defined sequence field in merge spec")
  {
    input.info.merge_spec.sequence = {{1, "seq", "l", false}};
    reject();
    input.info.merge_spec.sequence.clear();
    input.info.merge_spec.fail_seq = true;
    reject();
  }
  SECTION("unsupported primary key schema in merge spec")
  {
    input.info.merge_spec.keys.clear();
    reject();
    input.info.merge_spec.keys = {{0, "key", "l", false}, {1, "extra", "l", false}};
    reject();
    input.info.merge_spec.keys = {{0, "key", "l", true}};
    reject();
    input.info.merge_spec.keys = {{0, "key", "i", false}};
    reject();
    input.info.merge_spec.keys = {{2, "key", "l", false}};
    reject();
    input.info.merge_spec.keys = {{0, "other", "l", false}};
    reject();
    input.info.merge_spec.fail_pk = true;
    reject();
  }
  SECTION("empty key name")
  {
    plan.fields[0].name.clear();
    reject();
  }
  SECTION("empty value name")
  {
    plan.fields[3].name.clear();
    reject();
  }
  SECTION("duplicate name")
  {
    plan.fields[3].name = plan.fields[0].name;
    reject();
  }
  SECTION("different format")
  {
    input.files[0].format = "orc";
    reject();
  }
  SECTION("missing projected value")
  {
    plan.fields.pop_back();
    reject();
  }
  SECTION("equal values with swapped field IDs")
  {
    std::swap(input.parts[0], input.parts[1]);
    reject();
  }
  SECTION("duplicate partition ID")
  {
    input.parts[0].field_id = plan.partition[0].field_id = 2;
    reject();
  }
  SECTION("different partition value")
  {
    plan.partition[0].value = 20;
    reject();
  }
  SECTION("missing partition value")
  {
    input.parts.clear();
    reject();
  }
  SECTION("wrong partition type")
  {
    input.parts[0].value = Literal(int32_t{10});
    reject();
  }
  SECTION("null key")
  {
    input.parts[0].value = Literal(paimon::FieldType::BIGINT);
    reject();
  }
  SECTION("substituted file")
  {
    std::swap(input.files[0], input.files[1]);
    reject();
  }
  SECTION("different writer")
  {
    ++input.files[0].schema_id;
    reject();
  }
  SECTION("different length")
  {
    ++input.files[0].file_size;
    reject();
  }
  SECTION("different row count")
  {
    ++input.files[0].row_count;
    reject();
  }
  SECTION("independent files do not imply inter-file ordering")
  {
    input.route = split_input::type::RAW_FILE;
    auto layout = make_merge_layout(input, 3, plan);
    REQUIRE(layout.groups.size() == 1);
    CHECK(layout.groups[0].runs == std::vector<std::vector<size_t>>{{0}, {1}, {2}});
    CHECK_THROWS_AS(build(), std::length_error);
    input.files[0].delete_row_count = 1;
    reject();
    input.files[0].delete_row_count.reset();
    reject();
  }
  SECTION("different route")
  {
    input.route = split_input::type::TABLE_READ;
    reject();
  }
  SECTION("missing section")
  {
    input.info.sections.clear();
    reject();
  }
  SECTION("empty run")
  {
    input.info.sections[0].sorted_runs[0].file_indices.clear();
    reject();
  }
  SECTION("repeated ordinal")
  {
    input.info.sections[0].sorted_runs[0].file_indices[0] = 1;
    reject();
  }
  SECTION("missing ordinal")
  {
    input.info.sections[0].sorted_runs.pop_back();
    reject();
  }
  SECTION("out of bounds")
  {
    input.info.sections[0].sorted_runs[0].file_indices[0] = 3;
    reject();
  }
  SECTION("run budget") { CHECK_THROWS_AS(make_merge_layout(input, 1, plan), std::length_error); }
}
}  // namespace
