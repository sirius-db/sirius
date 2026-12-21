// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/sdk_merge_plan.hpp"

namespace {
using namespace sirius::op::scan::paimon_parquet;
using D = ::paimon::SplitReadDescriptor;
using ::paimon::Literal;
D::Input interval(std::size_t index, int64_t lo, int64_t hi)
{
  return {index, {Literal(lo)}, {Literal(hi)}};
}

TEST_CASE("Paimon binds MERGE partitions before comparing the trimmed key", "[paimon_sdk_merge]")
{
  struct partition_literal {
    int32_t field_id;
    std::optional<int64_t> value;
  };
  std::vector<partition_literal> planned{{2, 10}};
  std::vector<D::PartitionField> actual{{2, Literal(int64_t{10})}};
  std::vector<std::string> partitions{"p"}, primary{"p", "k"};
  auto check = [&] {
    sdk_merge_detail::check_partition(actual, planned, partitions, primary, "k");
  };
  REQUIRE_NOTHROW(check());
  SECTION("same bucket and key range cannot substitute another partition")
  {
    actual.front().value = Literal(int64_t{20});
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
    planned.front().value = 20;
    REQUIRE_NOTHROW(check());
  }
  SECTION("schema order is independent of field id and primary key order")
  {
    // Equal values make a swapped field ID the only mismatch.
    actual.insert(actual.begin(), {3, Literal(int64_t{10})});
    planned.insert(planned.begin(), {3, 10});
    partitions = {"q", "p"};
    primary    = {"p", "k", "q"};
    REQUIRE_NOTHROW(check());
    std::swap(actual[0], actual[1]);
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
    actual[1]  = actual[0];
    planned[0] = planned[1];
    REQUIRE_THROWS_WITH(check(), "Repeated Paimon MERGE partition field");
  }
  SECTION("missing tuple or extra nonpartition primary key")
  {
    primary.push_back("v");
    REQUIRE_THROWS_WITH(check(), "Unsupported Paimon MERGE partition key");
    primary.pop_back();
    actual.clear();
    REQUIRE_THROWS_WITH(check(), "Unsupported Paimon MERGE partition key");
  }
  SECTION("reject the wrong field, type or a null primary key")
  {
    actual[0].field_id = 1;
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
    actual[0] = {2, Literal(int32_t{10})};
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
    actual[0].value = Literal(::paimon::FieldType::BIGINT);
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
    planned[0].value.reset();
    REQUIRE_THROWS_WITH(check(), "Paimon MERGE partition mismatch");
  }
}

TEST_CASE("Paimon SDK merge preserves file ordinals and complete runs", "[paimon_sdk_merge]")
{
  D::Merge merge{D::Rule::DEDUPLICATE_V1, {0}, {}};
  std::vector<D::File> files;
  for (auto name : {"late", "delta", "early"})
    files.push_back({name, 256, 0, 256, "parquet", 0, 2, std::nullopt});
  merge.groups.push_back(
    {{D::Run{{interval(2, -3, -2), interval(0, 4, 5)}}, D::Run{{interval(1, -2, 4)}}}});
  std::array<std::string, 2> names{"key", "value"};
  auto convert = [&] { return sdk_merge_detail::convert(merge, files, names, 2); };
  SECTION("the admitted layout outlives all descriptor storage")
  {
    auto const layout = convert();
    files.clear();
    merge.groups.clear();
    names = {};
    REQUIRE(layout.names[0] == "key");
    REQUIRE(layout.names[1] == "value");
    REQUIRE(layout.files.at(2).path == "early");
    REQUIRE(layout.files.at(2).file_size == 256);
    REQUIRE(layout.files.at(2).min_key == -3);
    REQUIRE(layout.groups.at(0).runs.at(0) == std::vector<std::size_t>{2, 0});
    REQUIRE(deduplicate_workspace(layout, 2) > 0);
  }
  SECTION("descriptor order differs from run order")
  {
    auto layout = convert();
    REQUIRE(layout.files.size() == 3);
    REQUIRE(layout.files[0].path == "late");
    REQUIRE(layout.files[0].min_key == 4);
    REQUIRE(layout.files[2].max_key == -2);
    REQUIRE(layout.groups.size() == 1);
    REQUIRE(layout.groups[0].runs.at(0) == std::vector<std::size_t>{2, 0});
    REQUIRE(layout.groups[0].runs.at(1) == std::vector<std::size_t>{1});
    REQUIRE_THROWS_AS(sdk_merge_detail::convert(merge, files, names, 1), std::length_error);
  }
  SECTION("malformed descriptor")
  {
    auto expect_invalid = [&](char const* reason) {
      REQUIRE_THROWS_MATCHES(convert(), std::invalid_argument, Catch::Matchers::Message(reason));
    };
    SECTION("ambiguous writer names")
    {
      names[1] = names[0];
      expect_invalid("Invalid Paimon MERGE column names");
    }
    SECTION("unknown rule")
    {
      merge.rule = static_cast<D::Rule>(0);
      expect_invalid("Unsupported Paimon MERGE descriptor");
    }
    SECTION("composite key")
    {
      merge.key_field_ids.push_back(1);
      expect_invalid("Unsupported Paimon MERGE descriptor");
    }
    SECTION("wrong key")
    {
      merge.key_field_ids[0] = 1;
      expect_invalid("Unsupported Paimon MERGE descriptor");
    }
    SECTION("partial file")
    {
      --files[1].length;
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("file offset")
    {
      ++files[1].offset;
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("schema change")
    {
      ++files[0].schema_id;
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("unexpected format")
    {
      files[0].format = "orc";
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("deletion file")
    {
      files[0].deletion.emplace();
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("empty file")
    {
      files[0].file_size = files[0].length = 0;
      expect_invalid("Expected a complete Paimon MERGE Parquet file");
    }
    SECTION("multiple groups")
    {
      files.push_back({"tail", 256, 0, 256, "parquet", 0, 2, std::nullopt});
      merge.groups.push_back({{D::Run{{interval(3, 6, 7)}}}});
      expect_invalid("Unsupported Paimon MERGE descriptor");
    }
    SECTION("missing group")
    {
      merge.groups.pop_back();
      expect_invalid("Unsupported Paimon MERGE descriptor");
    }
    SECTION("missing member")
    {
      merge.groups[0].runs[0].inputs.pop_back();
      expect_invalid("Invalid Paimon merge file");
    }
    SECTION("reversed run")
    {
      std::swap(merge.groups[0].runs[0].inputs[0], merge.groups[0].runs[0].inputs[1]);
      expect_invalid("Unordered Paimon files");
    }

    SECTION("too many ordinals across runs")
    {
      merge.groups[0].runs[1].inputs.push_back(interval(1, 6, 7));
      expect_invalid("Invalid Paimon MERGE run size");
    }
    SECTION("bad ordinal")
    {
      merge.groups[0].runs[0].inputs[1] = interval(files.size(), 6, 7);
      expect_invalid("Invalid Paimon MERGE file ordinal");
    }
    SECTION("reused ordinal")
    {
      merge.groups[0].runs[0].inputs[1] = interval(2, 4, 5);
      expect_invalid("Repeated Paimon MERGE file");
    }
    SECTION("wrong bound type")
    {
      merge.groups[0].runs[0].inputs[0].min_key = {Literal(int32_t{-3})};
      expect_invalid("Invalid Paimon MERGE key bound");
    }
    SECTION("missing upper bound")
    {
      merge.groups[0].runs[0].inputs[0].max_key.clear();
      expect_invalid("Invalid Paimon MERGE key bound");
    }
    SECTION("composite lower bound")
    {
      merge.groups[0].runs[0].inputs[0].min_key.emplace_back(int64_t{2});
      expect_invalid("Invalid Paimon MERGE key bound");
    }
    SECTION("null lower bound")
    {
      merge.groups[0].runs[0].inputs[0].min_key = {Literal(::paimon::FieldType::BIGINT)};
      expect_invalid("Invalid Paimon MERGE key bound");
    }
  }
}
}  // namespace
