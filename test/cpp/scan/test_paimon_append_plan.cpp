// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "scan/paimon_plan_test_helpers.hpp"
#include "sirius/message_exception.hpp"
#include "utils/scoped_temp_directory.hpp"

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
#include "op/scan/paimon/dv_index_stream.hpp"
#include "op/scan/paimon/sdk_read_plan.hpp"

#include <paimon/api.h>
#include <paimon/io/byte_array_input_stream.h>
#endif

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_plan_test;
namespace fs = std::filesystem;

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
TEST_CASE("Paimon authorizes only snapshot-bound and historical append snapshots",
          "[paimon_append_plan]")
#else
TEST_CASE("Paimon plans bound and historical append snapshots without authorizing direct reads",
          "[paimon_append_plan]")
#endif
{
  planner p;
  for (int snapshot : {2, 1}) {
    p.metadata.snapshot_id = snapshot;
    auto plan              = p.run();
    REQUIRE(plan->snapshot_id == snapshot);
    REQUIRE(plan->schema_id == 0);
    REQUIRE(plan->admission == planned);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    REQUIRE(plan->raw_splits.size() == 1);
    auto const& split = *plan->raw_splits.front();
    REQUIRE(split.snapshot_id == snapshot);
    REQUIRE(split.files.size() == size_t(snapshot));
    REQUIRE(split.projection().size() == 2);
    REQUIRE(split.fields[0].id == 1);
    REQUIRE(split.fields[1].id == 0);
#endif
    REQUIRE(plan->fields.size() == 2);
    REQUIRE(plan->fields[0].name == "amount");
    REQUIRE(plan->fields[0].nullable);
    REQUIRE(plan->fields[1].id == 0);
    REQUIRE_FALSE(plan->fields[1].nullable);
    REQUIRE(plan->splits.size() == 1);
    CHECK(plan->splits.front().admission == plan->admission);
    auto const& files = plan->splits[0].files;
    REQUIRE(files.size() == size_t(snapshot));
    for (auto const& f : files) {
      INFO(f.path);
      REQUIRE(fs::file_size(f.path) == uint64_t(f.file_size));
      REQUIRE(f.schema_id == 0);
      auto const first =
        f.path ==
        (p.root / "bucket-0/data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet").string();
      if (!first)
        REQUIRE(f.path ==
                (p.root / "bucket-0/data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet").string());
      REQUIRE(f.row_count == (first ? 3 : 1));
      if (snapshot == 1) REQUIRE(first);
    }
  }
}

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
TEST_CASE("Paimon reads fragmented deletion frames and rejects incomplete input",
          "[paimon_append_plan]")
{
  struct fragment : paimon::ByteArrayInputStream {
    using ByteArrayInputStream::ByteArrayInputStream;
    using ByteArrayInputStream::Read;
    paimon::Result<int64_t> Read(char* data, int64_t n) override
    {
      return ByteArrayInputStream::Read(data, std::min<int64_t>(n, 3));
    }
  };
  std::string bytes(1 + 4 + 12 + 4, '\0');
  bytes[0] = 1;
  bytes[4] = 12;
  auto crc = crc32(0, reinterpret_cast<Bytef const*>(bytes.data() + 5), 12);
  for (int i = 0; i < 4; ++i)
    bytes[17 + i] = static_cast<char>(crc >> (24 - 8 * i));
  auto read = [](std::string const& data, bool complete = true) {
    auto source = std::make_unique<fragment>(data.data(), data.size());
    REQUIRE(source->Seek(1, paimon::FS_SEEK_SET).ok());
    detail::dv_index_stream input(std::move(source));
    if (!input.Seek(1, paimon::FS_SEEK_SET).ok()) return false;
    std::array<char, 12> buffer{};
    for (int n : {4, 12, 4}) {
      auto got = input.Read(buffer.data(), n);
      if (!got.ok() || got.value() != n) return false;
      if (!complete && n == 12) break;
    }
    return input.Close().ok();
  };
  REQUIRE(read(bytes));
  // Make the advertised file large enough that available_ alone cannot
  // reject a length that does not fit the SDK's signed length parameter.
  struct large_fragment : fragment {
    using fragment::fragment;
    paimon::Result<int64_t> Length() const override { return int64_t{INT32_MAX} + 10; }
  };
  auto invalid_length = bytes;
  invalid_length[1]   = static_cast<char>(0x80);
  invalid_length[4]   = 0;
  detail::dv_index_stream oversized(
    std::make_unique<large_fragment>(invalid_length.data(), invalid_length.size()));
  REQUIRE(oversized.Seek(1, paimon::FS_SEEK_SET).ok());
  std::array<char, 4> word{};
  CHECK_FALSE(oversized.Read(word.data(), word.size()).ok());
  {
    detail::dv_index_stream cursor(std::make_unique<fragment>(bytes.data(), bytes.size()));
    REQUIRE(cursor.Seek(1, paimon::FS_SEEK_SET).ok());
    std::array<char, 12> buffer{};
    CHECK_FALSE(cursor.Read(buffer.data(), 4, 1).ok());
    int callbacks = 0;
    cursor.ReadAsync(buffer.data(), 4, 1, [&](paimon::Status status) {
      ++callbacks;
      CHECK_FALSE(status.ok());
    });
    CHECK(callbacks == 1);
    for (int n : {4, 12, 4})
      REQUIRE(cursor.Read(buffer.data(), n).ok());
    CHECK(cursor.Close().ok());
  }
  CHECK(detail::valid_dv_path("/t", "/t/index/index-a"));
  for (auto name : {"/t/index/index-",
                    "/t/index/bad",
                    "/t/index/../index/index-a",
                    "/t/index//index-a",
                    "/other/index/index-a"})
    CHECK_FALSE(detail::valid_dv_path("/t", name));
  CHECK_FALSE(detail::valid_dv_path("/t", std::string("/t/index/index-a") + '\0' + "tail"));
  CHECK_FALSE(read(bytes, false));
  CHECK_FALSE(read(bytes.substr(0, bytes.size() - 1)));
  for (auto i : {0, 4, 17}) {
    auto damaged = bytes;
    damaged[i] ^= 1;
    CHECK_FALSE(read(damaged));
  }
  bytes[4] = 11;
  CHECK_FALSE(read(bytes));
  bytes[4] = 12;
  struct flaky_seek final : fragment {
    using fragment::fragment;
    bool fail_once = true;
    paimon::Status Seek(int64_t offset, paimon::SeekOrigin origin) override
    {
      if (offset == 1 && std::exchange(fail_once, false))
        return paimon::Status::IOError("transient seek error");
      return fragment::Seek(offset, origin);
    }
  };
  {
    detail::dv_index_stream unpositioned(std::make_unique<flaky_seek>(bytes.data(), bytes.size()));
    CHECK_FALSE(unpositioned.Seek(1, paimon::FS_SEEK_SET).ok());
    std::array<char, 4> header{};
    CHECK_FALSE(unpositioned.Read(header.data(), 4).ok());
    CHECK(unpositioned.Close().ok());
  }
  {
    detail::dv_index_stream retryable(std::make_unique<flaky_seek>(bytes.data(), bytes.size()));
    REQUIRE_FALSE(retryable.Seek(1, paimon::FS_SEEK_SET).ok());
    REQUIRE(retryable.Seek(1, paimon::FS_SEEK_SET).ok());
    std::array<char, 12> buffer{};
    for (int n : {4, 12, 4}) {
      auto got = retryable.Read(buffer.data(), n);
      REQUIRE(got.ok());
      REQUIRE(got.value() == n);
    }
    CHECK(retryable.Close().ok());
  }
}

TEST_CASE("Paimon validates positions even when the entire file is visible", "[paimon_append_plan]")
{
  using kind = paimon::RowSelection::Type;
  struct positions {
    std::vector<int64_t> values;
    int64_t count;
    auto Begin() const { return values.begin(); }
    auto End() const { return values.end(); }
    auto Cardinality() const { return count; }
  };
  struct selection {
    kind type;
    std::optional<positions> bitmap;
  };
  auto pack = [](kind type, std::optional<positions> bits, size_t budget = 2) {
    return paimon_parquet::dv::pack_selection(selection{type, bits}, 13, budget, [] {});
  };
  CHECK_FALSE(pack(kind::ALL, {}, 0));
  CHECK_FALSE(pack(kind::EXCLUDE, positions{{}, 0}, 0));
  positions all{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 13};
  CHECK_FALSE(pack(kind::INCLUDE, all, 0));
  all.values.back() = 11;
  CHECK_THROWS_AS(pack(kind::INCLUDE, all, 0), std::invalid_argument);
  CHECK_THROWS_AS(pack(kind::EXCLUDE, positions{{1}, 0}, 0), std::invalid_argument);
  CHECK_THROWS_AS(pack(kind::INCLUDE, positions{{13}, 1}), std::invalid_argument);
  CHECK_THROWS_AS(pack(kind::NONE, {}, 1), std::length_error);
  CHECK_THROWS_AS(pack(kind::ALL, positions{{}, 0}), std::invalid_argument);
  CHECK_THROWS_AS(pack(kind::EXCLUDE, {}), std::invalid_argument);
  CHECK(pack(kind::NONE, {}) == std::vector<uint8_t>{0xff, 0x1f});
  CHECK(pack(kind::INCLUDE, positions{{0, 12}, 2}) == std::vector<uint8_t>{0xfe, 0x0f});
  CHECK(pack(kind::EXCLUDE, positions{{0, 12}, 2}) == std::vector<uint8_t>{1, 0x10});
}

struct deferred_mock_part {
  int32_t field_id;
  struct literal {
    paimon::FieldType GetType() const { return paimon::FieldType::BIGINT; }
    bool IsNull() const { return true; }
    template <class T>
    T GetValue() const
    {
      return 0;
    }
  } value{};
};

TEST_CASE("Paimon declines lookup merge before requesting a reader schema", "[paimon_append_plan]")
{
  struct lookup {
    auto GetMergeEngine() const { return paimon::MergeEngine::DEDUPLICATE; }
    bool IgnoreDelete() const { return false; }
    bool UseLookupMerge() const { return true; }
    bool HasDeletionVector() const { return false; }
    paimon::Result<std::unique_ptr<ArrowSchema>> GetPrimaryKeySchema() const
    {
      throw std::logic_error("lookup reached schema resolution");
    }
    auto GetSequenceFieldSchema() const { return GetPrimaryKeySchema(); }
  };
  CHECK_FALSE(physical_read::supports_merge(lookup{}, "k"));

  auto make_key_schema = []() -> paimon::Result<std::unique_ptr<ArrowSchema>> {
    struct holder {
      std::string meta;
      ArrowSchema child{};
      ArrowSchema* child_ptr{&child};
    };
    auto* h         = new holder{};
    auto append_i32 = [&](int32_t v) { h->meta.append(reinterpret_cast<char const*>(&v), 4); };
    append_i32(1);
    append_i32(9);
    h->meta += "paimon.id";
    append_i32(1);
    h->meta += "0";
    h->child = {"l", "k", h->meta.data(), 0, 0, nullptr, nullptr, +[](ArrowSchema* s) {
                  s->release = nullptr;
                }};
    return std::make_unique<ArrowSchema>(ArrowSchema{"+s",
                                                     "",
                                                     nullptr,
                                                     0,
                                                     1,
                                                     &h->child_ptr,
                                                     nullptr,
                                                     +[](ArrowSchema* s) {
                                                       for (int64_t i = 0; i < s->n_children; ++i)
                                                         if (s->children[i]->release)
                                                           s->children[i]->release(s->children[i]);
                                                       delete static_cast<holder*>(s->private_data);
                                                       s->release = nullptr;
                                                     },
                                                     h});
  };
  struct mock_bitmap {
    std::vector<int64_t> values;
    int64_t Cardinality() const { return values.size(); }
    auto Begin() const { return values.begin(); }
    auto End() const { return values.end(); }
  };
  struct mock_selection {
    paimon::RowSelection::Type type = paimon::RowSelection::Type::ALL;
    std::optional<mock_bitmap> bitmap{};
  };
  struct mock_caps {
    bool SupportsMerge(lookup const&) const { return false; }
  };
  struct deferred_file {
    struct meta {
      int64_t row_count;
      int64_t schema_id = 0;
    } m;
    std::vector<paimon::FieldReadInfo> map{{paimon::FieldReadInfo::Source::FILE, 0}};
    std::function<paimon::Result<std::unique_ptr<ArrowSchema>>()> schema;
    auto const& FileMeta() const { return m; }
    std::string FileFormat() const { return "parquet"; }
    auto GetFileReadSchema() const { return schema(); }
    auto const& FieldMapping() const { return map; }
    paimon::Predicate const* GetPushDownPredicate() const { return nullptr; }
    paimon::Result<mock_selection> ReadRowSelection() const
    {
      throw std::logic_error("deferred DV selection evaluated eagerly");
    }
  };
  struct deferred_split {
    struct merge_info {
      lookup merge_spec;
    };
    std::vector<deferred_file> files;
    std::vector<deferred_mock_part> parts;
    std::function<paimon::Result<std::unique_ptr<ArrowSchema>>()> schema;
    auto GetReadType() const { return paimon::SplitReadDescriptor::ReadType::RAW_FILE; }
    merge_info const* GetMergeReadInfo() const { return nullptr; }
    auto const& Files() const { return files; }
    auto const& Partition() const { return parts; }
    auto GetReadSchema() const { return schema(); }
  };
  auto admit_deferred = [&](std::initializer_list<int64_t> counts) {
    std::vector<deferred_split> splits;
    for (auto rows : counts) {
      deferred_file file{{rows, 0}, {{paimon::FieldReadInfo::Source::FILE, 0}}, make_key_schema};
      splits.push_back({{file}, {}, make_key_schema});
    }
    return physical_read::admit(
      splits, splits.size(), {{0, "k", "BIGINT", false}}, {}, mock_caps{}, false, true, [] {});
  };
#ifdef SIRIUS_PAIMON_DV
  CHECK(admit_deferred({4}).has_value());
  auto both = admit_deferred({4, 4});
  REQUIRE(both.has_value());
  paimon_parquet::field const key{0, "k", 0, 0, false};
  paimon_parquet::file_mapping const mapping{{key, key}};
  CHECK((*both == paimon_parquet::plan_mappings{{mapping}, {mapping}}));
#else
  CHECK_FALSE(admit_deferred({4}).has_value());
  CHECK_FALSE(admit_deferred({4, 4}).has_value());
#endif
  CHECK_FALSE(admit_deferred({0}).has_value());
  CHECK_THROWS_WITH(admit_deferred({-1}),
                    Catch::Matchers::ContainsSubstring("Invalid Paimon file row count"));
  // Eligibility is scan-wide. A decline must not mask corruption in a later split.
  CHECK_FALSE(admit_deferred({4, 0}).has_value());
  CHECK_FALSE(admit_deferred({0, 4}).has_value());
  CHECK_THROWS_WITH(admit_deferred({0, -1}),
                    Catch::Matchers::ContainsSubstring("Invalid Paimon file row count"));
}

TEST_CASE("Paimon RAW keeps the grant and checks all writer fields for narrow projections",
          "[paimon_append_plan][paimon_descriptor]")
{
  planner p;
  CHECK(classify_paimon_read(p.metadata, {1}) == paimon_split_decision::raw);
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(p.metadata, {1, 1}); });
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(p.metadata, {2}); });

  auto packed = p.metadata;
  auto at     = packed.schema_json.find('{', packed.schema_json.find(R"("options")"));
  REQUIRE(at != std::string::npos);
  packed.schema_json.insert(at + 1, R"("source.split.target-size":"1 mb",)");
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(packed, {1}); });
  packed.schema_json.insert(at + 1,
                            R"("source.split.open-file-cost":"1 mb","file.compression":"zstd",)");
  packed.options["source.split.target-size"] = "1 mb";
  CHECK(classify_paimon_read(packed, {1}) == paimon_split_decision::raw);
  packed.options["source.split.target-size"] = "1";
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(packed, {1}); });
  auto keyed = p.metadata;
  keyed.options.clear();
  keyed.schema_json =
    R"({"version":3,"id":0,"highestFieldId":1,"partitionKeys":[],"primaryKeys":["key"],
  "fields":[{"id":0,"name":"key","type":"BIGINT NOT NULL"},{"id":1,"name":"payload","type":"BIGINT"}],
  "options":{"file.format":"parquet","manifest.format":"avro","bucket":"3","merge-engine":"deduplicate"}})";
  CHECK(classify_paimon_read(keyed, {1, 0}) == paimon_split_decision::merge);
  keyed.schema_json.insert(keyed.schema_json.find(R"("bucket")"),
                           R"("deletion-vectors.enabled":"true",)");
  CHECK(classify_paimon_read(keyed, {1}) == paimon_split_decision::raw_dv);
  keyed.schema_json.replace(keyed.schema_json.find(R"("id":1)"), 6, R"("id":2)");
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(keyed, {1}); });
  p.env.modules      = load_paimon_append_modules();
  p.metadata.options = {{"file.format", "parquet"}, {"bucket", "-1"}, {"read.batch-size", "2048"}};
  auto plan          = p.run({1});
  REQUIRE(plan->admission == paimon_append_plan::decision::raw);
  REQUIRE(plan->raw_splits.size() == 1);
  auto split = plan->raw_splits.front();
  plan.reset();
  REQUIRE_FALSE(p.retained.expired());
  REQUIRE(split->split_index == 0);
  REQUIRE(split->binding == paimon_parquet::append_split::mapping::same_schema_names);
  REQUIRE(split->projection().size() == 1);
  REQUIRE(split->fields ==
          std::vector<paimon_parquet::field>{{1, "amount", 12, 2, true}, {0, "id", 0, 0, false}});
  REQUIRE(split->files.size() == 2);
  REQUIRE(split->files[0].row_count + split->files[1].row_count == 4);
  refuses(paimon_refusal::pressure, [&] { p.run(); });
  split.reset();
  REQUIRE(p.retained.expired());
  p.metadata.options["snapshot.num-retained.min"] = "101";
  refuses(paimon_refusal::unsupported, [&] { p.run(); });

  sirius::test::scoped_temp_directory temp;
  auto copy = fs::path(temp.directory) / "test.db" / "append_basic";
  fs::create_directories(copy);
  fs::copy(p.root, copy, fs::copy_options::recursive);
  p.metadata.path = copy.string();
  p.metadata.options.clear();
  auto& schema = p.metadata.schema_json;
  auto pos     = schema.find("\"file.format\"");
  REQUIRE(pos != std::string::npos);
  auto const end = schema.find(',', pos);
  REQUIRE(end != std::string::npos);
  schema.erase(pos, end - pos + 1);
  auto const stored = copy / "schema/schema-0";
  std::ofstream(stored) << schema;
  auto check_default = [&] {
    auto accepted = p.run({1});
    REQUIRE(accepted->admission == paimon_split_decision::raw);
    REQUIRE(accepted->splits.size() == 1);
    REQUIRE(accepted->splits.front().admission == paimon_split_decision::raw);
    REQUIRE(accepted->descriptor(0));
    REQUIRE(accepted->raw_splits.size() == 1);
    auto raw = accepted->raw_splits.front();
    accepted.reset();
    REQUIRE_FALSE(p.retained.expired());
    REQUIRE(raw->snapshot_id == 2);
    REQUIRE(raw->files.size() == 2);
    CHECK(raw->files[0].row_count + raw->files[1].row_count == 4);
  };
  check_default();
  REQUIRE(p.retained.expired());

  auto check_stored = [&](std::string const& bytes, char const* reason) {
    std::ofstream(stored) << bytes;
    try {
      p.run({1});
      FAIL("invalid stored version accepted");
    } catch (paimon_planning_error const& e) {
      FAIL("routing refusal replaced schema failure: " << e.what());
    } catch (std::runtime_error const& e) {
      REQUIRE_THAT(std::string(e.what()), Catch::Matchers::ContainsSubstring(reason));
    }
    REQUIRE(p.retained.expired());
  };
  std::string const v3 = R"("version": 3)";
  auto const version   = schema.find(v3);
  REQUIRE(version != std::string::npos);
  auto const original_schema = schema;
  auto const future          = std::string(schema).replace(version, v3.size(), R"("version": 4)");
  schema                     = future;
  std::ofstream(stored) << schema;
  refuses(paimon_refusal::unsupported, [&] { p.run({1}); });
  REQUIRE(p.retained.expired());
  schema = original_schema;
  check_stored(future, "schema mismatch");
  check_stored(std::string(schema).insert(version, R"("version": 4,)"), "Duplicate Paimon key");
  std::ofstream(stored) << schema;

  auto const snapshot = copy / "snapshot/snapshot-2";
  std::ifstream in(snapshot);
  std::string original{std::istreambuf_iterator<char>(in), {}};
  REQUIRE(original.starts_with("{"));
  REQUIRE(original.find("nextRowId") == std::string::npos);
  std::ofstream(snapshot) << R"({"nextRowId":4,)" << original.substr(1);
  auto refused = p.run({1});
  REQUIRE(refused->admission == paimon_split_decision::missing_split_eligibility);
  REQUIRE(refused->raw_splits.empty());
  REQUIRE(refused->splits.empty());
  REQUIRE_FALSE(refused->descriptor(0));
  REQUIRE(p.retained.expired());

  std::ofstream(snapshot) << original;
  check_default();
  REQUIRE(p.retained.expired());
}
#endif

TEST_CASE("Paimon preserves an empty binding and never replaces an expired snapshot",
          "[paimon_append_plan]")
{
  planner p;
  p.metadata.snapshot_id.reset();
  auto empty = plan_paimon_append(p.metadata, {0, 1}, {{}, {}, p.env.limits, {}}, {});
  REQUIRE_FALSE(empty->snapshot_id);
  REQUIRE(empty->splits.empty());
  REQUIRE(empty->fields.at(0).name == "id");
  REQUIRE(empty->admission == paimon_append_plan::decision::empty);
  p.metadata.snapshot_id = 42;
  try {
    p.run();
    FAIL("missing snapshot accepted");
  } catch (paimon_planning_error const&) {
    FAIL("missing snapshot became a routing decision");
  } catch (std::runtime_error const& e) {
    REQUIRE(std::string(e.what()).find("snapshot") != std::string::npos);
  }
  REQUIRE(p.retained.expired());
  p.metadata.snapshot_id = 1;
  REQUIRE(p.run()->snapshot_id == 1);
}

TEST_CASE("Paimon bounds supplied schema before parsing even without a snapshot",
          "[paimon_append_plan]")
{
  planner p;
  if (GENERATE(false, true)) p.metadata.snapshot_id.reset();
  p.metadata.schema_json.resize(1024 * 1024, ' ');
  CHECK(classify_paimon_read(p.metadata, {1}) == paimon_split_decision::raw);
  p.metadata.schema_json += ' ';
  refuses(paimon_refusal::unsupported, [&] { p.run({1}); }, "schema exceeds maximum size");
  CHECK(p.retained.expired());
}

TEST_CASE("Paimon rejects incompatible bindings and field maps before reading data",
          "[paimon_append_plan]")
{
  planner p;
  auto const valid = p.metadata;
  for (auto const& [key, value] :
       std::map<std::string, std::string>{{"merge-engine", "deduplicate"},
                                          {"deletion-vectors.enabled", "true"},
                                          {"data-evolution.enabled", "true"},
                                          {"file.format", "orc"},
                                          {"manifest.format", "parquet"},
                                          {"scan.snapshot-id", "1"},
                                          {"scan.fallback-branch", "other"}}) {
    p.metadata.options = {{key, value}};
    refuses(paimon_refusal::unsupported, [&] { p.run(); });
  }
  for (auto key : {"source.split.target-size", "source.split.open-file-cost"}) {
    for (auto value : {"0", "-1", "10MB", "1x", "9223372036854775808"}) {
      p.metadata.options = {{key, value}};
      refuses(paimon_refusal::unsupported, [&] { p.run(); });
    }
  }
  p.metadata = valid;
  for (auto ids : std::vector<std::vector<int32_t>>{{}, {1, 1}, {0, -1}, {2}})
    refuses(paimon_refusal::unsupported, [&] { p.run(ids); });
  p.metadata.schema_json.replace(p.metadata.schema_json.find("amount"), 6, "renamed");
  REQUIRE_THROWS_WITH(p.run(), Catch::Matchers::ContainsSubstring("schema mismatch"));
  p.metadata           = valid;
  p.metadata.schema_id = 1;
  refuses(paimon_refusal::unsupported, [&] { p.run(); });
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon plans Java uncompressed Avro manifests and enforces the block limit",
          "[paimon_append_plan]")
{
  planner p(sirius::test::test_project_root() /
            "test/cpp/integration/data/paimon_planning/plain.db/uncompressed");
  p.metadata.snapshot_id = 1;
  p.metadata.options     = {{"manifest.compression", "null"}};
  {
    auto plan = p.run({0});
    REQUIRE(plan->splits.size() == 1);
    CHECK(plan->admission == option_route);
    CHECK(plan->splits.front().admission == plan->admission);
    CHECK(plan->raw_splits.size() == size_t(option_route == paimon_split_decision::raw));
    CHECK(bool(plan->descriptor(0)) == (option_route == paimon_split_decision::raw));
    auto const& files = plan->splits.front().files;
    REQUIRE(files.size() == 1);
    CHECK_FALSE(p.retained.expired());
    CHECK(files.front().row_count == 1);
    CHECK(files.front().file_size == 330);
    CHECK(fs::file_size(files.front().path) == uint64_t(files.front().file_size));
    CHECK(files.front().path ==
          (p.root / "bucket-0/data-cacbe2e7-7b59-4074-864b-49e820591c4b-0.parquet").string());
  }
  SECTION("The stored manifest codec alone preserves the same inventory")
  {
    p.metadata.options.clear();
    auto plan = p.run({0});
    REQUIRE(plan->splits.size() == 1);
    CHECK(plan->splits.front().admission == option_route);
    REQUIRE(plan->splits.front().files.size() == 1);
    CHECK(plan->splits.front().files.front().file_size == 330);
    CHECK_FALSE(p.retained.expired());
    CHECK(plan->raw_splits.size() == size_t(option_route == paimon_split_decision::raw));
    CHECK(bool(plan->descriptor(0)) == (option_route == paimon_split_decision::raw));
  }
  SECTION("A read-only manifest codec still requires SDK authorization")
  {
    planner compressed;
    compressed.metadata.options = {{"manifest.compression", "zstd"}};
    auto plan                   = compressed.run();
    REQUIRE(plan->splits.size() == 1);
    REQUIRE(plan->splits.front().files.size() == 2);
    CHECK(plan->admission == option_route);
    CHECK(plan->raw_splits.size() == size_t(option_route == paimon_split_decision::raw));
    CHECK(bool(plan->descriptor(0)) == (option_route == paimon_split_decision::raw));
  }
  SECTION("Conflicting manifest codecs fail before reservation")
  {
    p.metadata.options["manifest.compression"] = "zstd";
    p.env.reserve_pool                         = [](uint64_t) -> std::shared_ptr<void> {
      throw std::logic_error("reserved before checking manifest codec");
    };
    refuses(paimon_refusal::unsupported, [&] { p.run({0}); });
  }
  SECTION("uncompressed output still counts against the block budget")
  {
    p.env.limits.max_block_decompressed_bytes = 1;
    refuses(paimon_refusal::limit, [&] { p.run({0}); });
  }
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon validates corrupt file metadata before zero-row declines", "[paimon_append_plan]")
{
  using namespace std::string_literals;
  sirius::test::scoped_temp_directory temp;
  auto copy = fs::path(temp.directory) / "plain.db" / "uncompressed";
  fs::create_directories(copy);
  fs::copy(sirius::test::test_project_root() /
             "test/cpp/integration/data/paimon_planning/plain.db/uncompressed",
           copy,
           fs::copy_options::recursive);
  planner p(copy);
  p.metadata.snapshot_id = 1;
  auto manifest          = copy / "manifest/manifest-207290e4-9726-4e9c-a8e4-8a9f5786f7e2-0";
  std::ifstream in(manifest, std::ios::binary);
  std::string const original{std::istreambuf_iterator<char>(in), {}};
  auto const suffix = original.find(".parquet");
  REQUIRE(suffix != std::string::npos);
  auto const block = original.rfind("\x02\x84\x03"s, suffix);
  REQUIRE(block != std::string::npos);
  auto const size = suffix + 8;
  REQUIRE(original.substr(size, 3) == "\x94\x05\x02"s);
  auto const name = original.find("data-", block);
  REQUIRE(name < suffix);
  auto write = [&](std::string const& bytes) {
    std::ofstream out(manifest, std::ios::binary);
    out << bytes;
    out.close();
    REQUIRE(out.good());
  };
  auto invalid = [&] {
    CHECK_THROWS_MATCHES(
      p.run({0}), paimon_planning_error, Catch::Matchers::Message("Unsupported Paimon data file"));
    REQUIRE(p.retained.expired());
  };
  write(std::string(original).replace(suffix, 8, ".unknown"));
  invalid();

  // This Java append record ends with a nullable _DELETE_ROW_COUNT (long 0)
  // and six more fields, followed by the 16-byte Avro sync marker.
  auto const deletes = original.size() - 16 - 9;
  REQUIRE(original.substr(deletes, 9) == "\x02\x00\x00\x02\x00\x00\x00\x00\x00"s);
  auto absent = original;
  absent.replace(deletes, 2, 1, '\0');
  absent[block + 1] = '\x82';  // The null union arm shortens the block by one byte.
  write(absent);
  {
    auto plan = p.run({0});
    REQUIRE(plan->admission == option_route);
    REQUIRE(plan->splits.size() == 1);
    REQUIRE(plan->splits.front().files.size() == 1);
    CHECK(plan->splits.front().files.front().row_count == 1);
  }
  REQUIRE(p.retained.expired());

  for (bool empty : {false, true}) {
    CAPTURE(empty);
    auto bytes = original;
    if (empty) bytes[size + 2] = '\0';
    // Changing just the count from 0 to 1 must not authorize a raw append
    // read or hide the invalid statistic behind a zero-row decline.
    write(std::string(bytes).replace(deletes + 1, 1, 1, '\x02'));
    try {
      auto plan = p.run({0});
      FAIL_CHECK("append with deletes returned admission " << static_cast<int>(plan->admission));
    } catch (paimon_planning_error const& e) {
      CHECK(e.reason == paimon_refusal::unsupported);
    }
    REQUIRE(p.retained.expired());

    // Keep the Avro block valid when replacing 330 (two bytes) with 12 or 13.
    auto small = bytes;
    small.replace(size, 2, 1, '\x18');
    small[block + 1] = '\x82';
    write(small);
    invalid();

    // A canonical path inside the table but outside the declared bucket.
    bytes.replace(name, 5, "part/");
    write(bytes);
    CHECK_THROWS_WITH(p.run({0}), "Paimon file outside its expected bucket");
    REQUIRE(p.retained.expired());

    small[size] = '\x1a';
    write(small);
    {
      auto plan = p.run({0});
      if (empty) {
        CHECK(plan->admission == paimon_split_decision::missing_split_eligibility);
        CHECK(plan->splits.empty());
        CHECK(plan->raw_splits.empty());
        CHECK_FALSE(plan->owner);
      } else {
        REQUIRE(plan->admission == option_route);
        REQUIRE(plan->splits.size() == 1);
        REQUIRE(plan->splits.front().files.size() == 1);
        CHECK(plan->splits.front().files.front().file_size == 13);
      }
    }
    REQUIRE(p.retained.expired());
  }

  write(original);
  {
    auto reopened = p.run({0});
    REQUIRE(reopened->admission == option_route);
    REQUIRE(reopened->splits.size() == 1);
    REQUIRE(reopened->splits.front().files.size() == 1);
    CHECK(reopened->splits.front().files.front().file_size == 330);
    CHECK(reopened->splits.front().files.front().row_count == 1);
  }
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon enforces cumulative manifest limits before decoding admitted bytes",
          "[paimon_append_plan]")
{
  planner p;
  p.env.limits = {2, 2, 6214, 2210, 176, 459, 8 << 20};
  REQUIRE(p.run()->splits.size() == 1);
  auto& l = p.env.limits;
  for (auto limit : {&l.max_manifest_list_rows,
                     &l.max_manifest_entry_rows,
                     &l.max_manifest_bytes,
                     &l.max_manifest_file_bytes,
                     &l.max_block_decompressed_bytes,
                     &l.max_snapshot_bytes}) {
    --*limit;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    REQUIRE(p.retained.expired());
    ++*limit;
  }
  l.max_pool_bytes = 4096;
  refuses(paimon_refusal::limit, [&] { p.run(); });
  REQUIRE(p.retained.expired());
  l.max_pool_bytes = 8 << 20;
  REQUIRE(p.run()->snapshot_id == 2);
}

TEST_CASE("Paimon retains the reservation through the last consumer and releases on stop",
          "[paimon_append_plan]")
{
  planner p;
  auto result  = p.run();
  auto delayed = result;
  result.reset();
  REQUIRE_FALSE(p.retained.expired());
  refuses(paimon_refusal::pressure, [&] { p.run(); });
  REQUIRE(delayed->splits.at(0).files.size() == 2);
  delayed.reset();
  REQUIRE(p.retained.expired());
  bool available = GENERATE(true, false);
  CAPTURE(available);
  std::stop_source stop;
  auto reserve       = p.env.reserve_pool;
  p.env.reserve_pool = [&](uint64_t bytes) {
    auto claim = available ? reserve(bytes) : std::shared_ptr<void>{};
    stop.request_stop();
    return claim;
  };
  for (int i = 0; i < 2; ++i) {
    REQUIRE_THROWS_AS(
      plan_paimon_append(
        p.metadata, {0}, p.env, sirius::scan_manager::preparation_stop_token(stop.get_token())),
      sirius::query_interrupted);
    REQUIRE(p.retained.expired());
  }
  p.env.reserve_pool = reserve;
  REQUIRE(p.run()->snapshot_id == 2);
}

TEST_CASE("Paimon checks empty bindings and rejects unsupported inputs before admission",
          "[paimon_append_plan]")
{
  planner p;
  auto const original = p.metadata;
  int requests        = 0;
  p.env.reserve_pool  = [&](uint64_t) -> std::shared_ptr<void> {
    ++requests;
    return {};
  };
  auto reject = [&](int32_t id = 0) {
    refuses(paimon_refusal::unsupported, [&] { p.run({id}); });
    REQUIRE(requests == 0);
    p.metadata = original;
  };
  paimon_parquet::append_split split{};
  split.fields    = {{0, "k", 0, 0, false}, {3, "q", 0, 0, true}, {2, "p", 0, 0, true}};
  split.partition = {{3, 10}, {2, std::nullopt}};
  CHECK_THROWS_AS(split.projection(), std::invalid_argument);
  split.projection_count = 2;
  CHECK_THROWS_AS(split.projection(), std::invalid_argument);
  split.projection_count = 1;
  REQUIRE(split.projection().size() == 1);
  CHECK(split.projection().front().id == 0);
  auto zero         = split.partition;
  zero.back().value = 0;
  CHECK(zero != split.partition);
  p.metadata.partition_equals.emplace(0, 10);
  reject();
  auto keyed = original;
  keyed.schema_json =
    R"({"version":3,"id":0,"highestFieldId":2,"partitionKeys":["p"],"primaryKeys":["p","k"],
    "fields":[{"id":0,"name":"k","type":"BIGINT NOT NULL"},{"id":1,"name":"v","type":"BIGINT"},
              {"id":2,"name":"p","type":"BIGINT NOT NULL"}],
    "options":{"bucket":"1","bucket-key":"k","file.format":"parquet",
               "manifest.format":"avro","merge-engine":"first-row"}})";
  keyed.partition_equals.emplace(2, 10);
  auto classify = [&] { return classify_paimon_read(keyed, {0, 1, 2}); };
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  auto multi = original;
  multi.schema_json =
    R"({"version":3,"id":0,"highestFieldId":3,"partitionKeys":["q","p"],"primaryKeys":[],
    "fields":[{"id":0,"name":"k","type":"BIGINT"},{"id":1,"name":"v","type":"BIGINT"},
              {"id":2,"name":"p","type":"BIGINT"},{"id":3,"name":"q","type":"BIGINT"}],
    "options":{"bucket":"1","bucket-key":"k","file.format":"parquet","manifest.format":"avro"}})";
  multi.partition_equals = {{2, 0}, {3, 20}};
  CHECK(classify_paimon_read(multi, {2}) == paimon_split_decision::raw);
  CHECK(classify_paimon_read(multi, {1, 0}) == paimon_split_decision::raw);
  for (auto key : {R"("p#x")", R"("q%2F")", R"("q\u001f")", R"("q\u007f")"}) {
    CAPTURE(key);
    auto escaped = multi;
    for (int i = 0; i < 2; ++i) {
      auto pos = escaped.schema_json.find(R"("q")");
      REQUIRE(pos != std::string::npos);
      escaped.schema_json.replace(pos, 3, key);
    }
    refuses(
      paimon_refusal::unsupported,
      [&] { classify_paimon_read(escaped, {1, 0}); },
      "Unsupported Paimon partition key");
  }
  multi.partition_equals.emplace(1, 5);
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(multi, {2}); });
  CHECK(classify() == paimon_split_decision::raw_dv);

  auto unbound = keyed;
  unbound.snapshot_id.reset();
  auto empty = plan_paimon_append(unbound, {0, 1, 2}, p.env, {});
  CHECK_FALSE(empty->partition_pruned_empty);
  CHECK_FALSE(empty->owner);
  CHECK(empty->raw_splits.empty());
  refuses(paimon_refusal::unsupported, [&] { plan_paimon_append(keyed, {2, 0, 1}, p.env, {}); });
  auto const keyed_schema = keyed.schema_json;
  auto replace            = [&](std::string const& from, std::string const& to) {
    keyed.schema_json = keyed_schema;
    auto pos          = keyed.schema_json.find(from);
    REQUIRE(pos != std::string::npos);
    keyed.schema_json.replace(pos, from.size(), to);
  };
  for (auto const& [engine, dv] : {std::pair{"first-row", false},
                                   std::pair{"deduplicate", true},
                                   std::pair{"deduplicate", false}}) {
    auto route = dv || std::string_view(engine) == "first-row" ? paimon_split_decision::raw_dv
                                                               : paimon_split_decision::merge;
    replace("first-row", engine);
    auto pos = keyed.schema_json.find(R"("bucket":)");
    REQUIRE(pos != std::string::npos);
    if (dv) keyed.schema_json.insert(pos, R"("deletion-vectors.enabled":"true",)");
    keyed.schema_json.insert(pos, R"("manifest.compression":"zstd","file.compression":"zstd",
          "snapshot.num-retained.min":"10","snapshot.num-retained.max":"50",)");
    CHECK(classify() == route);
    keyed.options["manifest.compression"] = "zstd";
    CHECK(classify() == route);
    keyed.options["manifest.compression"] = "null";
    refuses(paimon_refusal::unsupported, classify);
    keyed.options.erase("manifest.compression");
  }
  for (auto bad : {R"("deletion-vectors.enabled":"true",)",
                   R"("sequence.field":"v",)",
                   R"("manifest.compression":"deflate",)",
                   R"("file.compression":"bad",)",
                   R"("snapshot.num-retained.min":"-1",)"}) {
    replace(R"("bucket":)", std::string(bad) + R"("bucket":)");
    refuses(paimon_refusal::unsupported, classify);
  }
  for (auto const& [from, to] :
       {std::pair{R"(["p","k"])", R"(["v","k"])"},
        std::pair{R"("id":2)", R"("id":1)"},
        std::pair{R"(["p"])", R"(["p","p"])"},
        std::pair{R"("bucket-key":"k")", R"("bucket-key":"p")"},
        std::pair{R"("p","type":"BIGINT NOT NULL")", R"("p","type":"DECIMAL(12, 2) NOT NULL")"}}) {
    replace(from, to);
    refuses(paimon_refusal::unsupported, classify);
  }
  replace("first-row", "deduplicate");
  CHECK(classify() == paimon_split_decision::merge);
  keyed.schema_json.insert(keyed.schema_json.find(R"("bucket":)"),
                           R"("deletion-vectors.enabled":"true",)");
  CHECK(classify() == paimon_split_decision::raw_dv);
#else
  refuses(paimon_refusal::unsupported, classify);
#endif
  CHECK(requests == 0);
  p.metadata.snapshot_id.reset();
  reject(99);
  p.metadata.snapshot_id.reset();
  p.metadata.schema_json = "{}";
  reject();
  p.metadata.snapshot_id.reset();
  p.metadata.options["scan.snapshot-id"] = "2";
  reject();
  p.metadata.path += "$ro";
  reject();
  p.metadata.path = (p.root.parent_path() / "sys" / "snapshots").string();
  reject();
  p.metadata.branch = "other";
  reject();
  for (auto const* key : {"branch", "scan.timestamp-millis", "__paimon.internal.read-optimized"}) {
    CAPTURE(key);
    p.metadata.options[key] = "1";
    reject();
  }
  for (auto const& [key, value] :
       std::map<std::string, std::string>{{"__paimon.internal.read-optimized", "true"},
                                          {"scan.fallback-branch", "other"},
                                          {"scan.mode", "latest"},
                                          {"type", "format-table"},
                                          {"deletion-vectors.enabled", "1"},
                                          {"data-evolution.enabled", "true"}}) {
    CAPTURE(key);
    auto& schema = p.metadata.schema_json;
    auto at      = schema.find('{', schema.find("\"options\""));
    REQUIRE(at != std::string::npos);
    schema.insert(at + 1, "\"" + key + "\":\"" + value + "\",");
    reject();
  }
  auto& schema   = p.metadata.schema_json;
  auto first_key = schema.find('[', schema.find("\"primaryKeys\""));
  REQUIRE(first_key != std::string::npos);
  schema.insert(first_key + 1, "\"id\"");
  reject();
  schema.replace(schema.find("amount"), 6, "id");
  reject();
}
}  // namespace
