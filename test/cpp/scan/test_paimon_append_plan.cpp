// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "scan/paimon_test_inputs.hpp"
#include "scan_manager/preparation_fixture.hpp"
#include "sirius/exception.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <paimon/fs/file_system_factory.h>
#include <paimon/memory/memory_pool.h>
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
#include "op/scan/paimon/dv_index_stream.hpp"
#include "op/scan/paimon/sdk_read_plan.hpp"

#include <paimon/api.h>
#include <paimon/catalog/catalog.h>
#include <paimon/io/byte_array_input_stream.h>
#include <paimon/table/source/data_split.h>
#endif

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

namespace {
using namespace sirius::op::scan;
namespace fs = std::filesystem;
struct planner {
  fs::path root;
  paimon_read_metadata metadata{root.string(), "main", {}, 0, 2, {}};
  std::weak_ptr<void> retained;
  paimon_planning_environment env{std::make_shared<int>(1),
                                  {},
                                  {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
                                  [this](uint64_t bytes) -> std::shared_ptr<void> {
                                    REQUIRE(bytes == env.limits.max_pool_bytes);
                                    if (!retained.expired()) return {};
                                    auto grant = std::make_shared<int>(1);
                                    retained   = grant;
                                    return grant;
                                  }};
  explicit planner(fs::path table = sirius::test::paimon_reference_db() / "append_basic")
    : root(std::move(table))
  {
    sirius::test::load_paimon_modules();
    std::ifstream file(root / "schema/schema-0");
    REQUIRE(file.good());
    std::ostringstream json;
    json << file.rdbuf();
    metadata.schema_json = json.str();
    auto local           = paimon::FileSystemFactory::Get("local", metadata.path, {});
    REQUIRE(local.ok());
    env.filesystem = std::move(local).value();
  }
  auto run(std::vector<int32_t> ids = {1, 0}) { return plan_paimon_append(metadata, ids, env, {}); }
};

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
constexpr auto planned = paimon_append_plan::decision::raw;
TEST_CASE("Paimon authorizes only snapshot-bound and historical append snapshots",
          "[paimon_append_plan]")
#else
constexpr auto planned = paimon_append_plan::decision::missing_split_eligibility;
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
template <class F>
void refuses(paimon_refusal expected, F call, char const* detail = nullptr)
{
  try {
    call();
    FAIL("expected the planner to refuse");
  } catch (paimon_planning_error const& error) {
    INFO(error.what());
    REQUIRE(error.reason == expected);
    if (detail) CHECK_THAT(error.what(), Catch::Matchers::ContainsSubstring(detail));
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
  // One V1 frame. The stream checks framing and CRC, not bitmap semantics.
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
      if (offset == 1 && fail_once) {
        fail_once = false;
        return paimon::Status::IOError("transient seek error");
      }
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

  // Verify deferred DV row-selection admission declines 0-row files without
  // calling ReadRowSelection() and rejects negative row counts as corrupt.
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
    h->child.format   = "l";
    h->child.name     = "k";
    h->child.metadata = h->meta.data();
    h->child.flags    = 0;
    h->child.release  = +[](ArrowSchema* s) { s->release = nullptr; };

    auto root          = std::make_unique<ArrowSchema>();
    root->format       = "+s";
    root->name         = "";
    root->n_children   = 1;
    root->children     = &h->child_ptr;
    root->private_data = h;
    root->release      = +[](ArrowSchema* s) {
      for (int64_t i = 0; i < s->n_children; ++i)
        if (s->children[i]->release) s->children[i]->release(s->children[i]);
      delete static_cast<holder*>(s->private_data);
      s->release = nullptr;
    };
    return root;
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
  auto admit_deferred = [&](int64_t row_count) {
    std::vector<deferred_split> splits{
      {{{deferred_file{
         {row_count, 0}, {{paimon::FieldReadInfo::Source::FILE, 0}}, make_key_schema}}},
       {},
       make_key_schema}};
    return physical_read::admit(
      splits, 1, {{0, "k", "BIGINT", false}}, {}, mock_caps{}, false, true, [] {});
  };
#ifdef SIRIUS_PAIMON_DV
  CHECK(admit_deferred(4).has_value());
#else
  CHECK_FALSE(admit_deferred(4).has_value());
#endif
  CHECK_FALSE(admit_deferred(0).has_value());
  CHECK_THROWS_WITH(admit_deferred(-1),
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

  // The physical plan can certify default Parquet for an unkeyed v3 table.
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

  // Reject a future binding before planning. If a catalog normalizes it to v3,
  // a different or ambiguous stored version must still be a hard failure.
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

  // Row tracking is not eligible for independent reads, even with the same files.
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

// The physical plan qualifies explicit codecs and dynamic packing directly.
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
constexpr auto option_route = paimon_split_decision::raw;
#else
constexpr auto option_route = paimon_split_decision::missing_split_eligibility;
#endif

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
  SECTION("an unexpected file extension is rejected before scheduling")
  {
    sirius::test::scoped_temp_directory temp;
    auto copy = fs::path(temp.directory) / "plain.db" / "uncompressed";
    fs::create_directories(copy);
    fs::copy(p.root, copy, fs::copy_options::recursive);
    auto manifest = copy / "manifest/manifest-207290e4-9726-4e9c-a8e4-8a9f5786f7e2-0";
    std::ifstream in(manifest, std::ios::binary);
    std::string const original_bytes{std::istreambuf_iterator<char>(in), {}};
    auto bytes  = original_bytes;
    auto suffix = bytes.find(".parquet");
    REQUIRE(suffix != std::string::npos);
    bytes.replace(suffix, 8, ".unknown");
    std::ofstream(manifest, std::ios::binary) << bytes;
    p.metadata.path = copy.string();
    REQUIRE_THROWS_MATCHES(
      p.run({0}), paimon_planning_error, Catch::Matchers::Message("Unsupported Paimon data file"));
    REQUIRE(p.retained.expired());

    // A 12-byte Parquet envelope has no footer metadata and must be rejected; 13 bytes passes.
    using namespace std::string_literals;
    auto block_size = original_bytes.rfind("\x02\x84\x03"s, suffix);
    REQUIRE(block_size != std::string::npos);
    REQUIRE(original_bytes.substr(suffix + 8, 3) == "\x94\x05\x02"s);
    auto rewrite_size = [&](char zigzag_file_size) {
      auto edited = original_bytes;
      edited.replace(suffix + 8, 2, 1, zigzag_file_size);
      edited[block_size + 1] = '\x82';  // 194 -> 193 bytes after 2-byte -> 1-byte varint.
      std::ofstream(manifest, std::ios::binary) << edited;
    };
    rewrite_size('\x18');  // file_size = 12
    REQUIRE_THROWS_MATCHES(
      p.run({0}), paimon_planning_error, Catch::Matchers::Message("Unsupported Paimon data file"));
    REQUIRE(p.retained.expired());
    rewrite_size('\x1a');  // file_size = 13
    {
      auto min_valid = p.run({0});
      REQUIRE(min_valid->admission == option_route);
      REQUIRE(min_valid->splits.size() == 1);
      CHECK(min_valid->splits.front().files.front().file_size == 13);
    }
    REQUIRE(p.retained.expired());
    {
      auto zero_rows            = original_bytes;
      zero_rows[suffix + 8 + 2] = '\x00';  // row_count = 0
      std::ofstream(manifest, std::ios::binary) << zero_rows;
      auto declined_zero = p.run({0});
      CHECK(declined_zero->admission == paimon_split_decision::missing_split_eligibility);
      CHECK(declined_zero->splits.empty());
      CHECK(declined_zero->raw_splits.empty());
      CHECK_FALSE(declined_zero->owner);
      REQUIRE(p.retained.expired());
    }

    fs::copy_file(
      p.root / "manifest" / manifest.filename(), manifest, fs::copy_options::overwrite_existing);
    REQUIRE(p.run({0})->admission == option_route);
  }
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon enforces cumulative manifest limits before decoding admitted bytes",
          "[paimon_append_plan]")
{
  planner p;
  // Snapshot 2 has two 897-byte manifest lists and two 2210-byte manifests.
  p.env.limits = {/*list_rows=*/2,
                  /*entry_rows=*/2,
                  /*manifest_bytes=*/6214,
                  /*manifest_file_bytes=*/2210,
                  /*block_bytes=*/176,
                  /*snapshot_bytes=*/459,
                  /*pool_bytes=*/8 << 20};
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
  // On the pinned Avro reader the pool refusal is wrapped as Invalid.
  // Keep this distinct from failure to buffer the manifest in the filesystem.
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
  // A physical partition column cannot displace its descriptor constant.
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
  // A non-partition residual must never become an SDK partition filter.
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
  multi.partition_equals.emplace(1, 5);
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(multi, {2}); });
  CHECK(classify() == paimon_split_decision::raw_dv);
  // Classification is only a layout hint. It cannot authorize a read or
  // label a missing snapshot as a successful pruning result.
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
  replace(R"(["p","k"])", R"(["v","k"])");
  refuses(paimon_refusal::unsupported, classify);
  replace(R"(["p"])", R"(["p","p"])");
  refuses(paimon_refusal::unsupported, classify);
  replace(R"("bucket-key":"k")", R"("bucket-key":"p")");
  refuses(paimon_refusal::unsupported, classify);
  replace(R"("p","type":"BIGINT NOT NULL")", R"("p","type":"DECIMAL(12, 2) NOT NULL")");
  refuses(paimon_refusal::unsupported, classify);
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

TEST_CASE("Paimon protects progress and shares spare capacity across two scans",
          "[paimon_append_plan]")
{
  constexpr uint64_t pool = 8 << 20;
  using budget            = paimon_query_budget;
  std::vector<budget::scan_limit> limits{{pool, 6, 8}, {pool, 6, 8}};
  budget::device_limits device{20, 20, 28, UINT64_MAX, 20};
  std::array<budget::plan_limit, 2> bounds{{{6, 8, 12, 2}, {6, 8, 12, 2}}};
  refuses(paimon_refusal::limit, [&] { budget(2 * pool - 1, device, limits); });
  refuses(paimon_refusal::limit,
          [&] { budget(UINT64_MAX, device, {{UINT64_MAX, 1, 1}, {1, 1, 1}}); });

  budget query(2 * pool + 16, device, limits);
  REQUIRE(query.host_request(0) == 2 * pool + 16);
  REQUIRE(query.host_request(1) == 0);
  namespace sm = sirius::scan_manager;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = 2 * pool + 16;
  auto gate            = std::make_shared<sm::preparation_gate>();
  planner a, b;
  a.env.reserve_pool = [&query](uint64_t n) { return query.reserve_pool(0, n); };
  b.env.reserve_pool = [&query](uint64_t n) { return query.reserve_pool(1, n); };
  std::shared_ptr<sm::preparation_admission> admission;
  std::shared_ptr<paimon_append_plan const> probe, build;
  auto request = [&](size_t slot, planner& scan, auto& plan) -> sm::preparation_request {
    return {{{}, {query.host_request(slot)}, true},
            [&](sm::preparation_ledger& ledger) { query.prepare(ledger); },
            [&, slot](auto grant) {
              admission = std::move(grant);
              plan      = scan.run();
              query.register_plan(slot, bounds[slot]);
            },
            [&]() noexcept {
              query.cancel();
              plan.reset();
              admission.reset();
            }};
  };
  std::array requests{request(0, a, probe), request(1, b, build)};
  auto const host = sm::memory_space_id(cucascade::memory::Tier::HOST, 0);
  sm::preparation_ledger unadmitted(provider);
  REQUIRE_THROWS_AS(query.prepare(unadmitted), std::logic_error);
  REQUIRE_THROWS_AS(query.reserve_pool(0, pool), std::logic_error);
  sm::test::test_reservation_provider second;
  sm::preparation_ledger unrelated(second);
  std::array envelope{sm::scan_envelope{{}, {64}, true}};
  REQUIRE(unrelated.admit(envelope, host).deferred);
  REQUIRE_THROWS_AS(query.prepare(unrelated), std::logic_error);
  auto reopen = [&] {
    REQUIRE(provider.outstanding() == 0);
    query = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    CHECK(provider.seen->requests == 2);
    REQUIRE(probe);
    REQUIRE(build);
    CHECK(provider.outstanding() == 1);
  };
  constexpr uint64_t scratch = 64;
  auto bind_parallel         = [&](size_t live = SIZE_MAX) {
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {query.host_request(0)}, true}};
    REQUIRE(ledger.admit(envelope, host).deferred);
    query.prepare(ledger);
    auto left  = query.reserve_pool(0, pool);
    auto right = query.reserve_pool(1, pool);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    for (size_t i : {0, 1})
      query.register_plan(i, {6, 8, 12, 2, 0, scratch, true, i == 0}, i == 0 ? live : SIZE_MAX);
    // Release the ledger itself, not just admission. Only the leases
    // should extend the statement reservation from this point.
    return std::pair{left, right};
  };
  SECTION("A plan may only tighten its own live limit through final retirement")
  {
    bool tighter_at_bind      = GENERATE(false, true);
    limits[0].max_live_groups = tighter_at_bind ? 2 : 1;
    query                     = budget(provider.grant_bytes, device, limits);
    auto pools                = bind_parallel(tighter_at_bind ? 1 : 2);
    auto first                = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).window == 0);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    auto peer = query.reserve_group(1, 1, 1);
    REQUIRE(peer);
    REQUIRE(query.reserve_group(1, 1, 1));
    budget::notify_finished(first);
    CHECK(query.available(0).window == 0);
    CHECK(gate->wake_generation == 0);
    first.reset();
    CHECK(gate->wake_generation == 1);
    REQUIRE(query.reserve_group(0, 1, 1));
  }
  SECTION("Zero live slots fail before publication, including empty plans")
  {
    refuses(paimon_refusal::limit, [&] { query.register_plan(0, {}, 0); });
    CHECK_THROWS_AS(query.require_ready(), std::system_error);
  }
  SECTION("A smaller retry consumes the pending registration without a wake")
  {
    auto pools = bind_parallel();
    auto first = query.reserve_group(0, 5, 8);
    REQUIRE(first);
    auto room = query.available(0);
    REQUIRE(room.device_bytes > 0);
    REQUIRE(room.device_bytes < 8);
    REQUIRE_FALSE(query.reserve_group(0, 1, 8));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto wait = query.statistics(0).wait_ns;
    CHECK(wait > 0);
    CHECK(query.statistics(0).wait_ns >= wait);
    auto smaller = query.reserve_group(0, 1, room.device_bytes);
    REQUIRE(smaller);
    smaller.reset();
    CHECK(query.statistics(0).wait_ns >= wait);
    CHECK(query.statistics(0).wake_count == 0);
    CHECK(gate->wake_generation == 0);
  }
  SECTION("Simultaneous scans compete for a single query permit before GPU execution")
  {
    query      = budget(provider.grant_bytes, device, limits, 1);
    auto pools = bind_parallel();
    std::array<std::shared_ptr<void const>, 2> leases;
    std::barrier start(2);
    auto compete = [&](size_t i) {
      start.arrive_and_wait();
      leases[i] = query.reserve_group(i, 1, 1, {}, 1);
    };
    {
      std::jthread worker(compete, 0);
      compete(1);
    }
    REQUIRE(bool(leases[0]) != bool(leases[1]));
    auto winner = leases[0] ? 0u : 1u;
    CHECK(query.available(1 - winner).window == 1);
    CHECK(query.available(1 - winner).dv_bytes == 0);
    query.cancel();
    CHECK(gate->wake_generation == 1);
    budget::notify_prepared(leases[winner]);
    CHECK(gate->wake_generation == 1);
    CHECK_THROWS_AS(query.reserve_group(1 - winner, 1, 1, {}, 1), std::system_error);
  }
  SECTION("One query DV permit is shared across scans until preparation ends")
  {
    query      = budget(provider.grant_bytes, device, limits, 1);
    auto pools = bind_parallel();
    auto claim = [&](size_t i) { return query.reserve_group(i, 1, 1, {}, 1); };
    auto first = claim(0);
    REQUIRE(first);
    CHECK_FALSE(claim(1));
    CHECK(query.available(1).dv_bytes == 0);
    auto unmasked = query.reserve_group(1, 1, 1);
    REQUIRE(unmasked);
    CHECK(gate->wake_generation == 0);
    budget::notify_prepared(first);
    REQUIRE(gate->wake_generation == 1);
    auto second = claim(1);
    REQUIRE(second);
    REQUIRE_FALSE(claim(0));
    second.reset();
    CHECK(gate->wake_generation == 2);
    auto again = claim(0);
    REQUIRE(again);
    REQUIRE_FALSE(claim(1));
    budget::notify_started(again);
    CHECK(gate->wake_generation == 3);
    REQUIRE(claim(1));
    CHECK(query.statistics(0).peak_query_dv_jobs == 1);
  }
  SECTION("Parallel preparation reserves all axes or waits for the same gate")
  {
    // Two scans share the surplus, but each pool can fit just one full DV.
    auto [left, right] = bind_parallel();
    auto claim         = [&](size_t i) { return query.reserve_group(i, 4, 6, {}, scratch); };
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 1, 1, {}, scratch + 1); });
    CHECK(query.statistics(0).pending_count == 0);
    auto first = claim(0);
    REQUIRE(first);
    auto room = query.available(0);
    REQUIRE(room.window == 1);
    REQUIRE(room.host_bytes >= 4);
    REQUIRE(room.device_bytes >= 6);
    CHECK(room.dv_bytes == 0);
    CHECK_FALSE(claim(0));
    CHECK(query.available(0).host_bytes == room.host_bytes);
    CHECK(query.available(0).device_bytes == room.device_bytes);
    auto peer = query.reserve_group(1, 6, 8, {}, scratch);
    REQUIRE(peer);
    // Scan 1 does not trace. The query peak must still include its grant.
    CHECK(query.statistics(0).peak_query_dv_jobs == 2);
    CHECK(query.statistics(1).peak_live == 0);
    CHECK(gate->wake_generation == 0);
    budget::notify_prepared(first);
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).dv_bytes == scratch);

    // Two workers see the same opening. No GPU execution has started.
    std::array<std::shared_ptr<void const>, 2> next;
    std::barrier start(2);
    auto compete = [&](size_t i) {
      start.arrive_and_wait();
      next[i] = claim(0);
    };
    {
      std::jthread worker(compete, 0);
      compete(1);
    }
    REQUIRE(bool(next[0]) != bool(next[1]));
    auto winner = std::move(next[next[0] ? 0 : 1]);
    budget::notify_prepared(first);
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).window == 0);
    winner.reset();  // Preparation failed before notify_prepared.
    CHECK(gate->wake_generation == 2);
    CHECK(query.available(0).dv_bytes == scratch);
    auto retry = claim(0);
    REQUIRE(retry);
    budget::notify_started(retry);
    CHECK(query.available(0).dv_bytes == scratch);
    CHECK_FALSE(claim(0));  // Device surplus is exhausted. No DV credit is taken.
    CHECK(query.available(0).dv_bytes == scratch);
    budget::notify_finished(retry);
    CHECK(gate->wake_generation == 2);
    query.cancel();
    CHECK(gate->wake_generation == 3);
    CHECK_THROWS_AS(claim(0), std::system_error);
    auto stats = query.statistics(0);
    CHECK(stats.pending_count == 3);
    CHECK(stats.retry_count == 2);
    CHECK(stats.wake_count == 3);
    CHECK(stats.peak_live == 2);
    CHECK(stats.peak_host_bytes == 8);
    CHECK(stats.peak_device_bytes == 12);
    CHECK(stats.peak_dv_bytes == scratch);
    CHECK(query.statistics(1).pending_count == 0);
    CHECK(query.statistics(1).wait_ns == 0);
    left.reset();
    right.reset();
    peer.reset();
    first.reset();
    CHECK(provider.outstanding() == 1);
    retry.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Only complete actual bounds can authorize publication")
  {
    REQUIRE_THROWS_AS(query.require_ready(), std::logic_error);
    query.register_plan(0, {});
    REQUIRE_THROWS_AS(query.available(0), std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::logic_error);
    query.register_plan(1, {});
    query.require_ready();
    CHECK(query.available(0).window == 0);
    REQUIRE_THROWS_AS(query.register_plan(1, {}), std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
  }
  SECTION("Actual floors must fit the grant and strict limits before publication")
  {
    uint64_t room      = 12;
    auto check_refusal = [&](char const* detail = nullptr) {
      provider.grant_bytes          = 2 * pool + room;
      query                         = budget(provider.grant_bytes, device, limits);
      requests[0].envelope.retained = {query.host_request(0)};
      auto bind = [&] { sm::prepare_statement_resources(provider, requests, host, 1); };
      if (bounds[1].window_host_bytes < 6) {
        REQUIRE_THROWS_AS(bind(), std::logic_error);
      } else {
        refuses(paimon_refusal::limit, bind, detail);
      }
      REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
      CHECK(provider.outstanding() == 0);
    };
    SECTION("Retained host floors")
    {
      room = 11;
      check_refusal("required_host_bytes=6 available_host_bytes=5");
    }
    SECTION("Single physical group")
    {
      device.hard = 7;
      check_refusal("unit exceeds scan limit");
    }
    SECTION("Strict statement cap")
    {
      device.strict = 15;
      check_refusal();
    }
    SECTION("Inconsistent window")
    {
      bounds[1].window_host_bytes = 5;
      check_refusal();
    }
  }
  SECTION("Layout construction reserves the whole scan before any groups are claimed")
  {
    // 64 layouts versus two queued groups. Each synthetic layout costs one
    // byte, and construction temporarily needs another four bytes.
    provider.grant_bytes          = 2 * pool + 12 + 64 + 1;
    query                         = budget(provider.grant_bytes, device, limits);
    requests[0].envelope.retained = {query.host_request(0)};
    std::shared_ptr<void const> layouts;
    bounds[0].resident_bytes = 64;
    requests[0].bind         = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      layouts   = query.reserve_resident(0, 68);
      query.register_plan(0, bounds[0]);
    };
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 6, 8);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK_FALSE(query.reserve_group(0, 2, 1));
    auto extra = query.reserve_group(0, 1, 1);
    REQUIRE(extra);
    extra.reset();
    CHECK_FALSE(query.reserve_group(0, 2, 1));
    CHECK(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
    query.cancel();
    budget::notify_finished(first);
    first.reset();
    probe.reset();
    build.reset();
    admission.reset();
    CHECK(provider.outstanding() == 1);
    layouts.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Overlapping layout reservations cannot reuse the same host allowance")
  {
    std::shared_ptr<void const> held;
    auto original    = requests[0].bind;
    requests[0].bind = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      build     = b.run();
      held      = query.reserve_resident(0, 10);
      query.reserve_resident(1, 7);
    };
    refuses(paimon_refusal::limit,
            [&] { sm::prepare_statement_resources(provider, requests, host, 1); });
    CHECK(provider.outstanding() == 1);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    held.reset();
    CHECK(provider.outstanding() == 0);
    requests[0].bind = std::move(original);
    reopen();
  }
  SECTION("Cancellation during layout construction retains backing but forbids publication")
  {
    std::shared_ptr<void const> held;
    requests[0].bind = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      held      = query.reserve_resident(0, 16);
      query.cancel();
      query.register_plan(0, {6, 8, 12, 2, 1});
    };
    REQUIRE_THROWS_AS(sm::prepare_statement_resources(provider, requests, host, 1),
                      std::system_error);
    CHECK(provider.outstanding() == 1);
    held.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("An underestimated or missing construction reservation cannot publish")
  {
    bounds[0].resident_bytes = 3;
    bool precharge           = GENERATE(false, true);
    requests[0].bind         = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      auto held = precharge ? query.reserve_resident(0, 2) : nullptr;
      query.register_plan(0, bounds[0]);
    };
    REQUIRE_THROWS_AS(sm::prepare_statement_resources(provider, requests, host, 1),
                      std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Soft pressure preserves each actual floor without permitting extra device debt")
  {
    auto check_progress = [&] {
      bounds.fill({3, 4, 6, 2});
      provider.grant_bytes          = 2 * pool + 9;
      query                         = budget(provider.grant_bytes, device, limits);
      requests[0].envelope.retained = {query.host_request(0)};
      REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
      query.require_ready();
      query.bind_wakeup(sm::preparation_wakeup{gate});
      auto first = query.reserve_group(0, 3, 4);
      REQUIRE(first);
      budget::notify_started(first);
      CHECK_FALSE(query.reserve_group(0, 1, 1));
      CHECK(query.reserve_group(1, 3, 4));
      CHECK(query.available(0).device_bytes == 0);
      CHECK(query.available(0).positions == 0);
      CHECK(query.available(1).host_bytes == 3);
      CHECK_FALSE(query.reserve_group(1, 4, 4));
      refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 7, 4); });
    };
    SECTION("Share below the sum")
    {
      device.limit_share = 7;
      check_progress();
    }
    SECTION("Trigger below one group")
    {
      device.trigger = 3;
      check_progress();
    }
    SECTION("Stop at the sum")
    {
      device.stop = 8;
      check_progress();
    }
    SECTION("Strict cap at the sum")
    {
      device.strict = 8;
      check_progress();
    }
  }
  SECTION("A one-byte short statement grant cannot expose a packing window")
  {
    --provider.grant_bytes;
    auto decision = sm::prepare_statement_resources(provider, requests, host, 1);
    CHECK_FALSE(decision.deferred);
    CHECK(decision.reason == sm::admission_reason::short_grant);
    CHECK_FALSE(probe);
    CHECK_FALSE(build);
    CHECK(provider.outstanding() == 0);
    REQUIRE_THROWS_AS(query.available(0), std::logic_error);
    ++provider.grant_bytes;
    reopen();
    CHECK(query.available(1).window == 1);
  }
  SECTION("Handle capacity is released only by the last owner of a group")
  {
    limits[0].max_live_groups = 0;
    refuses(paimon_refusal::limit, [&] { budget(provider.grant_bytes, device, limits); });
    bounds.fill({3, 4, 16, 2});
    device.trigger            = 32;
    limits[0].max_live_groups = 2;
    query                     = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).positions == 1);
    auto next = query.reserve_group(0, 1, 1);
    REQUIRE(next);
    CHECK(query.available(0).window == 0);
    CHECK(query.available(0).positions == 0);
    budget::notify_started(next);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_finished(first);
    auto last = first;
    first.reset();
    CHECK(query.available(0).window == 0);
    CHECK(query.available(0).positions == 0);
    CHECK(gate->wake_generation == 0);
    CHECK(query.reserve_group(1, 3, 4));
    last.reset();
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).positions == 1);
    REQUIRE(query.reserve_group(0, 1, 1));
  }
  SECTION("Packing borrows only live surplus and rechecks stale hints at reservation")
  {
    limits.assign(2, {pool, 10, 12});
    bounds.fill({3, 4, 16, 2});
    device.trigger = 32;
    query          = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto room = [&](size_t index, uint64_t h, uint64_t g, size_t window, size_t positions) {
      auto actual = query.available(index);
      CHECK(actual.host_bytes == h);
      CHECK(actual.device_bytes == g);
      CHECK(actual.window == window);
      CHECK(actual.positions == positions);
    };
    room(0, 3, 4, 1, 1);
    auto left = query.reserve_group(0, 3, 4);
    REQUIRE(left);
    room(0, 0, 0, 0, 0);
    budget::notify_started(left);
    room(0, 10, 12, 2, 3);
    auto hint  = query.available(0);
    auto right = query.reserve_group(1, 3, 4);
    REQUIRE(right);
    budget::notify_started(right);
    auto host_heavy = query.reserve_group(1, 5, 1);
    REQUIRE(host_heavy);
    room(0, 5, 11, 2, 1);  // Host credit fits only one floor, device credit fits two.
    host_heavy.reset();
    room(0, 10, 12, 2, 3);
    auto packed = query.reserve_group(1, 4, 5);
    REQUIRE(packed);
    room(0, 6, 7, 2, 1);
    CHECK_FALSE(query.reserve_group(0, hint.host_bytes, hint.device_bytes));
    room(0, 6, 7, 2, 1);
    auto smaller = query.reserve_group(0, 6, 7);
    REQUIRE(smaller);
    room(1, 0, 0, 1, 0);
    CHECK_FALSE(query.reserve_group(1, 3, 4));
    budget::notify_started(smaller);
    auto generation = gate->wake_generation;
    budget::notify_finished(smaller);
    auto delayed = smaller;
    smaller.reset();
    room(1, 0, 0, 1, 0);
    CHECK(gate->wake_generation == generation);
    std::thread([held = std::move(delayed)]() mutable { held.reset(); }).join();
    CHECK(gate->wake_generation == generation + 1);
    room(1, 6, 7, 1, 1);
    packed.reset();
    room(0, 10, 12, 2, 3);
    budget::notify_finished(left);
    CHECK_FALSE(query.reserve_group(0, 10, 12));
    left.reset();
    room(0, 3, 4, 1, 1);
    CHECK_FALSE(query.reserve_group(0, 10, 12));
    REQUIRE(query.reserve_group(0, 3, 4));
    query.cancel();
    REQUIRE_THROWS_AS(query.available(1), std::system_error);
    REQUIRE_THROWS_AS(query.reserve_group(1, 3, 4), std::system_error);
  }
  SECTION("Window and trigger cap packing without multiplying the grant by the slot count")
  {
    limits.assign(2, {pool, 16, 16});
    bounds.fill({3, 4, 7, 2});
    device.trigger = 26;  // Soft target 20 leaves six bytes for the largest group.
    query          = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 1, 2);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).host_bytes == 7);
    CHECK(query.available(0).device_bytes == 6);
    CHECK(query.available(0).positions == 3);  // Balances 12/14, single group only 7/6.
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 8, 1); });
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 1, 7); });
    auto second = query.reserve_group(0, 5, 6);
    REQUIRE(second);
    CHECK(query.available(0).host_bytes == 2);
    CHECK(query.available(0).positions == 2);
    CHECK_FALSE(query.reserve_group(0, 3, 1));
    auto third = query.reserve_group(0, 2, 1);
    REQUIRE(third);
    CHECK(query.available(0).window == 0);
    CHECK(query.reserve_group(1, 3, 4));
    budget::notify_started(second);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).host_bytes == 5);
  }
  SECTION("The trigger reserves the largest actual group across unequal plans")
  {
    device.trigger = 21;  // 21 - 8 - (8 + 4) leaves one device byte.
    bounds[1]      = {3, 4, 6, 2};
    query          = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(1, 3, 4);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(1).positions == 1);  // Partial floor, one small unit fits.
    CHECK_FALSE(query.reserve_group(1, 1, 2));
    auto last = query.reserve_group(1, 1, 1);
    REQUIRE(last);
    CHECK(query.reserve_group(0, 6, 8));
  }
  SECTION("Only first execution frees a queued slot and opens the independent window")
  {
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    REQUIRE_THROWS_AS(budget::notify_started(std::make_shared<int>(1)), std::logic_error);
    REQUIRE_THROWS_AS(budget::notify_started(std::shared_ptr<void const>(first, gate.get())),
                      std::logic_error);
    CHECK(gate->wake_generation == 0);
    budget::notify_started(first);
    CHECK(gate->wake_generation == 1);
    auto second = query.reserve_group(0, 1, 1);
    auto third  = query.reserve_group(0, 1, 1);
    REQUIRE(second);
    REQUIRE(third);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(first);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(third);
    CHECK(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
  }
  SECTION("Independent append groups share the statement host surplus with another active scan")
  {
    bounds.fill({6, 8, 18, 3});
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto left  = query.reserve_group(0, 6, 1);
    auto right = query.reserve_group(1, 6, 1);
    REQUIRE(left);
    REQUIRE(right);
    budget::notify_started(left);
    budget::notify_started(right);
    auto one   = query.reserve_group(0, 1, 1);
    auto two   = query.reserve_group(0, 1, 1);
    auto three = query.reserve_group(0, 1, 1);
    REQUIRE(one);
    REQUIRE(two);
    REQUIRE(three);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto peer = query.reserve_group(1, 1, 1);
    REQUIRE(peer);
    budget::notify_started(two);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    peer.reset();
    CHECK(query.reserve_group(0, 1, 1));
  }
  SECTION("Execution ends before retirement and queued work can restart the scan")
  {
    bounds[0].window_host_bytes = 6;
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 1, 1);
    budget::notify_started(first);
    auto queued = query.reserve_group(0, 6, 1);
    REQUIRE(queued);
    CHECK(query.available(0).positions == 0);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_finished(first);
    budget::notify_finished(first);
    budget::notify_started(first);
    first.reset();
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto retry = queued;
    queued.reset();
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(retry);
    CHECK(query.reserve_group(0, 1, 1));
    budget::notify_finished(retry);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    retry.reset();
    auto next = query.reserve_group(0, 1, 1);
    REQUIRE(next);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    query.cancel();
    auto cancelled = gate->wake_generation;
    budget::notify_started(next);
    budget::notify_finished(next);
    REQUIRE_THROWS_AS(query.reserve_group(1, 1, 1), std::system_error);
    probe.reset();
    build.reset();
    admission.reset();
    CHECK(provider.outstanding() == 1);
    next.reset();
    CHECK(gate->wake_generation == cancelled);
    CHECK(provider.outstanding() == 0);
    reopen();
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto fresh = query.reserve_group(0, 1, 1);
    REQUIRE(fresh);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
  }
  SECTION("A full window refills on a later start without retirement")
  {
    bounds[0] = {6, 8, 48, 8};
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 1, 1);
    budget::notify_started(first);
    std::array<std::shared_ptr<void const>, 8> queued;
    for (auto& group : queued) {
      group = query.reserve_group(0, 1, 1);
      REQUIRE(group);
    }
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto retry = queued.back();
    CHECK(gate->wake_generation == 0);
    budget::notify_started(retry);
    CHECK(gate->wake_generation == 1);
    budget::notify_finished(first);
    auto replacement = query.reserve_group(0, 1, 1);
    REQUIRE(replacement);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(retry);
    CHECK(gate->wake_generation == 1);
    budget::notify_finished(retry);
    replacement.reset();
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
  }
  SECTION("An unstarted probe cannot borrow and shared credit wakes the waiting peer")
  {
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto probe_group = query.reserve_group(0, 6, 8);
    auto build_group = query.reserve_group(1, 6, 8);
    REQUIRE(probe_group);
    REQUIRE(build_group);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    budget::notify_started(build_group);
    CHECK(gate->wake_generation == 0);
    auto extra = query.reserve_group(1, 4, 4);
    REQUIRE(extra);
    budget::notify_started(probe_group);
    CHECK(gate->wake_generation == 1);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    budget::notify_started(extra);
    budget::notify_finished(extra);
    CHECK(gate->wake_generation == 1);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    extra.reset();
    CHECK(gate->wake_generation == 2);
    CHECK(query.reserve_group(0, 4, 4));
  }
  SECTION("The consumer takes the first batch before execution unblocks the next claim")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    bounds[0].window  = 1;
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    auto out = std::make_shared<pt::sink>();
    std::array<std::shared_ptr<void const>, 2> live;
    int next   = 0;
    bool taken = false, parked = false, started = false;
    pt::fixture f(1, 4, sm::k_interrupt_check_interval, sm::preparation_options{1, 4, 4, 1});
    f.source(
      std::make_shared<pt::accumulator>(1),
      out,
      [&]() -> coordinator::claim_result {
        if (next == 2) return sm::preparation_exhausted{};
        live[next] = query.reserve_group(0, 4, 4);
        if (!live[next]) {
          if (taken) parked = true;
          return sm::preparation_pending{};
        }
        return coordinator::job{[id = next++] { return std::make_unique<pt::tagged>(id); }, {}};
      },
      {},
      [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    f.coordinator.before_control_wait_for_testing([&] {
      if (!taken && out->count() == 1) {
        out->consume();
        taken = true;
      } else if (parked && !started) {
        started = true;
        budget::notify_started(live[0]);
      }
    });
    auto guard = f.shutdown_guard();
    f.start();
    REQUIRE(out->await_closed());
    f.finish();
    CHECK_FALSE(f.completion.has_error());
    CHECK(taken);
    CHECK(parked);
    CHECK(started);
    REQUIRE(live[0]);
    REQUIRE(live[1]);
    CHECK(out->published == std::vector<int>{0, 1});
    budget::notify_finished(live[0]);
  }
  SECTION("A failed second binding releases the first plan and the statement grant")
  {
    bool rolled_back = false;
    auto bind        = [&] {
      return sm::prepare_statement_resources(provider, requests, host, 1, &rolled_back);
    };
    SECTION("Expired snapshot")
    {
      b.metadata.snapshot_id = 42;
      REQUIRE_THROWS_WITH(bind(), Catch::Matchers::ContainsSubstring("snapshot"));
      b.metadata.snapshot_id = 2;
    }
    SECTION("Permanent pool limit")
    {
      b.env.limits.max_pool_bytes = pool + 1;
      refuses(paimon_refusal::limit, bind);
      b.env.limits.max_pool_bytes = pool;
    }
    REQUIRE(rolled_back);
    CHECK_FALSE(probe);
    CHECK_FALSE(build);
    CHECK_FALSE(admission);
    reopen();
  }
  SECTION("Normal early completion stops planning without interrupting the query")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    auto out          = std::make_shared<pt::sink>();
    pt::fixture f(1);
    auto entered = f.make_hold();
    f.source(std::make_shared<pt::accumulator>(1),
             out,
             [&, sent = false]() mutable -> coordinator::claim_result {
               if (std::exchange(sent, true)) return sm::preparation_exhausted{};
               return coordinator::job{
                 [&](sm::preparation_stop_token stop) -> std::unique_ptr<pt::tagged> {
                   entered->wait();
                   plan_paimon_append(a.metadata, {0}, a.env, stop);
                   throw std::logic_error("normal EOS did not stop planning");
                 }};
             });
    auto guard = f.shutdown_guard();
    f.start();
    REQUIRE(entered->await());
    f.coordinator.request_stop(sm::stop_reason::normal_eos);
    entered->release();
    f.finish();
    CHECK_FALSE(f.completion.has_error());
    CHECK(out->published.empty());
    CHECK(out->close_calls == 1);
    CHECK(f.coordinator.snapshot().phase == coordinator::lifecycle::quiescent);
    CHECK(provider.outstanding() == 0);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    REQUIRE(probe);
    REQUIRE(build);
  }
  SECTION("The coordinator preserves actual split boundaries under count and byte pressure")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    bool count        = GENERATE(false, true);
    CAPTURE(count);
    a.metadata.options = {{"source.split.target-size", "1"}, {"source.split.open-file-cost", "1"}};
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    auto runtime = admission->consume();
    REQUIRE(probe->splits.size() == 2);
    CHECK(probe->admission == option_route);
    CHECK(probe->raw_splits.size() == (option_route == paimon_split_decision::raw ? 2u : 0u));
    CHECK(build->admission == planned);
    REQUIRE(build->splits.size() == 1);
    REQUIRE(build->splits.front().files.size() == 2);
    std::array names{"data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet",
                     "data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet"};
    for (size_t i = 0; i < 2; ++i) {
      auto const& split = probe->splits[i];
      REQUIRE(split.files.size() == 1);
      CHECK(split.admission == probe->admission);
      CHECK(bool(probe->descriptor(i)) == (option_route == paimon_split_decision::raw));
      CHECK(split.files[0].path == (a.root / "bucket-0" / names[i]).string());
      CHECK(split.files[0].path == build->splits[0].files[i].path);
    }
    // Model an already running input so the initial one-group gate cannot
    // hide the difference between coordinator count and byte pressure.
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto running = query.reserve_group(0, 1, 1);
    budget::notify_started(running);
    // With one job slot both byte claims fit. With two slots only one claim fits.
    auto out       = std::make_shared<pt::sink>();
    size_t next    = 0;
    bool pressured = false, observed = false;
    pt::fixture f(
      2, 4, sm::k_interrupt_check_interval, sm::preparation_options{count ? 1u : 2u, 4, 2, 1});
    auto first = f.make_hold();
    f.source(
      std::make_shared<pt::accumulator>(1),
      out,
      [&, first]() -> coordinator::claim_result {
        if (next == probe->splits.size()) return sm::preparation_exhausted{};
        auto claim = query.reserve_group(0, count ? 3 : 6, count ? 4 : 8);
        if (!claim) {
          pressured = true;
          return sm::preparation_pending{};
        }
        return coordinator::job{
          [first, claim = std::move(claim), index = next++, plan = probe] {
            if (!index) first->wait();
            auto const& file = plan->splits.at(index).files.at(0);
            return std::make_unique<pt::tagged>(int(10 * index + file.row_count));
          },
          {}};
      },
      {},
      [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    f.coordinator.before_control_wait_for_testing([&, first] {
      if (!next || observed || (!count && !pressured)) return;
      observed = next == 1;
      first->release();
    });
    f.start();
    REQUIRE(out->await_closed());
    f.finish();
    CHECK(observed);
    CHECK(pressured == !count);
    CHECK_FALSE(f.completion.has_error());
    CHECK(f.coordinator.snapshot().jobs_peak == (count ? 1 : 2));
    // Jobs may finish out of order. Check each split ID and row count exactly once.
    std::sort(out->published.begin(), out->published.end());
    CHECK(out->published == std::vector<int>{3, 11});
    CHECK(out->close_calls == 1);
    budget::notify_finished(running);
    running.reset();
    CHECK(runtime->permits_in_flight() == 0);
    runtime->close();
    runtime.reset();
    probe.reset();
    build.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("The coordinator parks a pressured scan without starving its peer")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    enum class outcome { success, cancel, fail };
    auto result = GENERATE(outcome::success, outcome::cancel, outcome::fail);
    bool cancel = result == outcome::cancel;
    bool fail   = result == outcome::fail;
    CAPTURE(cancel, fail);
    // Grant a real ledger permit for the failing test consumer.
    if (fail) requests[1].envelope.units.emplace_back();
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    REQUIRE(admission);
    auto runtime = admission->consume();
    REQUIRE(probe);
    REQUIRE(build);
    std::weak_ptr<paimon_append_plan const> bound = probe;
    REQUIRE(probe->admission == planned);
    REQUIRE(build->admission == planned);

    // Exercise scheduling with synthetic jobs only. This section reads no data files.
    std::array outputs{std::make_shared<pt::sink>(), std::make_shared<pt::sink>()};
    bool parked = false, blocked = false;
    sm::preparation_stop_token peer_stop;
    std::shared_ptr<void const> held;
    pt::fixture f(1);
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
      f.source(
        std::make_shared<pt::accumulator>(1),
        outputs[slot],
        [query, slot, &peer_stop, &blocked, &runtime, fail, sent = false]() mutable
          -> coordinator::claim_result {
          if (sent) return sm::preparation_exhausted{};
          auto claim = query.reserve_group(slot, 6, 8);
          if (!claim) {
            if (slot == 0) blocked = true;
            return sm::preparation_pending{};
          }
          sent = true;
          return coordinator::job{[claim = std::move(claim), slot, &peer_stop, &runtime, fail](
                                    sm::preparation_stop_token stop) {
            if (!claim) throw std::logic_error("Missing Paimon group claim");
            if (slot == 1) peer_stop = stop;
            if (fail && slot == 1) {
              auto permit = runtime->try_acquire_unit({1, 0}, 0);
              if (!permit || runtime->permits_in_flight() != 1 || runtime->tracked_units() != 1)
                throw std::logic_error("Missing Paimon consumer permit");
              runtime->retire_unit({1, 0});
              throw std::runtime_error("Paimon consumer failed with live claim");
            }
            return std::make_unique<pt::tagged>(static_cast<int>(slot));
          }};
        },
        {},
        [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    }
    held = query.reserve_group(0, 6, 8);
    REQUIRE(held);
    // Once the peer closes there is no other job, consumer notification or timer
    // to wake the driver. Release at the wait boundary to catch a lost wakeup.
    f.coordinator.before_control_wait_for_testing([&] {
      if (fail || !outputs[1]->closed || std::exchange(parked, true)) return;
      if (cancel)
        f.coordinator.request_stop(sm::stop_reason::user_cancel);
      else
        held.reset();
    });
    f.start();
    REQUIRE(outputs[0]->await_closed());
    f.finish();
    CHECK(blocked);
    CHECK(parked == !fail);
    CHECK(f.coordinator.snapshot().phase == coordinator::lifecycle::quiescent);
    if (!fail) CHECK(outputs[1]->published == std::vector<int>{1});
    if (fail) {
      auto error = f.completion.terminal_error();
      REQUIRE(error);
      REQUIRE_THROWS_WITH(std::rethrow_exception(error), "Paimon consumer failed with live claim");
      CHECK(outputs[0]->published.empty());
      CHECK(outputs[1]->published.empty());
      CHECK(peer_stop.stop_requested());
      CHECK(peer_stop.reason() == sm::stop_reason::failure_induced);
      CHECK_THROWS_AS(query.reserve_group(1, 1, 1, peer_stop), std::system_error);
      CHECK(query.reserve_group(1, 6, 8));
    } else if (cancel) {
      auto error = f.completion.terminal_error();
      REQUIRE(error);
      CHECK_THROWS_AS(std::rethrow_exception(error), sirius::query_interrupted);
      CHECK_THROWS_AS(query.reserve_group(1, 1, 1, peer_stop), sirius::query_interrupted);
      CHECK(peer_stop.stop_requested());
      CHECK(peer_stop.reason() == sm::stop_reason::user_cancel);
      CHECK(outputs[0]->published.empty());
    } else {
      CHECK_FALSE(f.completion.has_error());
      CHECK(outputs[0]->published == std::vector<int>{0});
    }
    CHECK(outputs[0]->close_calls == 1);
    CHECK(outputs[1]->close_calls == 1);
    CHECK(runtime->permits_in_flight() == 0);
    CHECK(runtime->tracked_units() == 0);
    runtime->close();
    runtime.reset();
    probe.reset();
    build.reset();
    CHECK(bound.expired());
    CHECK(provider.outstanding() == (cancel || fail ? 1 : 0));
    held.reset();
    if (cancel || fail) reopen();
  }
  SECTION("Scans share spare capacity until final release")
  {
    auto decision = sm::prepare_statement_resources(provider, requests, host, 1);
    REQUIRE(decision.deferred);
    REQUIRE(decision.c_requested == provider.grant_bytes);
    REQUIRE(provider.seen->requests == 1);
    REQUIRE(admission);
    sm::test::test_reservation_provider replacement;
    replacement.grant_bytes = provider.grant_bytes;
    sm::preparation_ledger other_query(replacement);
    REQUIRE(other_query.admit(envelope, host).deferred);
    REQUIRE_THROWS_AS(query.prepare(other_query), std::logic_error);
    auto runtime = admission->consume();
    REQUIRE(runtime->permits_in_flight() == 0);
    REQUIRE(runtime->tracked_units() == 0);
    REQUIRE(probe);
    REQUIRE(build);
    REQUIRE(probe->snapshot_id == 2);
    REQUIRE(build->snapshot_id == 2);
    REQUIRE_THROWS_WITH(a.run(), "Paimon scan slot planned twice");
    refuses(paimon_refusal::limit, [&] { query.reserve_pool(1, pool + 1); });
    REQUIRE_THROWS_AS(query.reserve_group(0, 1, 1), std::logic_error);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 6, 8);
    REQUIRE(first);
    auto other = query.reserve_group(1, 6, 8);
    REQUIRE(other);
    budget::notify_started(first);
    budget::notify_started(other);
    auto used = probe->pool_usage();
    CHECK(used.peak_bytes >= used.current_bytes);
    CHECK(used.peak_bytes <= pool);
    CHECK(probe->dv_capacity_bytes() + used.current_bytes == pool);
    auto observe = probe->pool_observer();
    CHECK(observe().current_bytes == used.current_bytes);
    // Failure on either axis must not debit the other one.
    REQUIRE_FALSE(query.reserve_group(0, 5, 4));
    REQUIRE_FALSE(query.reserve_group(0, 4, 5));
    auto spare = query.reserve_group(0, 4, 4);
    REQUIRE(spare);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 7, 1); });
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 1, 9); });

    std::stop_source stop;
    stop.request_stop();
    REQUIRE_THROWS_AS(
      query.reserve_group(1, 1, 1, sirius::scan_manager::preparation_stop_token(stop.get_token())),
      sirius::query_interrupted);
    budget::notify_finished(first);
    auto delayed = first;
    first.reset();
    REQUIRE_FALSE(query.reserve_group(1, 4, 4));
    CHECK(gate->wake_generation == 0);
    // Return the original group before the smaller group that borrowed the surplus.
    std::thread([held = std::move(delayed)]() mutable { held.reset(); }).join();
    CHECK(gate->wake_generation == 1);
    auto borrowed = query.reserve_group(1, 4, 4);
    REQUIRE(borrowed);
    // Even a claim within the floor must wait for the queued group to start.
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(spare);
    CHECK(gate->wake_generation == 2);
    // Now only the peer's shared credit blocks this claim.
    REQUIRE_FALSE(query.reserve_group(0, 3, 1));
    borrowed.reset();
    CHECK(gate->wake_generation == 3);
    REQUIRE(query.reserve_group(0, 6, 8));
    budget::notify_finished(spare);
    spare.reset();
    probe.reset();
    CHECK(observe().current_bytes == 0);
    CHECK(observe().peak_bytes == used.peak_bytes);
    REQUIRE_THROWS_WITH(a.run(), "Paimon scan slot planned twice");

    build.reset();
    CHECK(runtime->permits_in_flight() == 0);
    CHECK(provider.seen->allocations == 0);
    runtime->close();
    REQUIRE_THROWS_AS(query.prepare(*runtime), std::logic_error);
    runtime.reset();
    gate.reset();
    CHECK(provider.outstanding() == 1);
    std::thread([last = std::move(other)]() mutable { last.reset(); }).join();
    CHECK(provider.outstanding() == 0);
    REQUIRE_THROWS_AS(query.reserve_pool(0, pool), std::logic_error);
  }
}

TEST_CASE("Paimon credits only unused pool allowance to the host balance", "[paimon_append_plan]")
{
  namespace sm     = sirius::scan_manager;
  using budget     = paimon_query_budget;
  bool empty       = GENERATE(false, true);
  bool short_grant = GENERATE(false, true);
  CAPTURE(empty, short_grant);
  // A 5-byte floor must fit exactly after the real pools, in either case.
  uint64_t first = empty ? 0 : 3;
  auto host      = first + 8 + 5 - short_grant;
  budget query(host, {4, 4, 4, 4, 4}, {{4, 4, 4}, {8, 5, 4}});
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  sm::preparation_ledger ledger(provider);
  std::array envelope{sm::scan_envelope{{}, {host}, true}};
  REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
  query.prepare(ledger);
  auto other = query.reserve_pool(1, 8);
  std::shared_ptr<void> claim;
  if (!empty) claim = query.reserve_pool(0, first);
  query.register_plan(0, {});
  REQUIRE_THROWS_AS(query.reserve_pool(0, 1), std::logic_error);
  auto finish = [&] { query.register_plan(1, {5, 4, 5, 1}); };
  if (short_grant) {
    refuses(paimon_refusal::limit, finish);
  } else {
    finish();
    CHECK(query.available(1).host_bytes == 5);
  }

  if (!empty && !short_grant) {
    // Verify planning_pool::seal() isolates execution-phase transient refusals
    // from the planning-phase sticky refusal latch.
    auto unsealed = detail::make_planning_pool(64, std::make_shared<int>(1));
    CHECK_FALSE(unsealed.refused());
    CHECK_THROWS_AS(unsealed.pool->Malloc(65, 64), paimon_pool_exhausted);
    CHECK(unsealed.refused());

    auto sealed = detail::make_planning_pool(64, std::make_shared<int>(1));
    sealed.seal();
    CHECK_THROWS_AS(sealed.pool->Malloc(65, 64), paimon_pool_exhausted);
    CHECK_FALSE(sealed.refused());
    auto* block = sealed.pool->Malloc(64, 64);
    REQUIRE(block != nullptr);
    CHECK_FALSE(sealed.refused());
    sealed.pool->Free(block, 64);
    CHECK(sealed.pool->CurrentUsage() == 0);

    // Verify direct shrink_pool + planning_pool::shrink_to_current prevents
    // any post-shrink allocation and returns unused credit to free_host.
    {
      budget shrink_budget(256, {4, 4, 4, 4, 4}, {{256, 192, 4}});
      sm::test::test_reservation_provider shrink_provider;
      shrink_provider.grant_bytes = 256;
      sm::preparation_ledger shrink_ledger(shrink_provider);
      std::array shrink_env{sm::scan_envelope{{}, {256}, true}};
      REQUIRE(shrink_ledger.admit(shrink_env, sm::memory_space_id(cucascade::memory::Tier::HOST, 0))
                .deferred);
      shrink_budget.prepare(shrink_ledger);
      REQUIRE_THROWS_AS(shrink_budget.shrink_pool(0, 0), std::logic_error);
      auto pool_lease = shrink_budget.reserve_pool(0, 256);
      auto managed    = detail::make_planning_pool(256, pool_lease);
      auto* kept      = managed.pool->Malloc(64, 64);
      REQUIRE(kept != nullptr);
      auto const retained_bytes = managed.shrink_to_current();
      REQUIRE(retained_bytes == 64);
      CHECK_THROWS_AS(managed.pool->Malloc(1, 64), paimon_pool_exhausted);
      CHECK_THROWS_AS(managed.pool->Malloc(0, 64), paimon_pool_exhausted);
      CHECK_THROWS_AS(managed.pool->Realloc(kept, 64, 64, 64), paimon_pool_exhausted);
      CHECK_FALSE(managed.refused());
      REQUIRE_THROWS_AS(shrink_budget.shrink_pool(0, 257), std::logic_error);
      shrink_budget.shrink_pool(0, retained_bytes);
      REQUIRE_THROWS_AS(shrink_budget.shrink_pool(0, retained_bytes), std::logic_error);
      refuses(paimon_refusal::limit,
              [&] { shrink_budget.register_plan(0, {192, 4, 192, 1, 0, 65}); });
      managed.pool->Free(kept, 64);
      CHECK(managed.pool->CurrentUsage() == 0);
    }
    {
      budget shrink_budget(256, {4, 4, 4, 4, 4}, {{256, 192, 4}});
      sm::test::test_reservation_provider shrink_provider;
      shrink_provider.grant_bytes = 256;
      sm::preparation_ledger shrink_ledger(shrink_provider);
      std::array shrink_env{sm::scan_envelope{{}, {256}, true}};
      REQUIRE(shrink_ledger.admit(shrink_env, sm::memory_space_id(cucascade::memory::Tier::HOST, 0))
                .deferred);
      shrink_budget.prepare(shrink_ledger);
      auto pool_lease = shrink_budget.reserve_pool(0, 256);
      auto managed    = detail::make_planning_pool(256, pool_lease);
      auto* kept      = managed.pool->Malloc(64, 64);
      REQUIRE(kept != nullptr);
      shrink_budget.shrink_pool(0, managed.shrink_to_current());
      shrink_budget.register_plan(0, {192, 4, 192, 1});
      CHECK(shrink_budget.available(0).host_bytes == 192);
      managed.pool->Free(kept, 64);
      CHECK(managed.pool->CurrentUsage() == 0);
    }

    // End-to-end non-DV scan shrinks unused planning_pool allowance back into free_host.
    planner measure;
    auto const actual_retained = measure.run()->pool_usage().current_bytes;
    auto const pool_cap        = measure.env.limits.max_pool_bytes;
    REQUIRE(actual_retained < pool_cap);
    auto const floor = pool_cap - actual_retained;
    budget e2e_budget(pool_cap, {4, 4, 4, 4, 4}, {{pool_cap, floor, 4}});
    sm::test::test_reservation_provider e2e_provider;
    e2e_provider.grant_bytes = pool_cap;
    std::shared_ptr<paimon_append_plan const> shrunk_plan;
    {
      sm::preparation_ledger e2e_ledger(e2e_provider);
      std::array e2e_env{sm::scan_envelope{{}, {pool_cap}, true}};
      REQUIRE(
        e2e_ledger.admit(e2e_env, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
      e2e_budget.prepare(e2e_ledger);
      measure.env.reserve_pool = [&](uint64_t bytes) { return e2e_budget.reserve_pool(0, bytes); };
      measure.env.shrink_pool  = [&](uint64_t used) { e2e_budget.shrink_pool(0, used); };
      shrunk_plan              = measure.run();
      REQUIRE(shrunk_plan->dv_capacity_bytes() == 0);
      REQUIRE(shrunk_plan->pool_usage().current_bytes == actual_retained);
      e2e_budget.register_plan(0, {floor, 4, floor, 1});
      CHECK(e2e_budget.available(0).host_bytes == floor);
    }
    CHECK(e2e_provider.outstanding() == 1);
    shrunk_plan.reset();
    CHECK(e2e_provider.outstanding() == 0);
  }
}

TEST_CASE("Paimon layout construction and execution floors fit in either binding order",
          "[paimon_append_plan]")
{
  namespace sm      = sirius::scan_manager;
  using budget      = paimon_query_budget;
  bool layout_first = GENERATE(false, true);
  bool short_grant  = GENERATE(false, true);
  CAPTURE(layout_first, short_grant);
  // After pools, execution needs 6 resident bytes plus floors of 6 and 4.
  // Construction needs 11 bytes while neither scan can execute.
  constexpr uint64_t pool = 32;
  auto const host         = 2 * pool + 16 - short_grant;
  budget query(host, {8, 8, 8, 8, 8}, {{pool, 6, 4}, {pool, 4, 4}});
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::array<std::shared_ptr<void>, 2> pools;
  std::shared_ptr<void const> layout;
  auto request = [&](size_t i) -> sm::preparation_request {
    return {{{}, {query.host_request(i)}, true},
            [&](auto& ledger) { query.prepare(ledger); },
            [&, i](auto) {
              pools[i] = query.reserve_pool(i, pool);
              if (i == 1) layout = query.reserve_resident(i, 11);
              REQUIRE_THROWS_AS(query.available(i), std::logic_error);
              if (i == 1)
                query.register_plan(i, {4, 4, 4, 1, 6});
              else
                query.register_plan(i, {6, 4, 6, 1});
            },
            [&, i]() noexcept {
              query.cancel();
              pools[i].reset();
            }};
  };
  std::array requests{request(0), request(1)};
  if (layout_first) std::swap(requests[0], requests[1]);
  auto bind = [&] {
    return sm::prepare_statement_resources(
      provider, requests, sm::memory_space_id(cucascade::memory::Tier::HOST, 0));
  };
  if (short_grant) {
    refuses(paimon_refusal::limit, bind, "Cannot protect Paimon scan progress");
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
  } else {
    REQUIRE(bind().deferred);
    auto gate = std::make_shared<sm::preparation_gate>();
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto left  = query.reserve_group(0, 6, 4);
    auto right = query.reserve_group(1, 4, 4);
    REQUIRE(left);
    REQUIRE(right);
    query.cancel();
    pools = {};
  }
  REQUIRE(layout);
  CHECK(provider.outstanding() == 1);
  layout.reset();
  CHECK(provider.outstanding() == 0);
}

enum class stop_at {
  none,
  start,
  schema_probe,
  snapshot_probe,
  manifest_open,
  seek,
  position,
  short_read,
  read,
  sdk_cancelled,
  failed_read
};
struct planning_observation {
  std::stop_source stop;
  std::function<void()> after_read;
  stop_at point      = stop_at::none;
  bool io_after_stop = false;
  bool hint_opened   = false;
  std::vector<std::string> snapshot_probes;
  bool retired_with_modules = false;
};

// Forward the actual local stream and observe operations after cancellation. Close is cleanup.
struct observed_manifest final : paimon::InputStream {
  std::unique_ptr<paimon::InputStream> source;
  planning_observation& obs;

  observed_manifest(std::unique_ptr<paimon::InputStream> input, planning_observation& state)
    : source(std::move(input)), obs(state)
  {
  }
  paimon::Status Seek(int64_t offset, paimon::SeekOrigin origin) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto status = source->Seek(offset, origin);
    if (status.ok() && obs.point == stop_at::seek) obs.stop.request_stop();
    return status;
  }
  paimon::Result<int64_t> GetPos() const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto pos = source->GetPos();
    if (pos.ok() && obs.point == stop_at::position) obs.stop.request_stop();
    return pos;
  }
  paimon::Result<int64_t> Read(char* dst, int64_t size) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto read = source->Read(dst, obs.point == stop_at::short_read ? 1 : size);
    if (read.ok() && obs.after_read) obs.after_read();
    if (read.ok() && (obs.point == stop_at::read || obs.point == stop_at::short_read ||
                      obs.point == stop_at::failed_read)) {
      obs.stop.request_stop();
      if (obs.point == stop_at::failed_read) return paimon::Status::IOError("manifest read failed");
    }
    return read;
  }
  paimon::Status Close() override { return source->Close(); }
  paimon::Result<int64_t> Length() const override { return source->Length(); }
  paimon::Result<std::string> GetUri() const override { return source->GetUri(); }
  paimon::Result<int64_t> Read(char* dst, int64_t size, int64_t offset) override
  {
    return source->Read(dst, size, offset);
  }
  void ReadAsync(char* dst,
                 int64_t size,
                 int64_t offset,
                 std::function<void(paimon::Status)>&& callback) override
  {
    source->ReadAsync(dst, size, offset, std::move(callback));
  }
};

struct observed_filesystem final : paimon::FileSystem {
  using Status = paimon::Status;
  std::shared_ptr<paimon::FileSystem> local;
  std::weak_ptr<void> modules;
  planning_observation& obs;

  observed_filesystem(paimon_planning_environment const& env, planning_observation& state)
    : local(env.filesystem), modules(env.modules), obs(state)
  {
  }
  ~observed_filesystem() override
  {
    local.reset();
    obs.retired_with_modules = !modules.expired();
  }
  paimon::Result<bool> Exists(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto result = local->Exists(name);
    if (obs.point == stop_at::schema_probe && name.ends_with("/schema/schema-1"))
      obs.stop.request_stop();
    return result;
  }
  paimon::Result<paimon::FileStatus> GetFileStatus(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto result = local->GetFileStatus(name);
    if (fs::path(name).parent_path().filename() == "snapshot") {
      obs.snapshot_probes.push_back(name);
      if (obs.point == stop_at::snapshot_probe) obs.stop.request_stop();
    }
    return result;
  }
  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    obs.hint_opened |= name.ends_with("/snapshot/EARLIEST") || name.ends_with("/snapshot/LATEST");
    auto input = local->Open(name);
    if (!input.ok() || fs::path(name).parent_path().filename() != "manifest") return input;
    if (obs.point == stop_at::sdk_cancelled) return Status::Cancelled("independent SDK failure");
    if (obs.point == stop_at::manifest_open) obs.stop.request_stop();
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<observed_manifest>(std::move(input).value(), obs));
  }
  Status ListDir(std::string const&, std::vector<paimon::BasicFileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  Status ListFileStatus(std::string const&, std::vector<paimon::FileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  paimon::Result<std::unique_ptr<paimon::OutputStream>> Create(std::string const&,
                                                               bool) const override
  {
    return Status::NotImplemented("write");
  }
  Status Mkdirs(std::string const&) const override { return Status::NotImplemented("write"); }
  Status Rename(std::string const&, std::string const&) const override
  {
    return Status::NotImplemented("write");
  }
  Status Delete(std::string const&, bool) const override { return Status::NotImplemented("write"); }
};

TEST_CASE("Paimon retires the filesystem before modules on every planning exit",
          "[paimon_append_plan]")
{
  planning_observation obs;
  planner p;
  auto modules     = std::weak_ptr<void>(p.env.modules);
  p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
  auto run         = [&] {
    sirius::scan_manager::preparation_stop_token token(obs.stop.get_token());
    return plan_paimon_append(p.metadata, {0}, std::move(p.env), token);
  };
  SECTION("empty")
  {
    p.metadata.snapshot_id.reset();
    REQUIRE(run()->admission == paimon_append_plan::decision::empty);
  }
  SECTION("Both snapshot boundaries use the bound listing without opening global hints")
  {
    auto const snapshot    = GENERATE(1, 2);
    p.metadata.snapshot_id = snapshot;
    auto plan              = run();
    REQUIRE(plan->snapshot_id == snapshot);
    REQUIRE(plan->splits.at(0).files.size() == static_cast<size_t>(snapshot));
    auto const bound = (p.root / "snapshot" / ("snapshot-" + std::to_string(snapshot))).string();
    CHECK(obs.snapshot_probes == std::vector<std::string>(2, bound));
    CHECK_FALSE(obs.hint_opened);
  }
  SECTION("expired")
  {
    p.metadata.snapshot_id = 42;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("snapshot"));
  }
  SECTION("stop between storage calls")
  {
    obs.point = GENERATE(stop_at::start,
                         stop_at::schema_probe,
                         stop_at::snapshot_probe,
                         stop_at::manifest_open,
                         stop_at::seek,
                         stop_at::position,
                         stop_at::short_read,
                         stop_at::read);
    CAPTURE(static_cast<int>(obs.point));
    if (obs.point == stop_at::start) obs.stop.request_stop();
    // A later size check must not replace cancellation.
    if (obs.point == stop_at::position) p.env.limits.max_manifest_file_bytes = 0;
    REQUIRE_THROWS_AS(run(), sirius::query_interrupted);
    REQUIRE(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
    planner reopened;
    REQUIRE(reopened.run()->snapshot_id == 2);
  }
  SECTION("SDK cancellation without a statement stop remains a read failure")
  {
    obs.point = stop_at::sdk_cancelled;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("independent SDK failure"));
    CHECK_FALSE(obs.stop.stop_requested());
  }
  SECTION("a failed read keeps its error even when it also requests stop")
  {
    obs.point = stop_at::failed_read;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("manifest read failed"));
    CHECK(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
  }
  SECTION("delayed consumer")
  {
    auto plan = run();
    REQUIRE_FALSE(modules.expired());
    REQUIRE_FALSE(obs.retired_with_modules);
    REQUIRE(plan->splits.at(0).files.size() == 2);
  }
  CHECK(obs.retired_with_modules);
  CHECK(modules.expired());
  CHECK(p.retained.expired());
}

}  // namespace

TEST_CASE("Paimon preserves corrupt input failures through later refusals and reopens",
          "[paimon_append_plan]")
{
  sirius::test::scoped_temp_directory temp;
  planning_observation obs;
  planner p;
  auto copy = fs::path(temp.directory) / "test.db" / "append_basic";
  fs::create_directories(copy);
  fs::copy(p.root, copy, fs::copy_options::recursive);
  p.metadata.path   = copy.string();
  auto hard_failure = [&]() -> std::string {
    try {
      p.run();
    } catch (paimon_planning_error const& e) {
      FAIL("routing refusal replaced I/O failure: " << e.what());
    } catch (std::runtime_error const& e) {
      REQUIRE(p.retained.expired());
      return e.what();
    }
    FAIL("invalid plan accepted");
  };
  auto declined = [&] {
    auto result = p.run();
    REQUIRE(result->admission == paimon_split_decision::missing_split_eligibility);
    CHECK(result->snapshot_id == p.metadata.snapshot_id);
    CHECK(result->fields.size() == 2);
    CHECK_FALSE(result->partition_pruned_empty);
    CHECK(result->raw_splits.empty());
    CHECK(result->splits.empty());
    CHECK_FALSE(result->owner);
    CHECK(p.retained.expired());
  };
  SECTION("evolved table")
  {
    fs::copy_file(copy / "schema/schema-0", copy / "schema/schema-1");
    declined();
    auto snapshot = copy / "snapshot/snapshot-2";
    fs::rename(snapshot, copy / "snapshot/expired");
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("snapshot"));
  }
  SECTION("Only well-formed unsupported side inputs decline")
  {
    auto key      = GENERATE("indexManifest", "changelogManifestList");
    auto snapshot = copy / "snapshot/snapshot-2";
    std::ifstream input(snapshot);
    std::string original{std::istreambuf_iterator<char>(input), {}};
    REQUIRE(original.starts_with("{"));
    auto set = [&](std::string value) {
      std::ofstream(snapshot) << "{\"" << key << "\":" << value << "," << original.substr(1);
    };
    set("17");
    CHECK_FALSE(hard_failure().empty());
    set(std::string_view(key) == "indexManifest" ? "\"index-manifest-\"" : "\"manifest-\"");
    CHECK_FALSE(hard_failure().empty());
    set(std::string_view(key) == "indexManifest" ? "\"index-manifest-a\"" : "\"manifest-list-b\"");
    declined();
  }
  SECTION("truncated snapshot")
  {
    std::ofstream(copy / "snapshot/snapshot-2") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
  }
  SECTION("repeated stored keys cannot mask missing field types or options")
  {
    using replacement = std::pair<std::string, std::string>;
    auto [from, to]   = GENERATE(replacement{R"("type": "BIGINT NOT NULL")", R"("id": 0)"},
                               replacement{R"("bucket": "-1")", R"("file.format": "parquet")"});
    CAPTURE(from);
    auto stored = p.metadata.schema_json;
    auto pos    = stored.find(from);
    REQUIRE(pos != std::string::npos);
    stored.replace(pos, from.size(), to);
    std::ofstream(copy / "schema/schema-0") << stored;
    auto failure = hard_failure();
    CHECK_THAT(failure, Catch::Matchers::ContainsSubstring("Duplicate Paimon key"));
  }
  SECTION("truncated stored schema")
  {
    std::ofstream(copy / "schema/schema-0") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
    // Stored schema-0 is also bounded independently of a larger planning pool.
    std::ofstream(copy / "schema/schema-0", std::ios::binary)
      << p.metadata.schema_json << std::string((1 << 20) + 1, ' ');
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
  }
  auto const list = copy / "manifest/manifest-list-5a10e6e2-e185-4a19-81c4-a73cd717c9e9-0";
  SECTION("A complete multi-frame Zstd block declines but a truncated tail fails")
  {
    using namespace std::string_literals;
    // OCF bytes schema and a Zstd raw block with one byte of decoded data.
    auto header =
      "Obj\x01\x04\x14"
      "avro.codec\x12zstandard\x16"
      "avro.schema\x0e\"bytes\"\x00"s;
    auto sync  = std::string(16, 's');
    auto data  = "\x28\xb5\x2f\xfd\x20\x01\x09\x00\x00\x00"s;
    auto skip  = "\x50\x2a\x4d\x18\x00\x00\x00\x00"s;
    auto write = [&](std::string block, char count = 2) {
      std::ofstream(list, std::ios::binary)
        << header << sync << count << static_cast<char>(block.size() * 2) << block << sync;
    };
    write(skip + data);
    auto const limit                    = p.env.limits.max_manifest_list_rows;
    p.env.limits.max_manifest_list_rows = 0;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_manifest_list_rows = limit;
    declined();
    write(skip + data, 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("empty data block"));
    auto streaming_empty                     = "\x28\xb5\x2f\xfd\x00\x48\x01\x00\x00"s;
    auto const capacity                      = p.env.limits.max_block_decompressed_bytes;
    constexpr uint64_t streaming_block_bound = 128 * 1024;
    write(streaming_empty, 0);
    p.env.limits.max_block_decompressed_bytes = streaming_block_bound - 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_block_decompressed_bytes = streaming_block_bound;
    declined();
    write(streaming_empty.substr(0, streaming_empty.size() - 1), 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Zstd frame"));
    write(data + streaming_empty, 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("empty data block"));
    p.env.limits.max_block_decompressed_bytes = capacity;
    write(data + data);
    p.env.limits.max_block_decompressed_bytes = 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_block_decompressed_bytes = capacity;
    declined();
    write(data + data.substr(0, data.size() - 1));
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Zstd frame"));
    header.replace(header.find("\x12zstandard"),
                   10,
                   "\x0e"
                   "deflate"s);
    write("\x63\x00\x00"s);
    declined();
  }
  SECTION("a broken Avro sync marker is a read failure")
  {
    std::fstream file(list, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(-1, std::ios::end);
    auto last = file.get();
    REQUIRE(last != EOF);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(last ^ 1));
    file.close();
    REQUIRE(file.good());
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Avro sync marker"));
  }
  SECTION("a manifest that grows after the read cannot be decoded")
  {
    obs.after_read = [&] {
      std::ofstream out(list, std::ios::binary | std::ios::app);
      out.put('!');
      out.close();
      REQUIRE(out.good());
    };
    auto local       = p.env.filesystem;
    p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
    auto error       = hard_failure();
    p.env.filesystem = std::move(local);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("metadata size changed"));
  }
  SECTION("Java streaming Zstd frames are charged at their output bound")
  {
    planner streaming(sirius::test::test_project_root() /
                      "test/cpp/integration/data/paimon_planning/plain.db/zstd");
    streaming.metadata.snapshot_id = 1;
    for (auto const* name : {"manifest-90e38533-b716-436c-a912-6c090810bdf2-0",
                             "manifest-list-6530671f-a00d-435b-bf5a-a80d5e612066-1"}) {
      CAPTURE(name);
      std::ifstream in(streaming.root / "manifest" / name, std::ios::binary);
      REQUIRE(in.good());
      std::string data{std::istreambuf_iterator<char>(in), {}};
      // Zstd magic followed by a zero descriptor means no frame content size.
      REQUIRE(data.find("\x28\xb5\x2f\xfd\x00", 0, 5) != std::string::npos);
    }
    constexpr uint64_t bound = 128 * 1024;  // One compressed block per frame.
    streaming.env.limits.max_block_decompressed_bytes = bound - 1;
    refuses(paimon_refusal::limit, [&] { streaming.run({0}); });
    REQUIRE(streaming.retained.expired());
    streaming.env.limits.max_block_decompressed_bytes = bound;
    {
      auto plan = streaming.run({0});
      REQUIRE_FALSE(streaming.retained.expired());
      REQUIRE(plan->snapshot_id == 1);
      REQUIRE(plan->splits.size() == 1);
      REQUIRE(plan->splits.front().files.size() == 1);
      auto const& file = plan->splits.front().files.front();
      CHECK(file.row_count == 1);
      CHECK(file.file_size == 330);
      CHECK(fs::file_size(file.path) == uint64_t(file.file_size));
    }
    CHECK(streaming.retained.expired());
  }
  SECTION("a renamed list still consumes the list allowance")
  {
    auto snapshot = copy / "snapshot/snapshot-2";
    std::ifstream input(snapshot);
    std::string data{std::istreambuf_iterator<char>(input), {}};
    auto name = list.filename().string();
    auto pos  = data.find(name);
    REQUIRE(pos != std::string::npos);
    data.replace(pos, name.size(), "manifest-renamed");
    std::ofstream(snapshot) << data;
    fs::rename(list, list.parent_path() / "manifest-renamed");
    REQUIRE(p.run()->snapshot_id == 2);
    p.env.limits.max_manifest_list_rows = 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
    p.env.limits.max_manifest_list_rows = 2;
  }
  SECTION("first list cannot decode and the second exceeds the byte limit")
  {
    std::ifstream in(list, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    auto pos = data.find("ManifestFileMeta");
    REQUIRE(pos != std::string::npos);
    data[pos] = '!';  // Invalid Avro name. Container framing and counts remain intact.
    std::ofstream(list, std::ios::binary) << data;
    auto first                      = hard_failure();
    p.env.limits.max_manifest_bytes = data.size();
    auto second                     = hard_failure();
    REQUIRE(second == first);
  }
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  SECTION("A repeated MOR bucket across multiple splits declines without failing")
  {
    auto const warehouse                             = fs::path(temp.directory) / "mor_warehouse";
    std::map<std::string, std::string> const fs_opts = {{"file-system", "local"}};
    auto catalog = paimon::Catalog::Create(warehouse.string(), fs_opts);
    REQUIRE(catalog.ok());
    REQUIRE(catalog.value()->CreateDatabase("mor", fs_opts, true).ok());

    struct schema_holder {
      ArrowSchema fields[2]{};
      ArrowSchema* ptrs[2]{&fields[0], &fields[1]};
    };
    auto* holder = new schema_holder{};
    for (int i = 0; i < 2; ++i) {
      holder->fields[i].format  = "l";
      holder->fields[i].name    = i == 0 ? "k" : "v";
      holder->fields[i].flags   = i == 0 ? 0 : ARROW_FLAG_NULLABLE;
      holder->fields[i].release = +[](ArrowSchema* s) { s->release = nullptr; };
    }
    ArrowSchema c_schema{};
    c_schema.format       = "+s";
    c_schema.name         = "";
    c_schema.n_children   = 2;
    c_schema.children     = holder->ptrs;
    c_schema.private_data = holder;
    c_schema.release      = +[](ArrowSchema* s) {
      for (int64_t i = 0; i < s->n_children; ++i)
        if (s->children[i]->release) s->children[i]->release(s->children[i]);
      delete static_cast<schema_holder*>(s->private_data);
      s->release = nullptr;
    };
    auto created = catalog.value()->CreateTable(paimon::Identifier("mor", "multi_split"),
                                                &c_schema,
                                                {},
                                                {"k"},
                                                {{"bucket", "1"},
                                                 {"file.format", "parquet"},
                                                 {"manifest.format", "avro"},
                                                 {"manifest.compression", "null"},
                                                 {"merge-engine", "deduplicate"},
                                                 {"write-only", "true"}},
                                                false);
    if (c_schema.release) c_schema.release(&c_schema);
    REQUIRE(created.ok());

    auto const table_path = warehouse / "mor.db" / "multi_split";
    paimon::WriteContextBuilder write_ctx(table_path.string(), "sirius-test-mor");
    auto built_write = write_ctx.SetOptions(fs_opts).WithStreamingMode(true).Finish();
    REQUIRE(built_write.ok());
    auto writer = paimon::FileStoreWrite::Create(std::move(built_write).value());
    REQUIRE(writer.ok());

    struct row_holder {
      alignas(64) uint8_t valid[64]{1};
      alignas(64) int64_t k[8]{};
      alignas(64) int64_t v[8]{};
      void const* struct_bufs[1]{nullptr};
      void const* k_bufs[2]{nullptr, k};
      void const* v_bufs[2]{valid, v};
      ArrowArray cols[2]{};
      ArrowArray* ptrs[2]{&cols[0], &cols[1]};
    };
    std::vector<std::shared_ptr<paimon::CommitMessage>> all_messages;
    // 34 non-overlapping 1-row files exceed the 128 MiB target split size at 4 MiB open-file cost.
    for (int64_t i = 0; i < 34; ++i) {
      auto row           = std::make_shared<row_holder>();
      row->k[0]          = i;
      row->v[0]          = i * 10;
      auto release_array = +[](ArrowArray* a) {
        for (int64_t c = 0; c < a->n_children; ++c)
          if (a->children[c] && a->children[c]->release) a->children[c]->release(a->children[c]);
        delete static_cast<std::shared_ptr<row_holder>*>(a->private_data);
        a->private_data = nullptr;
        a->release      = nullptr;
      };
      for (int c = 0; c < 2; ++c) {
        row->cols[c].length       = 1;
        row->cols[c].null_count   = 0;
        row->cols[c].n_buffers    = 2;
        row->cols[c].buffers      = c == 0 ? row->k_bufs : row->v_bufs;
        row->cols[c].private_data = new std::shared_ptr<row_holder>(row);
        row->cols[c].release      = release_array;
      }
      ArrowArray batch_array{};
      batch_array.length       = 1;
      batch_array.null_count   = 0;
      batch_array.n_buffers    = 1;
      batch_array.n_children   = 2;
      batch_array.buffers      = row->struct_bufs;
      batch_array.children     = row->ptrs;
      batch_array.private_data = new std::shared_ptr<row_holder>(row);
      batch_array.release      = release_array;

      paimon::RecordBatchBuilder rb(&batch_array);
      rb.SetBucket(0);
      rb.SetRowKinds({paimon::RecordBatch::RowKind::INSERT});
      auto built_batch = rb.Finish();
      if (!built_batch.ok()) {
        if (batch_array.release) batch_array.release(&batch_array);
        FAIL(built_batch.status().ToString());
      }
      auto wrote = writer.value()->Write(std::move(built_batch).value());
      if (batch_array.release) batch_array.release(&batch_array);
      REQUIRE(wrote.ok());
      auto msgs = writer.value()->PrepareCommit(false, i);
      REQUIRE(msgs.ok());
      REQUIRE(msgs.value().size() == 1);
      all_messages.push_back(std::move(msgs.value().front()));
    }
    paimon::CommitContextBuilder commit_ctx(table_path.string(), "sirius-test-mor");
    auto built_commit = commit_ctx.SetOptions(fs_opts).Finish();
    REQUIRE(built_commit.ok());
    auto committer = paimon::FileStoreCommit::Create(std::move(built_commit).value());
    REQUIRE(committer.ok());
    REQUIRE(committer.value()->Commit(all_messages).ok());
    REQUIRE(writer.value()->Close().ok());

    paimon::ScanContextBuilder scan_ctx(table_path.string());
    scan_ctx.SetOptions(
      {{"file-system", "local"}, {"scan.mode", "from-snapshot-full"}, {"scan.snapshot-id", "1"}});
    auto built_scan = scan_ctx.Finish();
    REQUIRE(built_scan.ok());
    auto scanner = paimon::TableScan::Create(std::move(built_scan).value());
    REQUIRE(scanner.ok());
    auto sdk_plan = scanner.value()->CreatePlan();
    REQUIRE(sdk_plan.ok());
    REQUIRE(sdk_plan.value()->Splits().size() >= 2);
    for (auto const& s : sdk_plan.value()->Splits()) {
      auto const* ds = dynamic_cast<paimon::DataSplit const*>(s.get());
      REQUIRE(ds != nullptr);
      CHECK(ds->Bucket() == 0);
    }

    planner mor_plan(table_path);
    mor_plan.metadata.snapshot_id = 1;
    mor_plan.env.limits           = {256, 256, 4 << 20, 1 << 20, 1 << 20, 1 << 20, 32 << 20};
    REQUIRE(classify_paimon_read(mor_plan.metadata, {0, 1}) == paimon_split_decision::merge);
    auto result = mor_plan.run({0, 1});
    REQUIRE(result->admission == paimon_split_decision::missing_split_eligibility);
    CHECK(result->snapshot_id == 1);
    CHECK_FALSE(result->partition_pruned_empty);
    CHECK(result->raw_splits.empty());
    CHECK(result->splits.empty());
    CHECK_FALSE(result->owner);
    CHECK(mor_plan.retained.expired());

    // SDK predicate pushdown prunes 33/34 non-matching files down to 1 split (admitted!)
    // and prunes an out-of-range key to an empty plan (partition_pruned_empty = true).
    using fn                 = paimon_parquet::filter_node;
    using lit                = paimon_parquet::filter_literal;
    mor_plan.metadata.filter = fn{fn::op::equal, 0, {{lit::kind::bigint, 7}}, {}};
    auto single_mor          = mor_plan.run({0, 1});
    REQUIRE(single_mor->admission == paimon_split_decision::merge);
    CHECK_FALSE(single_mor->partition_pruned_empty);
    REQUIRE(single_mor->raw_splits.size() == 1);
    CHECK(single_mor->raw_splits.front()->files.size() == 1);
    single_mor.reset();
    REQUIRE(mor_plan.retained.expired());

    mor_plan.metadata.filter = fn{fn::op::equal, 0, {{lit::kind::bigint, 999}}, {}};
    auto empty_mor           = mor_plan.run({0, 1});
    CHECK(empty_mor->admission == paimon_split_decision::empty);
    CHECK(empty_mor->partition_pruned_empty);
    CHECK(empty_mor->splits.empty());
    CHECK(empty_mor->raw_splits.empty());
    empty_mor.reset();
    REQUIRE(mor_plan.retained.expired());
  }
#endif
  p.metadata.path                 = p.root.string();
  p.env.limits.max_manifest_bytes = 16384;
  REQUIRE(p.run()->snapshot_id == 2);
}

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
TEST_CASE("Paimon SDK predicate pushdown validates filters and binds per-file descriptors",
          "[paimon_append_plan][paimon_descriptor]")
{
  using fn  = paimon_parquet::filter_node;
  using lit = paimon_parquet::filter_literal;
  planner p;
  p.env.modules = load_paimon_append_modules();

  auto bad_filter   = p.metadata;
  bad_filter.filter = fn{fn::op::equal, 99, {{lit::kind::bigint, 1}}, {}};
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(bad_filter, {0, 1}); });
  bad_filter.filter = fn{fn::op::equal, 0, {{lit::kind::decimal12, 100}}, {}};
  refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(bad_filter, {0, 1}); });

  p.metadata.filter = fn{fn::op::greater_or_equal, 1, {{lit::kind::decimal12, 700}}, {}};
  auto pushed_plan  = p.run({0, 1});
  REQUIRE(pushed_plan->admission == paimon_split_decision::raw);
  CHECK_FALSE(pushed_plan->partition_pruned_empty);
  REQUIRE_FALSE(pushed_plan->raw_splits.empty());
  auto const& first_file = pushed_plan->raw_splits.front()->files.front();
  REQUIRE(first_file.pushdown_filter.has_value());
  CHECK(first_file.pushdown_filter->operation == fn::op::greater_or_equal);
  CHECK(first_file.pushdown_filter->field_id == 1);
  REQUIRE(first_file.pushdown_filter->literals.size() == 1);
  CHECK(first_file.pushdown_filter->literals.front() == lit{lit::kind::decimal12, 700});
  pushed_plan.reset();
  REQUIRE(p.retained.expired());
}
#endif
