// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/s3/duckdb_secret_config.hpp"
#include "object_store_scope/settings.hpp"
#include "op/scan/lake/lake_store_route.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "utils/lake_iceberg_fixture.hpp"
#include "utils/lake_peer_process.hpp"

#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/main/secret/secret_manager.hpp>
#include <duckdb/main/secret/secret_storage.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/parser/tableref.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <duckdb/storage/object_cache.hpp>

#include <atomic>
#include <limits>
#include <memory>

namespace {
using namespace sirius::test::lake_iceberg;
using sirius::test::sql_literal;
namespace fs = std::filesystem;
auto ab() { return std::vector{field("a", T::INTEGER, 1), field("b", T::VARCHAR, 2)}; }

struct iceberg_metadata_observer : duckdb::ObjectCacheEntry {
  static constexpr char const* k_key           = "sirius.test.l7.iceberg_metadata_observer";
  static constexpr std::size_t k_max_overloads = 8;
  struct callbacks {
    duckdb::table_function_bind_t bind{};
    duckdb::table_function_bind_replace_t bind_replace{};
    duckdb::table_function_bind_operator_t bind_operator{};
    duckdb::table_function_t scan{};
    duckdb::table_in_out_function_t in_out{};
  };
  std::vector<callbacks> overloads;
  std::atomic<std::uint64_t> binds{0};
  std::atomic<std::uint64_t> scans{0};

  static duckdb::string ObjectType() { return "sirius_l7_iceberg_metadata_observer"; }
  duckdb::string GetObjectType() override { return ObjectType(); }
  duckdb::optional_idx GetEstimatedCacheMemory() const override { return duckdb::optional_idx(); }
};

template <std::size_t I>
struct metadata_trampoline {
  static duckdb::shared_ptr<iceberg_metadata_observer> get(duckdb::ClientContext& ctx)
  {
    auto obs =
      duckdb::DatabaseInstance::GetDatabase(ctx).GetObjectCache().Get<iceberg_metadata_observer>(
        iceberg_metadata_observer::k_key);
    if (!obs || I >= obs->overloads.size()) {
      throw duckdb::InternalException("missing iceberg_metadata test observer");
    }
    return obs;
  }

  static duckdb::unique_ptr<duckdb::FunctionData> bind(
    duckdb::ClientContext& ctx,
    duckdb::TableFunctionBindInput& input,
    duckdb::vector<duckdb::LogicalType>& return_types,
    duckdb::vector<duckdb::Identifier>& names)
  {
    auto obs = get(ctx);
    obs->binds.fetch_add(1, std::memory_order_relaxed);
    return obs->overloads[I].bind(ctx, input, return_types, names);
  }

  static duckdb::unique_ptr<duckdb::TableRef> bind_replace(duckdb::ClientContext& ctx,
                                                           duckdb::TableFunctionBindInput& input)
  {
    auto obs = get(ctx);
    obs->binds.fetch_add(1, std::memory_order_relaxed);
    return obs->overloads[I].bind_replace(ctx, input);
  }

  static duckdb::unique_ptr<duckdb::LogicalOperator> bind_operator(
    duckdb::ClientContext& ctx,
    duckdb::TableFunctionBindInput& input,
    duckdb::TableIndex bind_index,
    duckdb::vector<duckdb::Identifier>& return_names)
  {
    auto obs = get(ctx);
    obs->binds.fetch_add(1, std::memory_order_relaxed);
    return obs->overloads[I].bind_operator(ctx, input, bind_index, return_names);
  }

  static void scan(duckdb::ClientContext& ctx,
                   duckdb::TableFunctionInput& data,
                   duckdb::DataChunk& output)
  {
    auto obs = get(ctx);
    obs->scans.fetch_add(1, std::memory_order_relaxed);
    obs->overloads[I].scan(ctx, data, output);
  }

  static duckdb::OperatorResultType in_out(duckdb::ExecutionContext& ctx,
                                           duckdb::TableFunctionInput& data,
                                           duckdb::DataChunk& input,
                                           duckdb::DataChunk& output)
  {
    auto obs = get(ctx.client);
    obs->scans.fetch_add(1, std::memory_order_relaxed);
    return obs->overloads[I].in_out(ctx, data, input, output);
  }

  static void assign(duckdb::TableFunction& fn, iceberg_metadata_observer::callbacks const& cb)
  {
    if (cb.bind != nullptr) fn.bind = &bind;
    if (cb.bind_replace != nullptr) fn.bind_replace = &bind_replace;
    if (cb.bind_operator != nullptr) fn.bind_operator = &bind_operator;
    if (cb.scan != nullptr) fn.function = &scan;
    if (cb.in_out != nullptr) fn.in_out_function = &in_out;
  }
};

void assign_metadata_trampoline(duckdb::TableFunction& fn,
                                std::size_t index,
                                iceberg_metadata_observer::callbacks const& cb)
{
  switch (index) {
    case 0: metadata_trampoline<0>::assign(fn, cb); return;
    case 1: metadata_trampoline<1>::assign(fn, cb); return;
    case 2: metadata_trampoline<2>::assign(fn, cb); return;
    case 3: metadata_trampoline<3>::assign(fn, cb); return;
    case 4: metadata_trampoline<4>::assign(fn, cb); return;
    case 5: metadata_trampoline<5>::assign(fn, cb); return;
    case 6: metadata_trampoline<6>::assign(fn, cb); return;
    case 7: metadata_trampoline<7>::assign(fn, cb); return;
    default: FAIL("iceberg_metadata overload count exceeds observer capacity");
  }
}

duckdb::shared_ptr<iceberg_metadata_observer> install_metadata_observer(
  duckdb::DatabaseInstance& instance)
{
  duckdb::ExtensionLoader loader(instance, "lake_iceberg_tb1_observer");
  auto const& entry = loader.GetTableFunction("iceberg_metadata");
  auto const& funcs = entry.functions.functions;
  REQUIRE_FALSE(funcs.empty());
  REQUIRE(funcs.size() <= iceberg_metadata_observer::k_max_overloads);

  auto obs = instance.GetObjectCache().GetOrCreate<iceberg_metadata_observer>(
    iceberg_metadata_observer::k_key);
  REQUIRE(obs);
  REQUIRE(obs->overloads.empty());

  duckdb::TableFunctionSet wrapped("iceberg_metadata");
  for (std::size_t i = 0; i < funcs.size(); ++i) {
    auto copy = *funcs[i];
    iceberg_metadata_observer::callbacks cb{
      copy.bind, copy.bind_replace, copy.bind_operator, copy.function, copy.in_out_function};
    bool const has_bind =
      cb.bind != nullptr || cb.bind_replace != nullptr || cb.bind_operator != nullptr;
    bool const has_scan = cb.scan != nullptr || cb.in_out != nullptr;
    REQUIRE(has_bind);
    REQUIRE((has_scan || cb.bind_replace != nullptr || cb.bind_operator != nullptr));
    obs->overloads.push_back(cb);
    assign_metadata_trampoline(copy, i, cb);
    wrapped.AddFunction(std::move(copy));
  }
  duckdb::CreateTableFunctionInfo info(std::move(wrapped));
  info.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
  loader.RegisterFunction(std::move(info));
  return obs;
}

struct lookup_counts {
  std::atomic<std::uint64_t> total{0};
  std::atomic<std::uint64_t> sirius_s3{0};
  std::atomic<std::uint64_t> s3{0};
};

class secret_lookup_observer final : public duckdb::SecretStorage {
 public:
  explicit secret_lookup_observer(std::shared_ptr<lookup_counts> counts)
    : duckdb::SecretStorage("sirius_l7_tb1_lookup_observer", 30), counts_(std::move(counts))
  {
    persistent = false;
  }

  duckdb::unique_ptr<duckdb::SecretEntry> StoreSecret(
    duckdb::unique_ptr<const duckdb::BaseSecret>,
    duckdb::OnCreateConflict,
    duckdb::optional_ptr<duckdb::CatalogTransaction>) override
  {
    throw duckdb::NotImplementedException("read-only test lookup observer");
  }

  duckdb::vector<duckdb::SecretEntry> AllSecrets(
    duckdb::optional_ptr<duckdb::CatalogTransaction>) override
  {
    return {};
  }

  void DropSecretByName(duckdb::Identifier const&,
                        duckdb::OnEntryNotFound,
                        duckdb::optional_ptr<duckdb::CatalogTransaction>) override
  {
    throw duckdb::NotImplementedException("read-only test lookup observer");
  }

  duckdb::SecretMatch LookupSecret(duckdb::string const&,
                                   duckdb::string const& type,
                                   duckdb::optional_ptr<duckdb::CatalogTransaction>) override
  {
    counts_->total.fetch_add(1, std::memory_order_relaxed);
    if (type == "sirius_s3") {
      counts_->sirius_s3.fetch_add(1, std::memory_order_relaxed);
    } else if (type == "s3") {
      counts_->s3.fetch_add(1, std::memory_order_relaxed);
    }
    return duckdb::SecretMatch();
  }

  duckdb::unique_ptr<duckdb::SecretEntry> GetSecretByName(
    duckdb::string const&, duckdb::optional_ptr<duckdb::CatalogTransaction>) override
  {
    return nullptr;
  }

  bool IncludeInLookups() override { return true; }

 private:
  std::shared_ptr<lookup_counts> counts_;
};

TEST_CASE_METHOD(fixture,
                 "I01: an independently tagged file reads under its new names",
                 "[isolated][lake_iceberg][rename_positive]")
{
  auto p = write(
    "old_names", "SELECT x::INTEGER x,y FROM (VALUES (73,'fox'),(11,'hare')) t(x,y)", "x:1,y:2");
  verify(p, {{"x", "INTEGER", 1}, {"y", "VARCHAR", 2}});
  auto table = install(ice({visible(p)}, ab()));
  auto r     = ok("SELECT a,b FROM " + table);
  REQUIRE(r->GetNames().size() == 2);
  CHECK(r->GetNames()[0].GetIdentifierName() == "a");
  CHECK(r->GetNames()[1].GetIdentifierName() == "b");
  CHECK(sirius::test::collect_rows(*r) == rows{{"11", "hare"}, {"73", "fox"}});
}

TEST_CASE_METHOD(fixture,
                 "I02 I03: field identity survives physical reorder but not id reuse",
                 "[isolated][lake_iceberg]")
{
  auto a = write("xy", "SELECT 31::INTEGER x,'red' y", "x:1,y:2");
  auto b = write("yx", "SELECT 'blue' y,17::INTEGER x", "y:2,x:1");
  verify(a, {{"x", "INTEGER", 1}, {"y", "VARCHAR", 2}});
  verify(b, {{"y", "VARCHAR", 2}, {"x", "INTEGER", 1}});
  auto table = install(ice({visible(a), visible(b)}, ab()));
  CHECK(query("SELECT * FROM " + table) == rows{{"17", "blue"}, {"31", "red"}});
  auto bad = install(ice({visible(a)}, {field("x", T::INTEGER, 3), field("y", T::VARCHAR, 2)}), 8);
  fails("SELECT * FROM " + bad, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "I04 I05: NULL policy is conditional per file and a present value wins",
                 "[isolated][lake_iceberg]")
{
  auto old     = write("old", "SELECT 11::INTEGER id", "id:1");
  auto current = write("current", "SELECT 22::INTEGER id,99::INTEGER added", "id:1,added:3");
  verify(old, {{"id", "INTEGER", 1}});
  verify(current, {{"id", "INTEGER", 1}, {"added", "INTEGER", 3}});
  auto cols =
    std::vector{field("id", T::INTEGER, 1), field("added", T::INTEGER, 3, M::null_if_absent)};
  auto table = install(ice({visible(current), visible(old)}, cols));
  auto out   = ok("SELECT * FROM " + table + " ORDER BY id");
  REQUIRE(out->RowCount() == 2);
  auto cells = out->Collection().GetRows();
  CHECK(cells.GetValue(0, 0).GetValue<int>() == 11);
  CHECK(cells.GetValue(1, 0).IsNull());
  CHECK(cells.GetValue(0, 1).GetValue<int>() == 22);
  CHECK(cells.GetValue(1, 1).GetValue<int>() == 99);
  cols[1].missing = M::required;
  auto good       = install(ice({visible(current)}, cols), 8);
  CHECK(query("SELECT * FROM " + good) == rows{{"22", "99"}});
  auto bad  = install(ice({visible(old)}, cols), 9);
  auto both = install(ice({visible(current), visible(old)}, cols), 10);
  fails("SELECT * FROM " + bad, R::lake_file_schema);
  fails("SELECT * FROM " + both, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "I06: exact annotated types are proved before projection",
                 "[isolated][lake_iceberg]")
{
  struct sample {
    char const* sql;
    char const* type;
    T wanted;
  };
  int id = 1;
  for (auto s : {sample{"19::INTEGER", "INTEGER", T::BIGINT},
                 sample{"2.5::FLOAT", "FLOAT", T::DOUBLE},
                 sample{"'19'::VARCHAR", "VARCHAR", T::BIGINT},
                 sample{"1::UINTEGER", "UINTEGER", T::INTEGER}}) {
    CAPTURE(s.type);
    auto p = write("physical" + std::to_string(id),
                   "SELECT 7::INTEGER kept," + std::string(s.sql) + " rhs",
                   "kept:1,rhs:2");
    verify(p, {{"kept", "INTEGER", 1}, {"rhs", s.type, 2}});
    auto t =
      install(ice({visible(p)}, {field("kept", T::INTEGER, 1), field("rhs", s.wanted, 2)}), id++);
    fails("SELECT kept FROM " + t, R::lake_file_schema);
    fails("SELECT rhs FROM " + t, R::lake_file_schema);
  }
}

TEST_CASE_METHOD(fixture,
                 "I07: an untagged footer provides no absence proof; duplicate IDs are corrupt",
                 "[isolated][lake_iceberg]")
{
  auto plain = write("untagged", "SELECT 5::BIGINT id", "");
  verify(plain, {{"id", "BIGINT", 0}});
  int id = 1;
  for (auto policy : {M::required, M::null_if_absent}) {
    auto table = install(ice({visible(plain)}, {field("id", T::BIGINT, 1, policy)}), id++);
    fails("SELECT * FROM " + table, R::lake_file_schema);
  }
  auto dir  = fs::absolute("test/cpp/scan/data/lake_iceberg");
  auto good = (dir / "two_ids.parquet").string();
  auto bad  = (dir / "duplicate_id.parquet").string();
  verify(good, {{"id", "BIGINT", 1}, {"payload", "VARCHAR", 2}});
  verify(bad, {{"id", "BIGINT", 1}, {"payload", "VARCHAR", 1}});
  auto cols    = std::vector{field("id", T::BIGINT, 1), field("payload", T::VARCHAR, 2)};
  auto control = install(ice({visible(good)}, cols), 3);
  CHECK(query("SELECT * FROM " + control) == rows{{"1", "one"}, {"2", "two"}, {"3", "three"}});
  auto corrupt = install(ice({visible(bad)}, cols), 4);
  fails("SELECT id FROM " + corrupt, R::lake_data_corrupt);
}

TEST_CASE_METHOD(fixture,
                 "I08: six execution types retain typed limits and NULL; six grammar-only types "
                 "refuse before open",
                 "[isolated][lake_iceberg]")
{
  struct sample {
    T type;
    char const* sql;
    char const* low;
    char const* high;
  };
  int id = 1;
  for (auto s : {sample{T::BOOLEAN, "BOOLEAN", "false", "true"},
                 sample{T::INTEGER, "INTEGER", "-2147483648", "2147483647"},
                 sample{T::BIGINT, "BIGINT", "-9223372036854775808", "9223372036854775807"},
                 sample{T::FLOAT, "FLOAT", "-3.4028234663852886e38", "3.4028234663852886e38"},
                 sample{T::DOUBLE, "DOUBLE", "-1.7976931348623157e308", "1.7976931348623157e308"},
                 sample{T::VARCHAR, "VARCHAR", "", "two words"}}) {
    std::string values = "SELECT n::INTEGER n,v::" + std::string(s.sql) + " v FROM (VALUES (0," +
                         sql_literal(s.low) + "),(1," + sql_literal(s.high) + "),(2,NULL)) t(n,v)";
    auto p = write("typed" + std::to_string(id), values, "n:9,v:11");
    verify(p, {{"n", "INTEGER", 9}, {"v", s.sql, 11}});
    auto t = install(ice({visible(p)}, {field("n", T::INTEGER, 9), field("v", s.type, 11)}), id++);
    auto r = ok("SELECT v FROM " + t + " ORDER BY n");
    REQUIRE(r->RowCount() == 3);
    REQUIRE(r->GetTypes()[0].ToString() == s.sql);
    auto cells = r->Collection().GetRows();
    CHECK(cells.GetValue(0, 2).IsNull());
    if (s.type == T::DOUBLE) {
      CHECK(cells.GetValue(0, 0).GetValue<double>() == std::numeric_limits<double>::lowest());
      CHECK(cells.GetValue(0, 1).GetValue<double>() == std::numeric_limits<double>::max());
    } else if (s.type == T::FLOAT) {
      CHECK(cells.GetValue(0, 0).GetValue<float>() == std::numeric_limits<float>::lowest());
      CHECK(cells.GetValue(0, 1).GetValue<float>() == std::numeric_limits<float>::max());
    } else {
      CHECK(cells.GetValue(0, 0).ToString() == s.low);
      CHECK(cells.GetValue(0, 1).ToString() == s.high);
    }
  }
  REQUIRE(obs->open_attempts.load() > 0);
  for (auto type : {T::TINYINT, T::SMALLINT, T::UTINYINT, T::USMALLINT, T::UINTEGER, T::UBIGINT}) {
    auto no_open       = lm::data(scratch.file("not-opened"), 88);
    no_open.visibility = lake::visibility::proved_empty;
    auto r             = ice({no_open}, {field("keep", T::INTEGER, 1), field("rejected", type, 2)});
    lake::validate(*r, {}, {.iceberg = true});  // grammar only, not production admission
    auto n = obs->open_attempts.load();
    validation([&] { (void)install(r, id++); }, R::lake_column_type);
    CHECK(obs->open_attempts.load() == n);
  }
}

TEST_CASE_METHOD(fixture,
                 "I09: gaps own whole row groups; COUNT needs a healthy physical body",
                 "[isolated][lake_iceberg]")
{
  auto p = write("groups", "SELECT range::BIGINT tag FROM range(8192) ORDER BY tag", "tag:8");
  verify(p, {{"tag", "BIGINT", 8}});
  auto gs = groups(p);
  REQUIRE(gs.size() == 4);
  for (auto [start, n] : gs) {
    REQUIRE(start >= 4);
    REQUIRE(n == 2048);
  }
  auto f    = visible(p);
  f.ranges  = std::vector<lake::byte_range>{{gs[0].first, 1}, {gs[2].first, 1}};
  auto cols = std::vector{field("id", T::BIGINT, 8)};
  auto t    = install(ice({f}, cols));
  auto r    = ok("SELECT id FROM " + t + " ORDER BY id");
  REQUIRE(r->RowCount() == 4096);
  auto cells = r->Collection().GetRows();
  for (int i = 0; i < 4096; ++i)
    CHECK(cells.GetValue(0, i).GetValue<std::int64_t>() == (i < 2048 ? i : i + 2048));
  auto whole      = visible(p);
  whole.row_count = 1;
  auto all        = install(ice({whole}, cols), 8);
  auto before     = obs->decodes.load();
  CHECK(query("SELECT count(*) FROM " + all) == rows{{"8192"}});
  REQUIRE(obs->decodes.load() > before);
  auto broken = scratch.file("broken.parquet");
  fs::copy_file(p, broken);
  {
    std::fstream io(broken, std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(io.good());
    io.seekp(gs[0].first);
    std::array<char, 16> zeros{};
    io.write(zeros.data(), zeros.size());
    REQUIRE(io.good());
  }
  REQUIRE(groups(broken) == gs);
  verify(broken, {{"tag", "BIGINT", 8}});
  auto corrupt = install(ice({visible(broken)}, cols), 9);
  fails("SELECT count(*) FROM " + corrupt, R::lake_data_corrupt);
}

TEST_CASE_METHOD(fixture,
                 "I09: an empty file still proves dropped declared field types",
                 "[isolated][lake_iceberg]")
{
  auto p = write("empty", "SELECT 7::INTEGER id,'s' other WHERE false", "id:1,other:2");
  REQUIRE(groups(p).empty());
  verify(p, {{"id", "INTEGER", 1}, {"other", "VARCHAR", 2}});
  auto t = install(ice({visible(p)}, {field("n", T::INTEGER, 1), field("v", T::VARCHAR, 2)}));
  auto r = ok("SELECT n FROM " + t);
  CHECK(r->RowCount() == 0);
  CHECK(r->GetTypes()[0] == duckdb::LogicalType::INTEGER);
  auto bad = install(ice({visible(p)}, {field("n", T::INTEGER, 1), field("v", T::BIGINT, 2)}), 8);
  fails("SELECT n FROM " + bad, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "I10: explicit positions-off policy remains negative on later builds",
                 "[isolated][lake_iceberg]")
{
  auto p = write("data", "SELECT 7::INTEGER v", "v:1");
  verify(p, {{"v", "INTEGER", 1}});
  auto cols    = std::vector{field("id", T::INTEGER, 1)};
  auto f       = visible(p);
  auto control = install(ice({f}, cols));
  CHECK(query("SELECT * FROM " + control) == rows{{"7"}});
  REQUIRE(obs->open_attempts.load() > 0);
  f.visibility = lake::visibility::listed;
  f.deletes    = {0};
  auto r =
    ice({f}, cols, {{lake::delete_kind::position, scratch.file("sidecar"), 64, std::nullopt}});
  validation([&] { lake::validate(*r, {}, {.iceberg = true, .position_deletes = false}); },
             R::lake_position_deletes);
  if (!lake::engine_capabilities().position_deletes) {
    auto n = obs->open_attempts.load();
    validation([&] { (void)install(r, 8); }, R::lake_position_deletes);
    CHECK(obs->open_attempts.load() == n);
  }
}

TEST_CASE_METHOD(fixture,
                 "I11: SQL walks the manifest; a lake declaration does not",
                 "[isolated][lake_iceberg]")
{
  auto p = write("rows", "SELECT 42::INTEGER a", "a:1");
  verify(p, {{"a", "INTEGER", 1}});
  auto ext = std::getenv("SIRIUS_TEST_ICEBERG_EXTENSION");
  ok(ext && *ext ? "LOAD " + sql_literal(ext) : "LOAD iceberg");
  auto meta_obs = install_metadata_observer(*db->instance);
  auto path =
    fs::absolute("test/cpp/integration/data/iceberg_v2_delete/metadata/v1.metadata.json").string();
  REQUIRE(fs::exists(path));
  auto walks = [&] {
    return sirius::test::get_transparent_execution_stats(*con).iceberg_manifest_walks;
  };
  auto binds = [&] { return meta_obs->binds.load(std::memory_order_relaxed); };
  auto scans = [&] { return meta_obs->scans.load(std::memory_order_relaxed); };

  auto const direct_binds0 = binds();
  auto const direct_scans0 = scans();
  auto const direct_rows   = query("SELECT file_path FROM iceberg_metadata(" + sql_literal(path) +
                                 ",snapshot_from_id=2000000000000000001)");
  auto const direct_binds  = binds() - direct_binds0;
  auto const direct_scans  = scans() - direct_scans0;
  INFO("I11 direct iceberg_metadata control: rows=" << direct_rows.size() << " binds="
                                                    << direct_binds << " scans=" << direct_scans);
  REQUIRE_FALSE(direct_rows.empty());
  REQUIRE(direct_binds > 0);
  REQUIRE(direct_scans > 0);

  auto const sql_walks0 = walks();
  auto const sql_binds0 = binds();
  auto const sql_scans0 = scans();
  CHECK(query("SELECT fruit,count FROM iceberg_scan(" + sql_literal(path) +
              ",snapshot_from_id=2000000000000000001)") ==
        rows{{"apple", "1"}, {"cherry", "3"}, {"elderberry", "5"}});
  auto const sql_walks = walks() - sql_walks0;
  auto const sql_binds = binds() - sql_binds0;
  auto const sql_scans = scans() - sql_scans0;
  INFO("I11 SQL iceberg_scan control: walks=" << sql_walks << " binds=" << sql_binds
                                              << " scans=" << sql_scans);
  REQUIRE(sql_walks > 0);
  REQUIRE(sql_binds > 0);
  REQUIRE(sql_scans > 0);

  auto const decl_walks0 = walks();
  auto const decl_binds0 = binds();
  auto const decl_scans0 = scans();
  auto t                 = install(ice({visible(p)}, {field("renamed", T::INTEGER, 1)}));
  CHECK(query("SELECT * FROM " + t) == rows{{"42"}});
  auto const decl_walks = walks() - decl_walks0;
  auto const decl_binds = binds() - decl_binds0;
  auto const decl_scans = scans() - decl_scans0;
  INFO("I11 declared Iceberg scan: walks=" << decl_walks << " binds=" << decl_binds
                                           << " scans=" << decl_scans);
  CHECK(decl_walks == 0);
  CHECK(decl_binds == 0);
  CHECK(decl_scans == 0);
}

TEST_CASE_METHOD(fixture,
                 "I12: a real populated matching pin does not supply stale lake rows",
                 "[isolated][lake_iceberg]")
{
  auto p    = write("pin", "SELECT 111::BIGINT id", "id:1");
  auto next = write("current", "SELECT 222::BIGINT id", "id:1");
  verify(p, {{"id", "BIGINT", 1}});
  verify(next, {{"id", "BIGINT", 1}});
  REQUIRE(fs::file_size(p) == fs::file_size(next));
  auto name = scratch.path().filename().string();
  struct cleanup {
    duckdb::Connection& con;
    std::string name;
    ~cleanup() { con.Query("CALL unpin_table(" + sql_literal(name) + ")"); }
  } guard{*con, name};
  ok("CALL pin_table(" + sql_literal(p) + ",tier='gpu',name=" + sql_literal(name) + ")");
  auto state = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(state);
  std::vector<std::string> paths{p};
  auto pin = state->get_scan_manager().find_pinned_entry_for_parquet_files(paths);
  REQUIRE(pin);
  REQUIRE(pin->cache_info.matches_parquet_files(paths));
  REQUIRE(pin->num_rows == 1);
  REQUIRE_FALSE(pin->data_batches_by_column.at("id").empty());
  auto r = ice({visible(p)}, {field("id", T::BIGINT, 1)});
  fs::rename(next, p);
  CHECK(query("SELECT * FROM " + install(r)) == rows{{"222"}});
}
TEST_CASE_METHOD(fixture,
                 "Nested neighbours do not hide scalar identity",
                 "[isolated][lake_iceberg]")
{
  auto p = write("nested",
                 "SELECT struct_pack(x := 11::BIGINT) details, 73::BIGINT old",
                 "details:{__duckdb_field_id:7,x:8},old:9");
  auto t = install(ice({visible(p)}, {field("renamed", T::BIGINT, 9)}));
  CHECK(query("SELECT * FROM " + t) == rows{{"73"}});
  auto group = install(ice({visible(p)}, {field("typed", T::BIGINT, 7)}), 8);
  fails("SELECT * FROM " + group, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "An optional top-level field is absent when only a nested child has its id",
                 "[isolated][lake_iceberg]")
{
  auto p = write("nested",
                 "SELECT struct_pack(x := 11::BIGINT) details, 73::BIGINT old",
                 "details:{__duckdb_field_id:7,x:8},old:9");
  auto t = install(
    ice({visible(p)},
        {field("renamed", T::BIGINT, 9), field("absent", T::BIGINT, 8, M::null_if_absent)}));
  CHECK(query("SELECT renamed FROM " + t) == rows{{"73"}});
  auto r = ok("SELECT absent FROM " + t);
  REQUIRE(r->RowCount() == 1);
  CHECK(r->Collection().GetRows().GetValue(0, 0).IsNull());
  auto required =
    install(ice({visible(p)}, {field("renamed", T::BIGINT, 9), field("needed", T::BIGINT, 8)}), 8);
  fails("SELECT renamed FROM " + required, R::lake_file_schema);
  fails("SELECT needed FROM " + required, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "A top-level id repeated below a struct is corrupt under either missing policy",
                 "[isolated][lake_iceberg]")
{
  auto p = fs::absolute("test/cpp/scan/data/lake_iceberg/nested_collision.parquet").string();
  verify(p, {{"child", "BIGINT", 9}, {"old", "BIGINT", 9}});
  for (auto policy : {M::required, M::null_if_absent}) {
    auto t =
      install(ice({visible(p)}, {field("v", T::BIGINT, 9, policy)}), policy == M::required ? 7 : 8);
    fails("SELECT v FROM " + t, R::lake_data_corrupt);
  }
}

TEST_CASE_METHOD(fixture,
                 "An incompletely tagged footer cannot prove absence",
                 "[isolated][lake_iceberg]")
{
  auto p = fs::absolute("test/cpp/scan/data/lake_iceberg/partial.parquet").string();
  verify(p, {{"id", "BIGINT", 1}, {"payload", "VARCHAR", 0}});
  auto t = install(ice({visible(p)}, {field("renamed", T::BIGINT, 1)}));
  fails("SELECT * FROM " + t, R::lake_file_schema);
}

TEST_CASE_METHOD(fixture,
                 "Mapping without a supported row-count carrier refuses",
                 "[isolated][lake_iceberg]")
{
  auto p = write("carrier", "SELECT DATE '2001-01-01' d", "d:7");
  verify(p, {{"d", "DATE", 7}});
  auto t = install(ice({visible(p)}, {field("absent", T::BIGINT, 1, M::null_if_absent)}));
  fails("SELECT * FROM " + t, R::lake_physical_encoding);
}

TEST_CASE_METHOD(fixture,
                 "A routed Iceberg scan certifies its materializer and reads by id",
                 "[isolated][lake_iceberg][s3][integration]")
{
  namespace sc = sirius::object_store_scope;
  auto p       = write("routed", "SELECT 73::BIGINT old", "old:9");
  sirius::test::lake_peer::server server(p, "\"object-v1\"");
  sc::settings settings;
  settings.endpoint     = server.endpoint();
  settings.region       = "us-east-2";
  settings.access_key   = "peer-test-key";
  settings.secret_key   = "peer-test-secret";
  settings.transport    = sc::transport_http;
  settings.signing_mode = sc::signing_header;
  settings.uri_prefix   = "s3://lake-peer/";
  auto f                = visible(p);
  f.location            = "s3://lake-peer/object";

  auto lookups = std::make_shared<lookup_counts>();
  duckdb::SecretManager::Get(*db->instance)
    .LoadSecretStorage(duckdb::make_uniq<secret_lookup_observer>(lookups));
  auto const ctrl_total0     = lookups->total.load(std::memory_order_relaxed);
  auto const ctrl_sirius_s30 = lookups->sirius_s3.load(std::memory_order_relaxed);
  auto const ctrl_s30        = lookups->s3.load(std::memory_order_relaxed);
  (void)sirius::io::s3::resolve_duckdb_s3_secret(
    *con->context, f.location, sirius::io::s3::object_store_config{});
  auto const ctrl_total     = lookups->total.load(std::memory_order_relaxed) - ctrl_total0;
  auto const ctrl_sirius_s3 = lookups->sirius_s3.load(std::memory_order_relaxed) - ctrl_sirius_s30;
  auto const ctrl_s3        = lookups->s3.load(std::memory_order_relaxed) - ctrl_s30;
  INFO("Routed S3 resolver positive control: total=" << ctrl_total << " sirius_s3="
                                                     << ctrl_sirius_s3 << " s3=" << ctrl_s3);
  REQUIRE(ctrl_total >= 2);
  REQUIRE(ctrl_sirius_s3 >= 1);
  REQUIRE(ctrl_s3 >= 1);

  auto const decl_total0     = lookups->total.load(std::memory_order_relaxed);
  auto const decl_sirius_s30 = lookups->sirius_s3.load(std::memory_order_relaxed);
  auto const decl_s30        = lookups->s3.load(std::memory_order_relaxed);
  std::array stores{settings};
  std::array batch{lake::declared_scan{7, ice({f}, {field("n", T::BIGINT, 9)})}};
  lake::declare_options options;
  options.stores   = lake::make_store_set(stores);
  options.observer = obs;
  generations.push_back(lake::declare_scans(*con->context, batch, {}, options));
  auto sql = "SELECT * FROM " + lm::fixture::marker(7);
  con->BeginTransaction();
  sirius::planner::scan_contract_provenance provenance;
  provenance.finalize_generation = 1;
  sirius::planner::sirius_physical_plan_generator gen(*con->context, provenance);
  auto plan = gen.create_plan(con->ExtractPlan(sql));
  REQUIRE(plan);
  REQUIRE(gen.read_views->entries().size() == 1);
  CHECK(gen.read_views->entries().front().contract.materializer.kind ==
        sirius::op::scan::materializer_kind::iceberg);
  con->Commit();
  CHECK(query(sql) == rows{{"73"}});
  CHECK(server.probes() > 0);
  auto const decl_total     = lookups->total.load(std::memory_order_relaxed) - decl_total0;
  auto const decl_sirius_s3 = lookups->sirius_s3.load(std::memory_order_relaxed) - decl_sirius_s30;
  auto const decl_s3        = lookups->s3.load(std::memory_order_relaxed) - decl_s30;
  INFO("Routed Iceberg declared scan secret lookups: total="
       << decl_total << " sirius_s3=" << decl_sirius_s3 << " s3=" << decl_s3);
  CHECK(decl_total == 0);
  CHECK(decl_sirius_s3 == 0);
  CHECK(decl_s3 == 0);
}
}  // namespace
