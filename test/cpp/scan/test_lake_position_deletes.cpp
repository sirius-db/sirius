// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_position_deletes.hpp"
#include "utils/lake_position_fixture.hpp"

namespace {
TEST_CASE_METHOD(fixture,
                 "P01: a whole listed file exports exactly its live ids",
                 "[isolated_context][lake_deletes][whole_positive]")
{
  auto p = data("ten", 100, 10);
  auto d = side("positions", {{p, 0}, {p, 7}, {p, 9}});
  CHECK(run({{p, "", {0}, {}}}, {d}) == ids{113, 126, 139, 152, 165, 178, 204});
}

TEST_CASE_METHOD(fixture,
                 "P02 P03: a sidecar row needs both its declared edge and its exact key",
                 "[isolated_context][lake_deletes]")
{
  auto a = data("a", 100, 4), b = data("b", 700, 4);
  std::string ka = "s3://table/old/a", kb = "s3://table/old/b";
  auto s1 = side("s1", {{ka, 1}, {kb, 0}});
  auto s2 = side("s2", {{kb, 2}, {ka, 3}});
  CHECK(run({{a, ka, {0}, {}}, {b, kb, {1}, {}}}, {s1, s2}) == ids{100, 126, 139, 700, 713, 739});
  auto reversed = run({{b, kb, {0}, {}}, {a, ka, {1}, {}}}, {s2, s1});
  CHECK(reversed == ids{100, 126, 139, 700, 713, 739});
}

TEST_CASE_METHOD(fixture,
                 "P04 P07: duplicate positions apply once; lookalike keys never match",
                 "[isolated_context][lake_deletes]")
{
  auto p          = data("different-read-location", 10, 8);
  std::string key = "s3://lake/data/part.parquet";
  auto a          = side("overlap",
                         {{key, 1},
                          {key, 1},
                          {key, 4},
                          {"s3://lake/other/part.parquet", 0},
                          {"data/part.parquet", 2},
                          {"s3://lake/data//part.parquet", 3},
                          {"s3a://lake/data/part.parquet", 5},
                          {p, 6}});
  auto b          = side("other", {{key, 4}, {key, 7}});
  CHECK(run({{p, key, {0, 1}, {}}}, {a, b}) == ids{10, 36, 49, 75, 88});
}

TEST_CASE_METHOD(fixture,
                 "P05 P06: absolute positions precede a residual across disjoint row groups",
                 "[isolated_context][lake_deletes][ranged_positive]")
{
  auto p  = data("groups", 100000, 8192, true);
  auto gs = groups(p);
  REQUIRE(gs.size() == 4);
  for (auto [start, n] : gs) {
    REQUIRE(start >= 4);
    REQUIRE(n == 2048);
  }
  std::set<int> removed{
    0, 4, 2046, 2047, 2048, 3000, 4095, 4096, 4097, 6142, 6143, 6144, 7000, 8191};
  std::vector<side_row> pairs;
  for (int i : removed)
    pairs.emplace_back(p, i);
  auto d = side("delete-all-groups", pairs);
  target even{p, "", {0}, {{gs[0].first, 1}, {gs[2].first, 1}}};
  target odd{p, "", {0}, {{gs[1].first, 1}, {gs[3].first, 1}}};
  ids ev, od;
  for (int i = 0; i < 8192; ++i) {
    if (!removed.contains(i) && ((i % 2 == 0) ? i % 5 < 3 : i % 3 == 0))
      ((i / 2048) % 2 ? od : ev).push_back(100000 + 13 * i);
  }
  auto left  = run({even}, {d}, true);
  auto right = run({odd}, {d}, true);
  REQUIRE(left == ev);
  REQUIRE(right == od);
  auto whole = run({{p, "", {0}, {}}}, {d}, true);
  left.insert(left.end(), right.begin(), right.end());
  std::sort(left.begin(), left.end());
  CHECK(left == whole);
}

TEST_CASE_METHOD(fixture,
                 "P08: same-length byte damage distinguishes format, footer and payload",
                 "[isolated_context][lake_deletes]")
{
  auto p    = data("a", 10, 4);
  auto good = side("valid", {{p, 1}});
  target t{p, "", {0}, {}};
  CHECK(run({t}, {good}) == ids{10, 36, 49});
  std::ifstream input(good.path, std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(input), {}};
  REQUIRE(bytes.size() == good.size);
  REQUIRE(bytes.substr(0, 4) == "PAR1");
  REQUIRE(bytes.substr(bytes.size() - 4) == "PAR1");
  auto tail                  = bytes.size() - 8;
  std::uint32_t footer_bytes = 0;
  for (int i = 0; i < 4; ++i)
    footer_bytes |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[tail + i]))
                    << (8 * i);
  REQUIRE(footer_bytes > 0);
  REQUIRE(footer_bytes < tail - 4);
  auto footer = tail - footer_bytes;
  auto gs     = groups(good.path);
  REQUIRE(gs.size() == 1);
  REQUIRE(gs[0].first + 16 <= footer);
  for (int arm = 0; arm < 4; ++arm) {
    auto b = bytes;
    if (arm == 0) b.replace(0, 4, "BAD!");
    if (arm == 1) b.replace(b.size() - 4, 4, "BAD!");
    if (arm == 2) b[footer] = static_cast<char>(0xff);
    if (arm == 3) b.replace(gs[0].first, 16, 16, '\0');
    auto q = dir.file("bad" + std::to_string(arm) + ".parquet");
    {
      std::ofstream out(q, std::ios::binary);
      out.write(b.data(), b.size());
      REQUIRE(out.good());
    }
    REQUIRE(fs::file_size(q) == good.size);
    if (arm == 3) {
      REQUIRE(groups(q) == gs);
      verify(q, {{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", pos_id}});
    }
    prep_failure(
      t, {q, good.size}, arm < 2 ? "lake_position_file_format" : "lake_position_file_corrupt");
  }
}

TEST_CASE_METHOD(
  fixture,
  "P08 P09: sidecar schema, nullable cells and negative positions have different origins",
  "[isolated_context][lake_deletes]")
{
  auto p = data("a", 10, 4);
  target t{p, "", {0}, {}};
  std::string path = sql_literal(p);
  std::string tags = "file_path:2147483546,pos:2147483545";
  schema fields{{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", pos_id}};
  auto bad = [&](
               std::string name, std::string sql, std::string ids, schema shape, std::string why) {
    auto d = body(name, "SELECT " + sql, ids, shape);
    prep_failure(t, d, why);
  };
  bad("missing",
      path + " file_path",
      "file_path:2147483546",
      {{"file_path", "VARCHAR", path_id}},
      "lake_position_file_schema");
  bad("int32",
      path + " file_path,1::INTEGER pos",
      tags,
      {{"file_path", "VARCHAR", path_id}, {"pos", "INTEGER", pos_id}},
      "lake_position_file_schema");
  bad("blob",
      "encode(" + path + ") file_path,1::BIGINT pos",
      tags,
      {{"file_path", "BLOB", path_id}, {"pos", "BIGINT", pos_id}},
      "lake_position_file_schema");
  bad("path-id",
      path + " file_path,1::BIGINT pos",
      "file_path:10,pos:2147483545",
      {{"file_path", "VARCHAR", 10}, {"pos", "BIGINT", pos_id}},
      "lake_position_file_schema");
  bad("pos-id",
      path + " file_path,1::BIGINT pos",
      "file_path:2147483546,pos:11",
      {{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", 11}},
      "lake_position_file_schema");
  bad(
    "null-path", "NULL::VARCHAR file_path,1::BIGINT pos", tags, fields, "lake_position_null_path");
  bad("null-pos", path + " file_path,NULL::BIGINT pos", tags, fields, "lake_position_null_pos");
  bad("negative", path + " file_path,(-1)::BIGINT pos", tags, fields, "lake_position_negative");

  auto extra = write("with-row",
                     "SELECT " + path + " file_path,1::BIGINT pos,{'id':999::BIGINT} AS \"row\"",
                     tags + ",'row':{__duckdb_field_id:2147483544,id:1}");
  verify(extra,
         {{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", pos_id}, {"id", "BIGINT", 1}});
  offline("SELECT num_children FROM parquet_schema(" + sql_literal(extra) +
            ") WHERE name='row' AND field_id=2147483544",
          [&](auto& r) {
            REQUIRE(r.RowCount() == 1);
            REQUIRE(r.Collection().GetRows().GetValue(0, 0).template GetValue<int>() == 1);
          });
  CHECK(run({t}, {{extra, fs::file_size(extra)}}) == ids{10, 36, 49});
}

TEST_CASE_METHOD(
  fixture,
  "P10 P11: whole-file bounds precede range pruning; wrong sidecar size fails in prepare",
  "[isolated_context][lake_deletes]")
{
  auto p  = data("ten", 100, 10);
  auto gs = groups(p);
  REQUIRE(gs.size() == 1);
  REQUIRE(gs[0].first > 0);
  target empty{p, "", {0}, {{0, 1}}, 999};
  auto valid = side("valid", {{p, 9}});
  CHECK(run({empty}, {valid}).empty());
  auto bounds = side("past-last", {{p, 10}});
  for (auto spans : {empty.spans, ranges{}}) {
    auto t  = empty;
    t.spans = spans;
    auto f  = built({t}, {bounds});
    success("prepare", [&](auto& s) { f->prepare(s); });
    refuses([&](auto& s) { f->run(s); }, C::failed, "lake_position_bounds", P::execution);
  }
  ++valid.size;
  prep_failure({p, "", {0}, {}}, valid, "lake_object_size");
}

TEST_CASE_METHOD(fixture,
                 "P16: a no-work build runs directly; a listed build requires preparation",
                 "[isolated_context][lake_deletes]")
{
  auto p    = data("plain", 10, 3);
  auto none = built({{p, "", {}, {}}}, {});
  success("run without preparation", [&](auto& s) { none->run(s); });
  REQUIRE(exported(*none, false) == ids{10, 23, 36});
  none.reset();
  auto d = side("remove-one", {{p, 0}});
  target t{p, "", {0}, {}};
  auto premature = built({t}, {d});
  auto observed  = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*premature, observed);
  refuses([&](auto& s) { premature->run(s); }, C::invalid, "lake_call_order", P::execution);
  CHECK(observed->reader_starts.load() == 0);
  CHECK(observed->first_claims.load() == 0);
  premature.reset();
  auto f = built({t}, {d});
  success("first prepare", [&](auto& s) { f->prepare(s); });
  ffi::LakeStatus again{};
  try {
    f->prepare(again);
  } catch (std::exception const&) { /* return convention not frozen */
  }
  success("run", [&](auto& s) { f->run(s); });
  CHECK(exported(*f, false) == ids{23, 36});
}

TEST_CASE_METHOD(fixture,
                 "P15: typed relay keeps a preparation failure at either end of a real stream",
                 "[isolated_context][lake_deletes]")
{
  auto p     = data("source", 10, 3);
  auto good  = side("valid", {{p, 0}});
  auto bad   = side("negative", {{p, -1}});
  auto donor = data("donor", 700, 1);
  for (bool poisoned : {false, true}) {
    auto d = poisoned ? bad : good;
    {  // The delete-bearing fragment owns the sending stream.
      auto sender = ffi::make_fragment(*ctx), receiver = ffi::make_fragment(*ctx);
      sender->declare_output(11);
      declare_on(*sender, scan_id, {{p, "", {0}, {}}}, {d});
      success("source build", [&](auto& s) { sender->build(plan(false), s); });
      receiver->declare_input_column(22, "id", "BIGINT");
      auto read = root_plan(stream_read(22));
      receiver->build(read);
      auto relay = [&](auto& s) { return receiver->relay_from(*sender, 11, 22, 0, s); };
      if (poisoned) {
        refuses([&](auto& s) { sender->prepare(s); },
                C::failed,
                "lake_position_negative",
                P::preparation);
        refuses(relay, C::failed, "lake_position_negative", P::preparation);
      } else {
        success("prepare", [&](auto& s) { sender->prepare(s); });
        success("sender run", [&](auto& s) { sender->run(s); });
        success("relay", [&](auto& s) { REQUIRE(relay(s) > 0); });
        success("receiver run", [&](auto& s) { receiver->run(s); });
        CHECK(exported(*receiver, false) == ids{23, 36});
      }
    }
    {  // The delete-bearing receiver has a real input and a healthy, runnable sender.
      auto sender = ffi::make_fragment(*ctx), receiver = ffi::make_fragment(*ctx);
      sender->declare_output(31);
      declare_on(*sender, 8, {{donor, "", {}, {}}}, {});
      success("donor build", [&](auto& s) { sender->build(plan(false, 8), s); });
      receiver->declare_input_column(42, "id", "BIGINT");
      declare_on(*receiver, scan_id, {{p, "", {0}, {}}}, {d});
      substrait::Plan lake;
      REQUIRE(lake.ParseFromString(plan(false)));
      substrait::Rel both;
      auto* un = both.mutable_set();
      un->set_op(substrait::SetRel::SET_OP_UNION_ALL);
      *un->add_inputs() = lake.relations(0).root().input();
      *un->add_inputs() = stream_read(42);
      auto bytes        = root_plan(std::move(both));
      success("receiver build", [&](auto& s) { receiver->build(bytes, s); });
      success("donor run", [&](auto& s) { sender->run(s); });
      auto relay = [&](auto& s) { return receiver->relay_from(*sender, 31, 42, 0, s); };
      if (poisoned) {
        refuses([&](auto& s) { receiver->prepare(s); },
                C::failed,
                "lake_position_negative",
                P::preparation);
        refuses(relay, C::failed, "lake_position_negative", P::preparation);
      } else {
        success("prepare", [&](auto& s) { receiver->prepare(s); });
        success("relay", [&](auto& s) { REQUIRE(relay(s) > 0); });
        success("receiver run", [&](auto& s) { receiver->run(s); });
        CHECK(exported(*receiver, false) == ids{23, 36, 700});
      }
    }
  }
}

TEST_CASE("P18 P21: declaration count and positions/ranged policy refusals are isolated",
          "[lake_deletes]")
{
  auto make = [](bool ranged, int count) {
    lake::request_builder b;
    lake::header h;
    h.profile = lake::profile::iceberg;
    b.set_header(std::move(h));
    b.add_column({"id",
                  sirius::logical_type::make(sirius::type_id::BIGINT),
                  true,
                  1,
                  lake::missing_policy::required});
    lake::data_file f;
    f.location   = "/fixture/data";
    f.size       = 100;
    f.visibility = lake::visibility::listed;
    if (ranged) f.ranges = ranges{{4, 1}};
    for (int i = 0; i < count; ++i)
      f.deletes.push_back(b.add_delete_file(
        {lake::delete_kind::position, "/fixture/delete" + std::to_string(i), 64, std::nullopt}));
    b.add_file(std::move(f));
    return std::move(b).build();
  };
  auto reject =
    [](auto const& r, lake::lake_limits lim, lake::lake_capabilities cap, lake::reason why) {
      try {
        lake::validate(r, lim, cap);
      } catch (lake::lake_scan_error const& e) {
        CHECK(e.cls() == C::unsupported);
        CHECK(e.reason() == why);
        CHECK(e.phase() == P::validation);
        return;
      }
      FAIL("validator admitted over-limit or disabled work");
    };
  auto whole = make(false, 1), ranged = make(true, 1), two = make(false, 2);
  lake::lake_capabilities on{
    .iceberg = true, .position_deletes = true, .ranged_position_deletes = true};
  lake::validate(ranged, {}, on);
  auto whole_only                    = on;
  whole_only.ranged_position_deletes = false;
  lake::validate(whole, {}, whole_only);
  reject(ranged, {}, whole_only, lake::reason::lake_range_with_positional_deletes);
  reject(whole, {}, {.iceberg = true}, lake::reason::lake_position_deletes);
  lake::lake_limits lim;
  lim.request_delete_files = 1;
  lake::validate(whole, lim, on);
  reject(two, lim, on, lake::reason::lake_request_limit);
}

TEST_CASE_METHOD(fixture,
                 "P20: a join over two declared lake scans prepares both inputs",
                 "[isolated_context][lake_deletes]")
{
  auto a = data("left", 100, 3), b = data("right", 700, 3);
  auto sa = side("left-positions", {{a, 1}}), sb = side("right-positions", {{b, 0}});
  auto f = ffi::make_fragment(*ctx);
  declare_on(*f, 3, {{a, "", {0}, {}}}, {sa});
  declare_on(*f, 4, {{b, "", {0}, {}}}, {sb});
  substrait::Plan left, right;
  REQUIRE(left.ParseFromString(plan(false, 3)));
  REQUIRE(right.ParseFromString(plan(false, 4)));
  auto join = [&](substrait::Rel const& second, std::string const& output_name) {
    substrait::Rel both;
    auto* cross             = both.mutable_cross();
    *cross->mutable_left()  = left.relations(0).root().input();
    *cross->mutable_right() = second;
    substrait::Rel chosen;
    auto* project             = chosen.mutable_project();
    *project->mutable_input() = std::move(both);
    selection(*project->add_expressions(), 1);
    project->mutable_common()->mutable_emit()->add_output_mapping(2);
    return root_plan(std::move(chosen), output_name);
  };
  auto two_lakes = join(right.relations(0).root().input(), "id");
  auto seen      = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*f, seen);
  success("joined build", [&](auto& s) { f->build(two_lakes, s); });
  CHECK(seen->reader_starts.load() == 0);
  success("joined prepare", [&](auto& s) { f->prepare(s); });
  CHECK(seen->sidecars_validated.load() == 2);
  CHECK(seen->installs.load() == 1);
  success("joined run", [&](auto& s) { f->run(s); });
  CHECK(exported(*f, false) == ids{713, 713, 726, 726});
  f.reset();

  // Exercise a real native scan, not a join that the optimizer can replace by a constant.
  offline("ATTACH " + sql_literal(dir.file("native.db")) + " AS sibling", [](auto&) {});
  offline("USE sibling", [](auto&) {});
  offline(
    "CREATE TABLE physical_sibling AS SELECT v::BIGINT real_native FROM (VALUES (801),(809)) t(v)",
    [](auto&) {});
  offline("CHECKPOINT sibling", [](auto&) {});
  auto mixed = ffi::make_fragment(*ctx);
  declare_on(*mixed, 3, {{a, "", {0}, {}}}, {sa});
  substrait::Rel native;
  auto* rd = native.mutable_read();
  rd->mutable_named_table()->add_names("physical_sibling");
  auto* schema = rd->mutable_base_schema();
  schema->add_names("real_native");
  auto* st = schema->mutable_struct_();
  st->set_nullability(substrait::Type_Nullability_NULLABILITY_REQUIRED);
  st->add_types()->mutable_i64()->set_nullability(substrait::Type_Nullability_NULLABILITY_NULLABLE);
  auto native_join = join(native, "real_native");
  ffi::LakeStatus build_status{};
  auto mixed_seen = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*mixed, mixed_seen);
  try {
    mixed->build(native_join, build_status);
  } catch (std::exception const&) {
    REQUIRE(build_status.present);
    CHECK(build_status.cls == wire(C::unsupported));
    CHECK(reason_name(build_status.reason) == "lake_preparation_shape");
    CHECK(build_status.phase == wire(P::validation));
    CHECK(mixed_seen->sidecars_opened.load() == 0);
    return;
  }
  // A safely admitted mixed plan must finish; success alone cannot prove a guard was released.
  REQUIRE_FALSE(build_status.present);
  CHECK(mixed_seen->reader_starts.load() == 0);
  success("mixed prepare", [&](auto& s) { mixed->prepare(s); });
  success("mixed run", [&](auto& s) { mixed->run(s); });
  CHECK(exported(*mixed, false, "real_native") == ids{801, 801, 809, 809});
}
}  // namespace
