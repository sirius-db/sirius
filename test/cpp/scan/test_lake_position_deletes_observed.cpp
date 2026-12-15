// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_position_deletes.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/lake/lake_scan_limits.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "sirius_context.hpp"
#include "utils/ffi_object_store_fixture.hpp"
#include "utils/lake_peer_process.hpp"
#include "utils/lake_position_fixture.hpp"
#include "utils/s3_backend.hpp"
#include "utils/s3_test_env.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <stop_token>
#include <thread>

namespace {
struct denying_provider : sirius::scan_manager::reservation_provider {
  std::optional<sirius::scan_manager::reservation_grant> request(
    sirius::scan_manager::memory_space_id, uint64_t) override
  {
    return std::nullopt;
  }
};

std::uint64_t host_quantum(fixture& self)
{
  std::uint64_t configured = 0, granularity = 0;
  ffi::testing::with_connection(*self.ctx, [&](duckdb::Connection& con) {
    auto state = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(state);
    for (auto const& space : state->get_config().get_memory_space_configs()) {
      if (auto const* host = std::get_if<cucascade::memory::host_memory_space_config>(&space)) {
        REQUIRE(configured == 0);
        configured = host->block_size;
      }
    }
    auto& memory     = state->get_memory_manager();
    auto const hosts = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE(hosts.size() == 1);
    sirius::scan_manager::host_reservation_provider provider(memory);
    granularity = provider.allocation_granularity(hosts.front()->get_id());
  });
  REQUIRE(configured == cucascade::memory::default_block_size);
  REQUIRE(granularity == configured);
  return configured;
}

struct sidecar_layout {
  std::uint64_t file_bytes        = 0;
  std::uint64_t footer_bytes      = 0;
  std::uint64_t row_groups        = 0;
  std::uint64_t path_encoded      = 0;
  std::uint64_t path_uncompressed = 0;
  std::uint64_t pos_encoded       = 0;
  std::uint64_t pos_uncompressed  = 0;
  std::string path_codec;
  std::string pos_codec;
};

sidecar_layout inspect_sidecar(fixture& self, std::string const& path)
{
  sidecar_layout out;
  out.file_bytes = fs::file_size(path);
  REQUIRE(out.file_bytes >= 12);
  std::ifstream in(path, std::ios::binary);
  std::array<char, 4> head{};
  std::array<unsigned char, 8> tail{};
  REQUIRE(in.read(head.data(), 4).good());
  REQUIRE(std::string_view(head.data(), 4) == "PAR1");
  in.seekg(-8, std::ios::end);
  REQUIRE(in.read(reinterpret_cast<char*>(tail.data()), 8).good());
  REQUIRE(std::memcmp(tail.data() + 4, "PAR1", 4) == 0);
  for (int i = 0; i < 4; ++i)
    out.footer_bytes |= std::uint64_t{tail[i]} << (8 * i);
  REQUIRE(out.footer_bytes > 0);
  REQUIRE(out.footer_bytes <= out.file_bytes - 12);
  self.verify(path, {{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", pos_id}});
  self.offline(
    "SELECT row_group_id::UBIGINT, path_in_schema, compression, "
    "total_compressed_size::UBIGINT, total_uncompressed_size::UBIGINT "
    "FROM parquet_metadata(" +
      sql_literal(path) + ") ORDER BY row_group_id, column_id",
    [&](auto& q) {
      std::set<std::uint64_t> seen_groups;
      auto rows = q.Collection().GetRows();
      REQUIRE(q.RowCount() >= 2);
      for (duckdb::idx_t i = 0; i < q.RowCount(); ++i) {
        seen_groups.insert(rows.GetValue(0, i).template GetValue<std::uint64_t>());
        auto const col  = rows.GetValue(1, i).ToString();
        auto const comp = rows.GetValue(2, i).ToString();
        auto const enc  = rows.GetValue(3, i).template GetValue<std::uint64_t>();
        auto const un   = rows.GetValue(4, i).template GetValue<std::uint64_t>();
        if (col == "file_path") {
          out.path_codec = comp;
          out.path_encoded += enc;
          out.path_uncompressed += un;
        } else {
          REQUIRE(col == "pos");
          out.pos_codec = comp;
          out.pos_encoded += enc;
          out.pos_uncompressed += un;
        }
      }
      out.row_groups = seen_groups.size();
    });
  return out;
}

std::vector<std::uint8_t> read_all_bytes(std::string const& path)
{
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.good());
  return {std::istreambuf_iterator<char>(in), {}};
}

TEST_CASE_METHOD(fixture,
                 "P15/P16: every counter of the observer moves in a control",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto const q = host_quantum(*this);
  auto p       = data("ten", 100, 10);
  auto d       = side("positions", {{p, 0}, {p, 7}, {p, 9}});
  auto seen    = std::make_shared<lake::preparation_observer>();
  auto f       = built({{p, "", {0}, {}}}, {d});
  ffi::testing::set_lake_preparation_observer(*f, seen);
  success("prepare", [&](auto& s) { f->prepare(s); });
  CHECK(seen->sidecars_opened.load() == 1);
  CHECK(seen->sidecars_validated.load() == 1);
  CHECK(seen->footer_reads.load() == 1);
  CHECK(seen->payload_reads.load() == 2);
  CHECK(seen->reader_starts.load() == 1);
  CHECK(seen->decode_starts.load() == 1);
  CHECK(seen->chunks_decoded.load() == 1);
  CHECK(seen->installs.load() == 1);
  CHECK(seen->first_claims.load() == 0);
  CHECK(seen->fences_released.load() == 1);
  CHECK(seen->live_work_bytes.load() == 0);
  CHECK(seen->peak_work_bytes.load() == 3 * q);
  CHECK(seen->peak_work_bytes.load() <= lake::position_limits{}.host_work_bytes);
  CHECK(seen->live_device_bytes.load() == 0);
  CHECK(seen->peak_device_bytes.load() > 0);
  CHECK(seen->peak_device_bytes.load() <= lake::position_limits{}.device_work_bytes);
  CHECK(seen->live_host_bytes.load() == q);
  CHECK(seen->peak_host_bytes.load() == 24);
  UNSCOPED_INFO("peak device " << seen->peak_device_bytes.load() << ", live host "
                               << seen->live_host_bytes.load());
  ffi::LakeStatus again{};
  try {
    f->prepare(again);
  } catch (std::exception const&) {
  }
  CHECK_FALSE(again.present);
  CHECK(seen->reader_starts.load() == 1);
  CHECK(seen->installs.load() == 1);
  success("run", [&](auto& s) { f->run(s); });
  CHECK(seen->first_claims.load() == 1);
  CHECK(exported(*f, false) == ids{113, 126, 139, 152, 165, 178, 204});
}

TEST_CASE_METHOD(fixture,
                 "P12: the footers of two sidecars are over the decode bound only together",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto a = data("left", 100, 3), b = data("right", 700, 3);
  auto sa = side("la", {{a, 1}}), sb = side("rb", {{b, 0}});
  for (std::uint64_t rows : {1, 2}) {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({{a, "", {0}, {}}, {b, "", {1}, {}}}, {sa, sb});
    lake::position_limits limits;
    limits.decode_rows = rows;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    if (rows == 1) {
      refuses(
        [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
      CHECK(seen->sidecars_opened.load() == 2);
      CHECK(seen->sidecars_validated.load() == 2);
      CHECK(seen->footer_reads.load() == 2);
      CHECK(seen->payload_reads.load() == 0);
      CHECK(seen->decode_starts.load() == 0);
      CHECK(seen->chunks_decoded.load() == 0);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() > 0);
      CHECK(seen->peak_work_bytes.load() <= limits.host_work_bytes);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(seen->sidecars_validated.load() == 2);
      CHECK(seen->footer_reads.load() == 2);
      CHECK(seen->payload_reads.load() == 4);
      CHECK(seen->chunks_decoded.load() == 2);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() > 0);
      CHECK(seen->live_host_bytes.load() > 0);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(exported(*f, false) == ids{100, 126, 713, 726});
      CHECK(seen->first_claims.load() == 1);
    }
  }
}

TEST_CASE_METHOD(
  fixture,
  "P13: a denied reservation, a row group over the host bound, a file over its bytes",
  "[isolated_context][lake_deletes][position_observed]")
{
  auto const q = host_quantum(*this);
  auto p       = data("ten", 100, 10);
  auto d       = side("positions", {{p, 0}, {p, 7}, {p, 9}});
  target t{p, "", {0}, {}};
  {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({t}, {d});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    ffi::testing::set_lake_reservation_provider(*f, std::make_shared<denying_provider>());
    refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_reservation_denied", P::preparation);
    CHECK(seen->sidecars_opened.load() == 1);
    CHECK(seen->sidecars_validated.load() == 1);
    CHECK(seen->footer_reads.load() == 1);
    CHECK(seen->payload_reads.load() == 0);
    CHECK(seen->decode_starts.load() == 0);
    CHECK(seen->chunks_decoded.load() == 0);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() == 2 * q);
    CHECK(seen->live_host_bytes.load() == 0);
    CHECK(seen->live_device_bytes.load() == 0);
    refuses([&](auto& s) { f->run(s); }, C::failed, "lake_reservation_denied", P::preparation);
  }
  {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({t}, {d});
    lake::position_limits limits;
    limits.host_work_bytes = 8;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    refuses(
      [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
    CHECK(seen->sidecars_opened.load() == 0);
    CHECK(seen->sidecars_validated.load() == 0);
    CHECK(seen->footer_reads.load() == 0);
    CHECK(seen->payload_reads.load() == 0);
    CHECK(seen->decode_starts.load() == 0);
    CHECK(seen->chunks_decoded.load() == 0);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() == 0);
    CHECK(seen->live_host_bytes.load() == 0);
    CHECK(seen->live_device_bytes.load() == 0);
  }
  {
    auto wide_path = dir.file("wide_group.parquet");
    offline(
      "COPY (SELECT CASE WHEN i < 3 THEN " + sql_literal(p) +
        " ELSE 'unlisted-' || lpad(i::VARCHAR, 4, '0') || '-' || repeat('x', 580) END::VARCHAR "
        "file_path, CASE WHEN i = 0 THEN 0 WHEN i = 1 THEN 7 WHEN i = 2 THEN 9 ELSE i "
        "END::BIGINT pos FROM range(1024) t(i)) TO " +
        sql_literal(wide_path) +
        " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048, "
        "FIELD_IDS {file_path:2147483546,pos:2147483545})",
      [](auto&) {});
    auto const wide_info = inspect_sidecar(*this, wide_path);
    REQUIRE(wide_info.row_groups == 1);
    REQUIRE(wide_info.path_codec == "UNCOMPRESSED");
    REQUIRE(wide_info.pos_codec == "UNCOMPRESSED");
    REQUIRE(wide_info.footer_bytes < q / 4);
    REQUIRE(wide_info.path_encoded + wide_info.path_uncompressed > q);
    REQUIRE(wide_info.path_encoded + wide_info.path_uncompressed < 2 * q);
    sidecar wide{wide_path, wide_info.file_bytes};
    for (auto bound : {2 * q, 4 * q}) {
      auto seen = std::make_shared<lake::preparation_observer>();
      auto f    = built({t}, {wide});
      lake::position_limits limits;
      limits.host_work_bytes = bound;
      ffi::testing::set_lake_position_limits(*f, limits);
      ffi::testing::set_lake_preparation_observer(*f, seen);
      if (bound == 2 * q) {
        refuses(
          [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
        CHECK(seen->sidecars_opened.load() == 1);
        CHECK(seen->sidecars_validated.load() == 1);
        CHECK(seen->footer_reads.load() == 1);
        CHECK(seen->payload_reads.load() == 0);
        CHECK(seen->decode_starts.load() == 0);
        CHECK(seen->chunks_decoded.load() == 0);
        CHECK(seen->installs.load() == 0);
        CHECK(seen->first_claims.load() == 0);
        CHECK(seen->fences_released.load() == 1);
        CHECK(seen->live_work_bytes.load() == 0);
        CHECK(seen->peak_work_bytes.load() == 2 * q);
        CHECK(seen->live_host_bytes.load() == 0);
        CHECK(seen->live_device_bytes.load() == 0);
      } else {
        success("prepare", [&](auto& s) { f->prepare(s); });
        CHECK(seen->sidecars_opened.load() == 1);
        CHECK(seen->sidecars_validated.load() == 1);
        CHECK(seen->footer_reads.load() == 1);
        CHECK(seen->payload_reads.load() == 2);
        CHECK(seen->decode_starts.load() == 1);
        CHECK(seen->chunks_decoded.load() == 1);
        CHECK(seen->installs.load() == 1);
        CHECK(seen->fences_released.load() == 1);
        CHECK(seen->live_work_bytes.load() == 0);
        CHECK(seen->peak_work_bytes.load() == 4 * q);
        CHECK(seen->live_device_bytes.load() == 0);
        CHECK(seen->live_host_bytes.load() == q);
        CHECK(seen->peak_host_bytes.load() == 24);
        success("run", [&](auto& s) { f->run(s); });
        CHECK(seen->first_claims.load() == 1);
        CHECK(exported(*f, false) == ids{113, 126, 139, 152, 165, 178, 204});
      }
    }
  }
  for (std::uint64_t bytes : {16, 24}) {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({t}, {d});
    lake::position_limits limits;
    limits.retained_bytes_per_target = bytes;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    if (bytes == 16) {
      refuses(
        [&](auto& s) { f->prepare(s); }, C::failed, "lake_reservation_denied", P::preparation);
      CHECK(seen->footer_reads.load() == 1);
      CHECK(seen->payload_reads.load() == 2);
      CHECK(seen->decode_starts.load() > 0);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == 3 * q);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->live_host_bytes.load() == q);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(seen->first_claims.load() == 1);
      CHECK(exported(*f, false) == ids{113, 126, 139, 152, 165, 178, 204});
    }
  }
}

TEST_CASE_METHOD(fixture,
                 "P14: a stop and a late read fault after a decoded chunk, with a use outstanding",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p = data("big", 0, 7000);
  std::vector<side_row> pairs;
  for (int i = 0; i < 6200; ++i)
    pairs.emplace_back(p, i);
  auto d               = side("many", pairs);
  auto const group_cnt = groups(d.path).size();
  REQUIRE(group_cnt >= 3);
  target t{p, "", {0}, {}};
  for (bool cancel : {true, false}) {
    auto seen = std::make_shared<lake::preparation_observer>();
    std::promise<void> reached, release;
    seen->after_chunk = [&](std::uint64_t chunk) {
      if (chunk != 0) return;
      reached.set_value();
      release.get_future().wait_for(std::chrono::seconds(60));
    };
    std::stop_source source;
    auto f = built({t}, {d});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    ffi::testing::set_lake_stop_token(*f, source.get_token());
    if (!cancel) ffi::testing::fail_lake_sidecar_read_at(*f, 1);
    ffi::LakeStatus status{};
    auto done = std::async(std::launch::async, [&] {
      try {
        f->prepare(status);
      } catch (std::exception const&) {
      }
    });
    REQUIRE(reached.get_future().wait_for(std::chrono::seconds(60)) == std::future_status::ready);
    CHECK(seen->footer_reads.load() == 1);
    CHECK(seen->payload_reads.load() == 2);
    CHECK(seen->decode_starts.load() >= 1);
    CHECK(seen->chunks_decoded.load() == 1);
    CHECK(seen->live_work_bytes.load() > 0);
    CHECK(seen->peak_work_bytes.load() >= seen->live_work_bytes.load());
    CHECK(seen->live_host_bytes.load() > 0);
    CHECK(seen->live_device_bytes.load() > 0);
    auto use = ffi::testing::hold_lake_last_use(*f);
    if (cancel) source.request_stop();
    release.set_value();
    // The attempt has its cause and waits for the use: nothing is given back yet.
    CHECK(done.wait_for(std::chrono::milliseconds(500)) == std::future_status::timeout);
    CHECK(seen->live_work_bytes.load() > 0);
    CHECK(seen->live_host_bytes.load() > 0);
    CHECK(seen->live_device_bytes.load() > 0);
    CHECK(seen->fences_released.load() == 0);
    use.reset();
    REQUIRE(done.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
    REQUIRE(status.present);
    auto const kind = cancel ? C::cancelled : C::failed;
    auto const why  = cancel ? "lake_cancelled" : "lake_io";
    CHECK(status.cls == wire(kind));
    CHECK(reason_name(status.reason) == why);
    CHECK(status.phase == wire(P::preparation));
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->live_host_bytes.load() == 0);
    CHECK(seen->live_device_bytes.load() == 0);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(seen->peak_work_bytes.load() > 0);
    CHECK(seen->peak_work_bytes.load() <= lake::position_limits{}.host_work_bytes);
    CHECK(seen->peak_device_bytes.load() > 0);
    CHECK(seen->peak_device_bytes.load() <= lake::position_limits{}.device_work_bytes);
    CHECK(seen->peak_host_bytes.load() <= lake::position_limits{}.retained_bytes_total);
    refuses([&](auto& s) { f->prepare(s); }, kind, why, P::preparation);
    refuses([&](auto& s) { f->run(s); }, kind, why, P::preparation);
    owner<ArrowArrayStream> output;
    refuses(
      [&](auto& s) { f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&output.value), s); },
      kind,
      why,
      P::preparation);
    auto peer = built({{p, "", {}, {}}}, {});
    refuses([&](auto& s) { peer->relay_from(*f, 11, 12, 0, s); }, kind, why, P::preparation);
    refuses([&](auto& s) { f->relay_from(*peer, 11, 12, 0, s); }, kind, why, P::preparation);
    CHECK(seen->reader_starts.load() == 1);
  }
  {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({t}, {d});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    ffi::testing::fail_lake_sidecar_read_at(*f, 1);
    refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_io", P::preparation);
    CHECK(seen->footer_reads.load() == 1);
    CHECK(seen->payload_reads.load() == 2);
    CHECK(seen->chunks_decoded.load() == 1);
    CHECK(seen->decode_starts.load() == 2);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() > 0);
    CHECK(seen->peak_work_bytes.load() <= lake::position_limits{}.host_work_bytes);
    CHECK(seen->live_host_bytes.load() == 0);
    CHECK(seen->live_device_bytes.load() == 0);
  }
  {
    // The control: all chunks, and every listed row of the file is gone.
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({t}, {d});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    success("prepare", [&](auto& s) { f->prepare(s); });
    CHECK(seen->footer_reads.load() == 1);
    CHECK(seen->payload_reads.load() == 2 * group_cnt);
    CHECK(seen->chunks_decoded.load() == group_cnt);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() > 0);
    CHECK(seen->live_host_bytes.load() > 0);
    success("run", [&](auto& s) { f->run(s); });
    auto left = exported(*f, false);
    REQUIRE(left.size() == 800);
    CHECK(left.front() == 13 * 6200);
    CHECK(left.back() == 13 * 6999);
  }
}

TEST_CASE_METHOD(fixture,
                 "P18: the declaration limits of a fragment are checked before anything is opened",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p  = data("ten", 100, 10);
  auto d1 = side("one", {{p, 0}}), d2 = side("two", {{p, 1}});
  auto f = ffi::make_fragment(*ctx);
  lake::lake_limits limits;
  limits.request_delete_files = 1;
  ffi::testing::set_lake_limits(*f, limits);
  auto seen = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*f, seen);
  declare_on(*f, scan_id, {{p, "", {0, 1}, {}}}, {d1, d2});
  auto bytes = plan(false);
  refuses(
    [&](auto& s) { f->build(bytes, s); }, C::unsupported, "lake_request_limit", P::validation);
  CHECK(seen->sidecars_opened.load() == 0);
  CHECK(seen->reader_starts.load() == 0);
}

TEST_CASE_METHOD(
  fixture,
  "P19: a build on the same Context completes while a preparation is held and waited for",
  "[isolated_context][lake_deletes][position_observed]")
{
  auto p     = data("ten", 100, 10);
  auto d     = side("positions", {{p, 0}, {p, 7}, {p, 9}});
  auto other = data("other", 500, 3);
  auto seen  = std::make_shared<lake::preparation_observer>();
  std::promise<void> reached, release;
  seen->after_chunk = [&](std::uint64_t) {
    reached.set_value();
    release.get_future().wait_for(std::chrono::seconds(60));
  };
  auto f = built({{p, "", {0}, {}}}, {d});
  ffi::testing::set_lake_preparation_observer(*f, seen);
  ffi::LakeStatus first{}, second{};
  auto holder = std::async(std::launch::async, [&] {
    try {
      f->prepare(first);
    } catch (std::exception const&) {
    }
  });
  REQUIRE(reached.get_future().wait_for(std::chrono::seconds(60)) == std::future_status::ready);
  // A second caller of prepare() on the same fragment: it registers as a waiter.
  auto waiter = std::async(std::launch::async, [&] {
    try {
      f->prepare(second);
    } catch (std::exception const&) {
    }
  });
  for (int i = 0; i < 600 && seen->waiters.load() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  REQUIRE(seen->waiters.load() == 1);
  // While one caller is held inside the preparation and another waits for it, a build on the
  // same Context — which takes the connection's lock and a transaction — runs to its end, and
  // so does its run.
  auto competitor = std::async(std::launch::async, [&] {
    auto g = built({{other, "", {}, {}}}, {});
    success("competitor run", [&](auto& s) { g->run(s); });
    return exported(*g, false);
  });
  REQUIRE(competitor.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
  CHECK(competitor.get() == ids{500, 513, 526});
  CHECK(holder.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
  CHECK(waiter.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
  release.set_value();
  REQUIRE(holder.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
  REQUIRE(waiter.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
  CHECK_FALSE(first.present);
  CHECK_FALSE(second.present);
  CHECK(seen->reader_starts.load() == 1);
  CHECK(seen->installs.load() == 1);
  success("run", [&](auto& s) { f->run(s); });
  CHECK(exported(*f, false) == ids{113, 126, 139, 152, 165, 178, 204});
}

TEST_CASE_METHOD(fixture,
                 "P12: two scans share one sidecar and one decode budget",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto a = data("a", 100, 3), b = data("b", 700, 3);
  auto shared = side("both", {{a, 1}, {b, 0}});
  auto split  = side("extra", {{b, 1}});
  for (bool distinct : {false, true}) {
    auto f = ffi::make_fragment(*ctx);
    declare_on(*f, 3, {{a, "", {0}, {}}}, {shared});
    declare_on(*f, 4, {{b, "", {0}, {}}}, {distinct ? split : shared});
    substrait::Plan l, r;
    REQUIRE(l.ParseFromString(plan(false, 3)));
    REQUIRE(r.ParseFromString(plan(false, 4)));
    substrait::Rel joined;
    auto* u = joined.mutable_set();
    u->set_op(substrait::SetRel::SET_OP_UNION_ALL);
    *u->add_inputs() = l.relations(0).root().input();
    *u->add_inputs() = r.relations(0).root().input();
    auto obs         = std::make_shared<lake::preparation_observer>();
    ffi::testing::set_lake_preparation_observer(*f, obs);
    lake::position_limits limits;
    limits.decode_rows = 2;
    ffi::testing::set_lake_position_limits(*f, limits);
    success("build", [&](auto& s) { f->build(root_plan(std::move(joined)), s); });
    if (distinct) {
      refuses(
        [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
      CHECK(obs->sidecars_opened == 2);
      CHECK(obs->sidecars_validated == 2);
      CHECK(obs->footer_reads == 2);
      CHECK(obs->payload_reads == 0);
      CHECK(obs->decode_starts == 0);
      CHECK(obs->chunks_decoded == 0);
      CHECK(obs->installs == 0);
      CHECK(obs->first_claims == 0);
      CHECK(obs->fences_released == 1);
      CHECK(obs->live_work_bytes == 0);
      CHECK(obs->peak_work_bytes > 0);
      CHECK(obs->peak_work_bytes <= limits.host_work_bytes);
      CHECK(obs->live_host_bytes == 0);
      CHECK(obs->live_device_bytes == 0);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(obs->sidecars_opened == 1);
      CHECK(obs->sidecars_validated == 1);
      CHECK(obs->footer_reads == 1);
      CHECK(obs->payload_reads == 2);
      CHECK(obs->reader_starts == 1);
      CHECK(obs->chunks_decoded == 1);
      CHECK(obs->installs == 1);
      CHECK(obs->live_work_bytes == 0);
      CHECK(obs->peak_work_bytes > 0);
      CHECK(obs->live_host_bytes > 0);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(obs->first_claims == 2);
      CHECK(exported(*f, false) == ids{100, 126, 713, 726});
    }
  }
}

TEST_CASE_METHOD(fixture,
                 "Per-target and total position counts apply after deduplication",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p = data("p", 50, 4);
  auto d = side("d", {{p, 0}, {p, 0}, {p, 2}});
  for (bool total : {false, true})
    for (unsigned count : {1, 2}) {
      auto f = built({{p, "", {0}, {}}}, {d});
      lake::position_limits limits;
      (total ? limits.retained_positions_total : limits.retained_positions_per_target) = count;
      ffi::testing::set_lake_position_limits(*f, limits);
      auto obs = std::make_shared<lake::preparation_observer>();
      ffi::testing::set_lake_preparation_observer(*f, obs);
      if (count == 1) {
        refuses(
          [&](auto& s) { f->prepare(s); }, C::failed, "lake_reservation_denied", P::preparation);
        CHECK(obs->chunks_decoded == 1);
        CHECK(obs->installs == 0);
        CHECK(obs->live_host_bytes == 0);
      } else {
        success("prepare", [&](auto& s) { f->prepare(s); });
        success("run", [&](auto& s) { f->run(s); });
        CHECK(exported(*f, false) == ids{63, 89});
      }
    }
}

TEST_CASE_METHOD(fixture,
                 "P17: sidecar and data use the attempt endpoint",
                 "[isolated_context][lake_deletes][position_observed][s3][integration]")
{
  using namespace sirius::test;
  if (s3::skip_or_fail_unless(ensure_s3_test_env(), "P17 requires the managed store")) return;
  auto p      = data("p", 100, 4);
  auto bogus  = data("other", 500, 4);
  auto d      = side("d", {{"exact-key", 1}});
  auto dirkey = "reader-a/" + dir.path().filename().string() + "/";
  auto bucket = s3::require_env("SIRIUS_TEST_S3_BUCKET");
  auto put    = [&](std::string k, std::string const& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in), {}};
    REQUIRE(put_s3_test_object(dirkey + k, bytes));
    return "s3://" + bucket + "/" + dirkey + k;
  };
  auto loc = put("data", p), del = put("deletes", d.path);
  lake_peer::server wrong(bogus, "\"other\"", "/" + bucket + "/" + dirkey + "data");
  object_store_inputs inputs;
  inputs.uri_prefix   = "s3://" + bucket + "/" + dirkey;
  inputs.endpoint     = wrong.endpoint();
  inputs.transport    = ffi::Transport::kHttp;
  inputs.signing_mode = ffi::SigningMode::kHeader;
  inputs.session_token.clear();
  inputs.region     = s3::require_env("SIRIUS_TEST_S3_REGION");
  inputs.access_key = s3_prefix_readers[0].access_key;
  inputs.secret_key = s3_prefix_readers[0].secret_key;
  ctx->put_object_store(inputs.snapshot());
  offline("CREATE SECRET wrong_endpoint (TYPE SIRIUS_S3, SCOPE " + sql_literal(inputs.uri_prefix) +
            ", KEY_ID 'local', SECRET 'local', REGION 'us-east-2', ENDPOINT " +
            sql_literal(wrong.endpoint()) + ", USE_SSL false)",
          [](auto&) {});
  inputs.endpoint = s3::require_env("SIRIUS_TEST_S3_ENDPOINT");
  std::array configs{inputs.snapshot()};
  for (int variant : {0, 1, 2}) {
    auto f   = ffi::make_fragment(*ctx);
    auto obs = std::make_shared<lake::scan_observer>();
    std::mutex mutex;
    std::vector<std::pair<std::string, std::string>> opens;
    obs->before_open = [&](auto key, auto ep) {
      std::lock_guard guard(mutex);
      opens.emplace_back(key, ep);
    };
    ffi::testing::set_lake_observer(*f, obs);
    sidecar side{variant == 2 ? "s3://outside/deletes" : del, d.size};
    if (variant == 1) side.tag = "\"wrong-version\"";
    declare_on(*f, 3, {{loc, "exact-key", {0}, {}, std::nullopt, fs::file_size(p)}}, {side});
    ffi::LakeStatus st{};
    f->bind_object_stores(ffi::make_object_store_set(configs), st);
    if (variant == 2) {
      refuses([&](auto& s) { f->build(plan(false), s); },
              C::unsupported,
              "lake_location_out_of_scope",
              P::validation);
      CHECK(opens.empty());
      continue;
    }
    success("build", [&](auto& s) { f->build(plan(false), s); });
    if (variant == 1) {
      refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_object_version", P::preparation);
      continue;
    }
    success("prepare", [&](auto& s) { f->prepare(s); });
    success("run", [&](auto& s) { f->run(s); });
    CHECK(exported(*f, false) == ids{100, 126, 139});
    std::lock_guard guard(mutex);
    CHECK(std::find(opens.begin(), opens.end(), std::pair(del, inputs.endpoint)) != opens.end());
    CHECK(std::find(opens.begin(), opens.end(), std::pair(loc, inputs.endpoint)) != opens.end());
    CHECK(wrong.probes() == 0);
  }
}
TEST_CASE_METHOD(fixture,
                 "Two distinct declarations cannot silently share a visibility by path",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p = data("one", 50, 4);
  auto d = side("edges", {{"first", 0}, {"second", 1}});
  target alias{"file://" + p, "second", {0}, {}, std::nullopt, fs::file_size(p)};
  auto f     = ffi::make_fragment(*ctx);
  auto seen  = std::make_shared<lake::preparation_observer>();
  auto opens = std::make_shared<lake::scan_observer>();
  ffi::testing::set_lake_observer(*f, opens);
  ffi::testing::set_lake_preparation_observer(*f, seen);
  declare_on(*f, scan_id, {{p, "first", {0}, {}}, alias}, {d});
  refuses(
    [&](auto& s) { f->build(plan(false), s); }, C::invalid, "lake_duplicate_file", P::validation);
  CHECK(opens->open_attempts.load() == 0);
  CHECK(seen->installs.load() == 0);
  alias.refs.clear();
  CHECK(run({{p, "first", {}, {}}, alias}, {}) == ids{50, 50, 63, 63, 76, 76, 89, 89});

  sirius::test::object_store_inputs inputs;
  auto remote = ffi::make_fragment(*ctx);
  ffi::testing::set_lake_observer(*remote, opens);
  std::array configs{inputs.snapshot()};
  success("bind",
          [&](auto& s) { remote->bind_object_stores(ffi::make_object_store_set(configs), s); });
  auto lower = inputs.uri_prefix + "same";
  auto upper = lower;
  upper.replace(0, 2, "S3");
  declare_on(*remote,
             scan_id,
             {{lower, "first", {0}, {}, std::nullopt, fs::file_size(p)},
              {upper, "second", {0}, {}, std::nullopt, fs::file_size(p)}},
             {d});
  refuses([&](auto& s) { remote->build(plan(false), s); },
          C::invalid,
          "lake_duplicate_file",
          P::validation);
  CHECK(opens->open_attempts.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "Repeated long paths exceed a footer-admitted device reservation",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p    = data("small", 50, 3);
  auto path = dir.file("dictionary.parquet");
  offline("COPY (SELECT repeat('x',7000) file_path, i::BIGINT pos FROM range(8192) t(i)) TO " +
            sql_literal(path) +
            " (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 8192, "
            "FIELD_IDS {file_path:2147483546,pos:2147483545})",
          [](auto&) {});
  REQUIRE(groups(path).size() == 1);
  auto f    = built({{p, "", {0}, {}}}, {{path, fs::file_size(path)}});
  auto seen = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*f, seen);
  lake::position_limits limits;
  limits.device_work_bytes = 32U << 20;
  ffi::testing::set_lake_position_limits(*f, limits);
  refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_reservation_denied", P::preparation);
  CHECK(seen->sidecars_validated.load() == 1);
  CHECK(seen->footer_reads.load() == 1);
  CHECK(seen->payload_reads.load() == 1);
  CHECK(seen->decode_starts.load() == 1);
  CHECK(seen->chunks_decoded.load() == 0);
  CHECK(seen->installs.load() == 0);
  CHECK(seen->first_claims.load() == 0);
  CHECK(seen->fences_released.load() == 1);
  CHECK(seen->live_work_bytes.load() == 0);
  CHECK(seen->peak_work_bytes.load() > 0);
  CHECK(seen->peak_work_bytes.load() <= limits.host_work_bytes);
  CHECK(seen->live_host_bytes.load() == 0);
  CHECK(seen->live_device_bytes.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "A Spark-written position sidecar dispatches both of its rows",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto source = fs::absolute("test/cpp/scan/data/lake_positions/spark_positions.parquet").string();
  auto a = data("left", 50, 3), b = data("right", 500, 3);
  std::vector<std::string> keys;
  offline("SELECT file_path,pos FROM read_parquet(" + sql_literal(source) + ") ORDER BY file_path",
          [&](auto& q) {
            REQUIRE(q.RowCount() == 2);
            for (int i = 0; i < 2; ++i) {
              auto rows = q.Collection().GetRows();
              keys.push_back(rows.GetValue(0, i).ToString());
              REQUIRE(rows.GetValue(1, i).ToString() == "1");
            }
          });
  REQUIRE(keys[0] != keys[1]);
  CHECK(run({{a, keys[0], {0}, {}}, {b, keys[1], {0}, {}}}, {{source, fs::file_size(source)}}) ==
        ids{50, 76, 500, 526});
}

TEST_CASE_METHOD(fixture,
                 "Sidecar fields need positive ids and unambiguous reader names",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p = data("data", 50, 3);
  for (std::string const extra : {"extra", "file_path", "pos"}) {
    bool const partial = extra == "extra";
    auto path          = fs::absolute(std::string("test/cpp/scan/data/lake_positions/") +
                             (partial          ? "partial.parquet"
                                       : extra == "pos" ? "ambiguous_pos.parquet"
                                                        : "ambiguous.parquet"))
                  .string();
    verify(path,
           {{"file_path", "VARCHAR", path_id},
            {"pos", "BIGINT", pos_id},
            {extra, "BIGINT", partial ? 0 : 71}});
    auto f    = built({{p, "exact-key", {0}, {}}}, {{path, fs::file_size(path)}});
    auto seen = std::make_shared<lake::preparation_observer>();
    ffi::testing::set_lake_preparation_observer(*f, seen);
    refuses(
      [&](auto& s) { f->prepare(s); }, C::failed, "lake_position_file_schema", P::preparation);
    CHECK(seen->decode_starts.load() == 0);
    CHECK(seen->installs.load() == 0);
  }
}

TEST_CASE_METHOD(fixture,
                 "Serialized footer bytes accumulate across distinct sidecars",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto const q          = host_quantum(*this);
  auto p                = data("three", 50, 3);
  auto d                = side("first", {{p, 1}});
  auto const small_info = inspect_sidecar(*this, d.path);
  REQUIRE(small_info.row_groups == 1);
  REQUIRE(small_info.footer_bytes < q / 8);
  REQUIRE(small_info.path_encoded + small_info.pos_encoded < 4096);
  auto const small_bytes = read_all_bytes(d.path);
  std::vector<sidecar> small_sides{d};
  for (auto name : {"second.parquet", "third.parquet"}) {
    auto path = dir.file(name);
    fs::copy_file(d.path, path);
    REQUIRE(fs::file_size(path) == d.size);
    REQUIRE(read_all_bytes(path) == small_bytes);
    small_sides.push_back({path, d.size});
  }
  {
    auto f    = built({{p, "", {0, 1, 2}, {}}}, small_sides);
    auto seen = std::make_shared<lake::preparation_observer>();
    lake::position_limits limits;
    limits.host_work_bytes = 3 * q;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    success("prepare", [&](auto& s) { f->prepare(s); });
    CHECK(seen->sidecars_opened.load() == 3);
    CHECK(seen->sidecars_validated.load() == 3);
    CHECK(seen->footer_reads.load() == 3);
    CHECK(seen->payload_reads.load() == 6);
    CHECK(seen->chunks_decoded.load() == 3);
    CHECK(seen->installs.load() == 1);
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() == 3 * q);
    CHECK(seen->live_device_bytes.load() == 0);
    CHECK(seen->live_host_bytes.load() == q);
    CHECK(seen->peak_host_bytes.load() == 8);
    success("run", [&](auto& s) { f->run(s); });
    CHECK(seen->first_claims.load() == 1);
    CHECK(exported(*f, false) == ids{50, 76});
  }
  for (auto cap : {small_info.footer_bytes - 1, small_info.footer_bytes}) {
    auto f    = built({{p, "", {0, 1, 2}, {}}}, small_sides);
    auto seen = std::make_shared<lake::preparation_observer>();
    lake::position_limits limits;
    limits.footer_bytes = cap;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    if (cap < small_info.footer_bytes) {
      refuses(
        [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
      CHECK(seen->sidecars_opened.load() == 1);
      CHECK(seen->sidecars_validated.load() == 0);
      CHECK(seen->footer_reads.load() == 0);
      CHECK(seen->payload_reads.load() == 0);
      CHECK(seen->decode_starts.load() == 0);
      CHECK(seen->chunks_decoded.load() == 0);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == q);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(seen->sidecars_validated.load() == 3);
      CHECK(seen->footer_reads.load() == 3);
      CHECK(seen->payload_reads.load() == 6);
      CHECK(seen->chunks_decoded.load() == 3);
      CHECK(seen->installs.load() == 1);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(seen->first_claims.load() == 1);
      CHECK(exported(*f, false) == ids{50, 76});
    }
  }

  auto padded_first = dir.file("padded_first.parquet");
  std::string const pad(655360, 'k');
  offline("COPY (SELECT " + sql_literal(p) + "::VARCHAR file_path, 1::BIGINT pos) TO " +
            sql_literal(padded_first) +
            " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048, "
            "KV_METADATA {pad: " +
            sql_literal(pad) + "}, FIELD_IDS {file_path:2147483546,pos:2147483545})",
          [](auto&) {});
  auto const padded_info = inspect_sidecar(*this, padded_first);
  REQUIRE(padded_info.row_groups == 1);
  REQUIRE(padded_info.footer_bytes > q / 2);
  REQUIRE(padded_info.footer_bytes < 3 * q / 4);
  REQUIRE(padded_info.path_encoded + padded_info.pos_encoded < 4096);
  REQUIRE(padded_info.path_uncompressed + padded_info.pos_uncompressed < 4096);
  auto const padded_bytes = read_all_bytes(padded_first);
  std::vector<sidecar> padded_sides{{padded_first, padded_info.file_bytes}};
  for (auto name : {"padded_second.parquet", "padded_third.parquet"}) {
    auto path = dir.file(name);
    fs::copy_file(padded_first, path);
    REQUIRE(fs::file_size(path) == padded_info.file_bytes);
    REQUIRE(read_all_bytes(path) == padded_bytes);
    padded_sides.push_back({path, padded_info.file_bytes});
  }
  for (auto bound : {3 * q - 1, 4 * q - 1, 5 * q}) {
    auto f    = built({{p, "", {0, 1, 2}, {}}}, padded_sides);
    auto seen = std::make_shared<lake::preparation_observer>();
    lake::position_limits limits;
    limits.host_work_bytes = bound;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    if (bound < 5 * q) {
      auto const expected = bound < 4 * q - 1 ? std::uint64_t{1} : std::uint64_t{2};
      refuses(
        [&](auto& s) { f->prepare(s); }, C::unsupported, "lake_position_budget", P::preparation);
      CHECK(seen->sidecars_opened.load() == expected + 1);
      CHECK(seen->footer_reads.load() == expected);
      CHECK(seen->sidecars_validated.load() == expected);
      CHECK(seen->payload_reads.load() == 0);
      CHECK(seen->decode_starts.load() == 0);
      CHECK(seen->chunks_decoded.load() == 0);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == (expected + 1) * q);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(seen->sidecars_opened.load() == 3);
      CHECK(seen->footer_reads.load() == 3);
      CHECK(seen->sidecars_validated.load() == 3);
      CHECK(seen->payload_reads.load() == 6);
      CHECK(seen->decode_starts.load() == 3);
      CHECK(seen->chunks_decoded.load() == 3);
      CHECK(seen->installs.load() == 1);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == 5 * q);
      CHECK(seen->live_device_bytes.load() == 0);
      CHECK(seen->live_host_bytes.load() == q);
      CHECK(seen->peak_host_bytes.load() == 8);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(seen->first_claims.load() == 1);
      CHECK(exported(*f, false) == ids{50, 76});
    }
  }
}

TEST_CASE_METHOD(fixture,
                 "Compressed path expansion is bounded by the host reader workspace",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto const q = host_quantum(*this);
  auto p       = data("zstd_target", 50, 4);
  REQUIRE(!p.empty());
  auto zpath = dir.file("zstd_sidecar.parquet");
  offline("COPY (SELECT CASE WHEN i = 0 OR i = 2 THEN " + sql_literal(p) +
            " ELSE 'unlisted-' || repeat('z', 200) END::VARCHAR file_path, i::BIGINT pos "
            "FROM range(64) t(i)) TO " +
            sql_literal(zpath) +
            " (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 2048, "
            "FIELD_IDS {file_path:2147483546,pos:2147483545})",
          [](auto&) {});
  auto const zinfo = inspect_sidecar(*this, zpath);
  REQUIRE(zinfo.row_groups == 1);
  REQUIRE(zinfo.path_codec == "ZSTD");
  REQUIRE(zinfo.footer_bytes < q / 8);
  REQUIRE(zinfo.path_encoded + zinfo.path_uncompressed + zinfo.pos_encoded +
            zinfo.pos_uncompressed <
          q / 8);
  sidecar zside{zpath, zinfo.file_bytes};
  for (auto bound : {3 * q - 1, 3 * q}) {
    auto f    = built({{p, "", {0}, {}}}, {zside});
    auto seen = std::make_shared<lake::preparation_observer>();
    lake::position_limits limits;
    limits.host_work_bytes = bound;
    ffi::testing::set_lake_position_limits(*f, limits);
    ffi::testing::set_lake_preparation_observer(*f, seen);
    if (bound < 3 * q) {
      refuses(
        [&](auto& s) { f->prepare(s); }, C::failed, "lake_reservation_denied", P::preparation);
      CHECK(seen->sidecars_opened.load() == 1);
      CHECK(seen->sidecars_validated.load() == 1);
      CHECK(seen->footer_reads.load() == 1);
      CHECK(seen->decode_starts.load() == 1);
      CHECK(seen->payload_reads.load() == 1);
      CHECK(seen->chunks_decoded.load() == 0);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == 2 * q);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
      CHECK(seen->peak_device_bytes.load() > 0);
      CHECK(seen->peak_device_bytes.load() <= limits.device_work_bytes);
      refuses([&](auto& s) { f->run(s); }, C::failed, "lake_reservation_denied", P::preparation);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(seen->sidecars_opened.load() == 1);
      CHECK(seen->sidecars_validated.load() == 1);
      CHECK(seen->footer_reads.load() == 1);
      CHECK(seen->decode_starts.load() == 1);
      CHECK(seen->payload_reads.load() == 2);
      CHECK(seen->chunks_decoded.load() == 1);
      CHECK(seen->installs.load() == 1);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() == 3 * q);
      CHECK(seen->live_device_bytes.load() == 0);
      CHECK(seen->live_host_bytes.load() == q);
      CHECK(seen->peak_host_bytes.load() == 16);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(seen->first_claims.load() == 1);
      CHECK(exported(*f, false) == ids{63, 89});
    }
  }
}

TEST_CASE_METHOD(fixture,
                 "A successful prepare does not publish ahead of its held last use",
                 "[isolated_context][lake_deletes][position_observed]")
{
  auto p    = data("three", 50, 3);
  auto d    = side("one", {{p, 1}});
  auto f    = built({{p, "", {0}, {}}}, {d});
  auto seen = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*f, seen);
  ffi::LakeStatus st{};
  auto use   = ffi::testing::hold_lake_last_use(*f);
  auto done  = std::async(std::launch::async, [&] { f->prepare(st); });
  auto until = std::chrono::steady_clock::now() + std::chrono::seconds(15);
  while (seen->peak_host_bytes.load() == 0 && std::chrono::steady_clock::now() < until)
    std::this_thread::yield();
  // Release before any fatal assertion or future destruction, including on test failure.
  try {
    CHECK(seen->peak_host_bytes.load() == sizeof(std::int64_t));
    CHECK(done.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->fences_released.load() == 0);
    refuses([&](auto& s) { f->run(s); }, C::invalid, "lake_call_order", P::execution);
  } catch (...) {
    use.reset();
    throw;
  }
  use.reset();
  done.get();
  REQUIRE_FALSE(st.present);
  CHECK(seen->fences_released.load() == 1);
  CHECK(seen->live_device_bytes.load() == 0);
  CHECK(seen->installs.load() == 1);
  success("run", [&](auto& s) { f->run(s); });
  CHECK(exported(*f, false) == ids{50, 76});
}

TEST_CASE_METHOD(fixture,
                 "A stop during the last retained allocation prevents publication",
                 "[isolated_context][lake_deletes][position_observed]")
{
  namespace sm = sirius::scan_manager;
  struct backing : sm::reservation_backing {
    std::stop_source stop;
    std::uint64_t charge_size(std::uint64_t n) const override { return n; }
    sm::backing_allocation allocate(std::uint64_t n) override
    {
      auto bytes = std::make_shared<std::vector<std::byte>>(n);
      stop.request_stop();
      return {bytes->data(), bytes};
    }
  };
  struct provider : sm::reservation_provider {
    std::shared_ptr<backing> memory = std::make_shared<backing>();
    std::optional<sm::reservation_grant> request(sm::memory_space_id space,
                                                 std::uint64_t n) override
    {
      return sm::reservation_grant{n, space, memory};
    }
  };
  auto p        = data("three", 50, 3);
  auto d        = side("one", {{p, 1}});
  auto f        = built({{p, "", {0}, {}}}, {d});
  auto supplied = std::make_shared<provider>();
  auto seen     = std::make_shared<lake::preparation_observer>();
  ffi::testing::set_lake_preparation_observer(*f, seen);
  ffi::testing::set_lake_stop_token(*f, supplied->memory->stop.get_token());
  ffi::testing::set_lake_reservation_provider(*f, supplied);
  refuses([&](auto& s) { f->prepare(s); }, C::cancelled, "lake_cancelled", P::preparation);
  CHECK(supplied->memory->stop.stop_requested());
  CHECK(seen->chunks_decoded.load() == 1);
  CHECK(seen->installs.load() == 0);
  CHECK(seen->fences_released.load() == 1);
  CHECK(seen->live_host_bytes.load() == 0);
  CHECK(seen->live_device_bytes.load() == 0);
  refuses([&](auto& s) { f->run(s); }, C::cancelled, "lake_cancelled", P::preparation);
}
}  // namespace
